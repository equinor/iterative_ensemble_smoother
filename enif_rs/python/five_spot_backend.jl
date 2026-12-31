module FiveSpotBackend

using Jutul, JutulDarcy, HYPRE

function build_config(;
    nx::Int = 33,
    nz::Int = 1,
    domain_length::Float64 = 1000.0,
    thickness::Float64 = 10.0,
    porosity::Float64 = 0.20,
    n_history_steps::Int = 12,
    n_forecast_steps::Int = 12,
    step_days::Float64 = 60.0,
    total_pvi::Float64 = 1.0,
    perm_ref_md::Float64 = 200.0,
    mu_w_cp::Float64 = 0.5,
    mu_o_cp::Float64 = 2.5,
    swc::Float64 = 0.15,
    sor::Float64 = 0.15,
    p_init_bar::Float64 = 200.0,
    p_prod_bar::Float64 = 150.0,
    well_inset::Int = -1,
)
    bar, kg, meter, day, mD, cP = si_units(:bar, :kilogram, :meter, :day, :millidarcy, :centipoise)
    mesh = CartesianMesh((nx, nx, nz), (domain_length, domain_length, thickness))

    n_total = n_history_steps + n_forecast_steps
    dt = fill(step_days * day, n_total)
    total_time = sum(dt)
    total_pv = domain_length * domain_length * thickness * porosity
    inj_rate = total_pvi * total_pv / total_time

    center = div(nx + 1, 2)
    inset_use = well_inset > 0 ? well_inset : clamp(round(Int, 0.15 * nx), 2, max(2, div(nx, 3)))
    w_lo = inset_use
    w_hi = nx - inset_use + 1
    well_ij = [
        (:INJ, center, center),
        (:PROD1, w_lo, w_lo),
        (:PROD2, w_hi, w_lo),
        (:PROD3, w_lo, w_hi),
        (:PROD4, w_hi, w_hi),
    ]

    rhoS = [1000.0, 800.0] .* (kg / meter^3)
    phases = (AqueousPhase(), LiquidPhase())
    sys = ImmiscibleSystem(phases, reference_densities = rhoS)

    return Dict{String, Any}(
        "nx" => nx,
        "nz" => nz,
        "mesh" => mesh,
        "porosity" => porosity,
        "n_history_steps" => n_history_steps,
        "n_forecast_steps" => n_forecast_steps,
        "dt" => dt,
        "times_days" => cumsum(dt) ./ day,
        "inj_rate" => inj_rate,
        "perm_ref_si" => perm_ref_md * mD,
        "mu_si" => [mu_w_cp * cP, mu_o_cp * cP],
        "swc" => swc,
        "sor" => sor,
        "p_init_si" => p_init_bar * bar,
        "p_prod_si" => p_prod_bar * bar,
        "bar" => bar,
        "day" => day,
        "rhoS" => rhoS,
        "sys" => sys,
        "well_ij" => well_ij,
    )
end

function simulate_one(
    cfg::Dict{String, Any},
    log_k::AbstractVector{<:Real};
    history_only::Bool = false,
    monitor_steps = Int[],
)
    nx = cfg["nx"]::Int
    nz = cfg["nz"]::Int
    n_cells = nx * nx * nz
    length(log_k) == n_cells || error("log_k length must equal nx * nx * nz")

    perm_ref = cfg["perm_ref_si"]::Float64
    perm = Vector{Float64}(undef, n_cells)
    @inbounds for i in 1:n_cells
        perm[i] = perm_ref * exp(clamp(Float64(log_k[i]), -4.5, 4.5))
    end

    mesh = cfg["mesh"]
    poro = cfg["porosity"]::Float64
    domain = reservoir_domain(mesh, permeability = perm, porosity = poro)

    wells = []
    for (wname, ix, iy) in cfg["well_ij"]
        push!(wells, setup_vertical_well(domain, ix, iy, name = wname))
    end

    sys = cfg["sys"]
    rhoS = cfg["rhoS"]::Vector{Float64}
    bar = cfg["bar"]::Float64
    p_init = cfg["p_init_si"]::Float64
    p_prod = cfg["p_prod_si"]::Float64
    swc = cfg["swc"]::Float64
    sor = cfg["sor"]::Float64

    model = setup_reservoir_model(domain, sys, wells = wells)
    c_comp = [4e-5 / bar, 1e-4 / bar]
    rho_var = ConstantCompressibilityDensities(
        p_ref = p_init,
        density_ref = rhoS,
        compressibility = c_comp,
    )
    kr_var = BrooksCoreyRelativePermeabilities(sys, [2.0, 2.0], [swc, sor])
    replace_variables!(model, PhaseMassDensities = rho_var, RelativePermeabilities = kr_var)

    parameters = setup_parameters(model)
    parameters[:Reservoir][:PhaseViscosities] .= cfg["mu_si"]::Vector{Float64}

    state0 = setup_reservoir_state(model, Pressure = p_init, Saturations = [swc, 1.0 - swc])

    controls = Dict{Symbol, Any}()
    controls[:INJ] = InjectorControl(
        TotalRateTarget(cfg["inj_rate"]::Float64),
        [1.0, 0.0],
        density = rhoS[1],
    )
    p_ctrl = ProducerControl(BottomHolePressureTarget(p_prod))
    for wname in (:PROD1, :PROD2, :PROD3, :PROD4)
        controls[wname] = p_ctrl
    end
    forces = setup_reservoir_forces(model, control = controls)

    n_steps = history_only ? (cfg["n_history_steps"]::Int) : length(cfg["dt"])
    dt_use = cfg["dt"][1:n_steps]

    result = simulate_reservoir(
        state0,
        model,
        dt_use;
        forces = forces,
        parameters = parameters,
        info_level = -1,
        output_substates = false,
        max_timestep = 30.0 * (cfg["day"]::Float64),
    )

    length(result.states) == n_steps || error("Simulation did not complete all reporting steps")

    producers = (:PROD1, :PROD2, :PROD3, :PROD4)
    day = cfg["day"]::Float64
    wrat = hcat([Vector{Float64}(result.wells[w][:wrat]) for w in producers]...)
    orat = hcat([Vector{Float64}(result.wells[w][:orat]) for w in producers]...)
    tot = wrat .+ orat
    wcut = wrat ./ tot
    oil_rate = -orat .* day
    inj_bhp_bar = Vector{Float64}(result.wells[:INJ][:bhp]) ./ bar

    mon = isempty(monitor_steps) ? Int[cfg["n_history_steps"]::Int] : Int.(monitor_steps)
    n_mon = length(mon)
    delta_sw = Matrix{Float64}(undef, n_cells, n_mon)
    delta_p_bar = Matrix{Float64}(undef, n_cells, n_mon)
    for (k, step_idx) in enumerate(mon)
        st = result.states[step_idx]
        sw_k = vec(st[:Saturations][1, :])
        p_k = vec(st[:Pressure])
        @inbounds for i in 1:n_cells
            delta_sw[i, k] = sw_k[i] - swc
            delta_p_bar[i, k] = (p_k[i] - p_init) / bar
        end
    end

    return Dict{String, Any}(
        "times_days" => cfg["times_days"][1:n_steps],
        "water_cut" => wcut,
        "oil_rate" => oil_rate,
        "inj_bhp_bar" => inj_bhp_bar,
        "delta_sw" => delta_sw,
        "delta_p_bar" => delta_p_bar,
    )
end

function simulate_ensemble(
    cfg::Dict{String, Any},
    log_k_ensemble::AbstractMatrix{<:Real};
    history_only::Bool = false,
    monitor_steps = Int[],
)
    n_cells, n_ens = size(log_k_ensemble)
    n_steps = history_only ? (cfg["n_history_steps"]::Int) : length(cfg["dt"])
    mon = isempty(monitor_steps) ? Int[cfg["n_history_steps"]::Int] : Int.(monitor_steps)
    n_mon = length(mon)

    wcut_all = Array{Float64, 3}(undef, n_steps, 4, n_ens)
    oil_all = Array{Float64, 3}(undef, n_steps, 4, n_ens)
    bhp_all = Matrix{Float64}(undef, n_steps, n_ens)
    dsw_all = Array{Float64, 3}(undef, n_cells, n_mon, n_ens)
    dp_all = Array{Float64, 3}(undef, n_cells, n_mon, n_ens)

    for j in 1:n_ens
        out = simulate_one(
            cfg,
            @view(log_k_ensemble[:, j]);
            history_only = history_only,
            monitor_steps = mon,
        )
        wcut_all[:, :, j] = out["water_cut"]
        oil_all[:, :, j] = out["oil_rate"]
        bhp_all[:, j] = out["inj_bhp_bar"]
        dsw_all[:, :, j] = out["delta_sw"]
        dp_all[:, :, j] = out["delta_p_bar"]
    end

    return Dict{String, Any}(
        "times_days" => cfg["times_days"][1:n_steps],
        "water_cut" => wcut_all,
        "oil_rate" => oil_all,
        "inj_bhp_bar" => bhp_all,
        "delta_sw" => dsw_all,
        "delta_p_bar" => dp_all,
    )
end

end
