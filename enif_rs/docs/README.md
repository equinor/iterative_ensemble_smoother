# A Rust Implementation of the Ensemble Information Filter: Benchmarks Against `iterative_ensemble_smoother`

**Author:** Feda Curic · **Date:** December 2026

## Abstract

We present `enif_rs`, a pure-Rust implementation of the Ensemble Information Filter with Multiple Data Assimilation (EnIF-MDA) with Python bindings, built for large numbers of parameters $p$ and observations $m$ and benchmarked against `iterative_ensemble_smoother`.

It combines improvements across all four stages of the algorithm:

- **Stage 1:** parallel construction of the sparse prior neighbourhood structure ([Section 3.1](#31-stages-1-and-2-direct-sparsity-and-factorised-cholesky-factor));

- **Stage 2:** parallel estimation of the sparse triangular prior precision factor $\mathbf{C}$ without explicitly forming $\mathbf{C}^\top\mathbf{C}$ ([Section 3.1](#31-stages-1-and-2-direct-sparsity-and-factorised-cholesky-factor));

- **Stage 3:** coarse-to-fine candidate screening via ridge-regularised High-dimensional Ordinary Least-squares Projection (Ridge-HOLP), followed by local Ridge Orthogonal Matching Pursuit (Ridge-OMP) with Extended Bayesian Information Criterion (EBIC) stopping to learn the sparse observation sensitivity matrix $\mathbf{H}_l$ ([Section 3.2](#32-stage-3-coarse-to-fine-ridge-holp-screening-with-local-ridge-omp)); and

- **Stage 4:** prior-Cholesky Block Conjugate Gradient (Block-CG), applying the posterior precision without forming it explicitly and preconditioning with $\mathbf{C}^{-1}\mathbf{C}^{-\top}$ ([Section 3.3](#33-stage-4-factorised-prior-cholesky-block-cg)).

On synthetic 3D scaling benchmarks (four iterations, $N = 100$ realisations), `enif_rs` is **56× to 713×<sup>&#42;</sup> faster** than Python for $p = 1{,}024$ to $200{,}000$, finishes $p = 524{,}288$ in **14.3 s**, reaches **1,326×<sup>&#42;</sup> speedup** at large observation counts ($m = 4{,}096$ at $p = 200{,}000$), and cuts peak memory by **1.90× to 9.07×**.

As a nonlinear application benchmark, on coupled (closed-loop) 3D `JutulDarcy.jl` reservoir waterflood cases where the simulator runs at every assimilation step, `enif_rs` is **54× to 307×<sup>&#42;</sup> faster** (647 s<sup>&#42;</sup> to 2.11 s on 33×33×16), reduces mean CG iterations from 45.6–81.4 to 12.7–21.0, and matches posterior permeability and withheld forecast continuous ranked probability score (CRPS, a probabilistic error metric where lower is better). [Appendix B](#appendix-b-contribution-of-each-change) breaks down the speedup and memory savings from each change.

## Contents

- [1. Introduction](#1-introduction)
- [2. Main Results](#2-main-results)
  - [2.1 Scaling with Parameter Count *p*](#21-scaling-with-parameter-count-p)
  - [2.2 Scaling with Observation Count *m*](#22-scaling-with-observation-count-m)
  - [2.3 Closed-Loop 3D JutulDarcy Five-Spot Validation](#23-closed-loop-3d-jutuldarcy-five-spot-validation)
  - [2.4 Per-Stage Speedups and Runtime Balance](#24-per-stage-speedups-and-runtime-balance)
- [3. Algorithm and Implementation](#3-algorithm-and-implementation)
  - [3.1 Stages 1 and 2: Direct Sparsity and Factorised Cholesky Factor](#31-stages-1-and-2-direct-sparsity-and-factorised-cholesky-factor)
  - [3.2 Stage 3: Coarse-to-Fine Ridge-HOLP Screening with Local Ridge-OMP](#32-stage-3-coarse-to-fine-ridge-holp-screening-with-local-ridge-omp)
  - [3.3 Stage 4: Factorised Prior-Cholesky Block-CG](#33-stage-4-factorised-prior-cholesky-block-cg)
  - [3.4 Verification](#34-verification)
- [4. Further Work](#4-further-work)
  - [4.1 Optional Spatial Priors with Observation Coordinates](#41-optional-spatial-priors-with-observation-coordinates)
  - [4.2 Accelerating Stage 4 Beyond Half a Million Parameters](#42-accelerating-stage-4-beyond-half-a-million-parameters)
- [5. Conclusion](#5-conclusion)
- [Appendix A: Benchmark Setup](#appendix-a-benchmark-setup)
- [Appendix B: Contribution of Each Change](#appendix-b-contribution-of-each-change)
- [References](#references)

---

## 1. Introduction

Standard ensemble smoothers such as the Ensemble Smoother with Multiple Data Assimilation (ES-MDA) [[3](#ref-emerick2013esmda)] run efficiently in Python because most computation falls into a few large NumPy or SciPy matrix calls. EnIF-MDA [[6](#ref-lunde2026enif)] relies instead on thousands of small, uneven loops over parameters, observations, and realisations.

In Python, these loops add heavy interpreter overhead and rely on multi-process workers that duplicate memory. Compiling the EnIF core in Rust with `faer` [[10](#ref-faercrate)] and `rayon` removes that overhead, shares one ensemble across threads, and enables factorised prior-Cholesky preconditioning and coarse-to-fine sparse regression while keeping Python for the outer workflow.

EnIF-MDA is not tied to any single application domain, and neither is `enif_rs`. The library requires only a prior ensemble, a sparse dependency graph over $p$ parameters (a grid or an arbitrary graph), and $m$ simulated observations from a forward model. Although our nonlinear closed-loop benchmark uses a 3D reservoir simulator, the method and implementation apply equally to other large-scale data assimilation problems.

We benchmark `enif_rs` against `iterative_ensemble_smoother` [[4](#ref-iesrepo)] on synthetic scaling benchmarks and closed-loop 3D waterflood assimilation, presenting runtime, memory, and accuracy first ([Section 2](#2-main-results)) and algorithms next ([Section 3](#3-algorithm-and-implementation)).

To keep comparisons conservative, the Python baseline fixes two bugs in `SPDSolver._solve_cg` [[4](#ref-iesrepo)] (documented in [`EnIFCGBug.md`](../EnIFCGBug.md)) by precomputing the Jacobi diagonal once before the CG loop instead of recomputing it and allocating sparse matrices on every iteration. Direct Rust ports of Python's original algorithms remain in `enif_rs` so [Appendix B](#appendix-b-contribution-of-each-change) can isolate the effect of each change.

## 2. Main Results

All runs execute four-iteration EnIF-MDA ($L = 4$, $N = 100$ realisations, two-hop neighbourhood graph $h = 2$, diagonal $\mathbf{R}$, CG relative tolerance $10^{-5}$, 500-iteration limit) on a 12-core Apple M2 Max with 8-worker Python and multithreaded Rust. Peak memory is measured as total process-tree resident set size.

> **Note on runtime estimates (<sup>&#42;</sup>):** On the largest cases, a full Python run takes 20 min to 2.2 hours (roughly 4.5 hours across all large cases, without running out of memory). Because Python handles each observation in Stage 3 and each realisation in Stage 4 one by one, those points time a small sample (64–200 observations and 10 realisations per iteration using the same intermediate ensembles) and scale proportionally to estimate the full runtime.
>
> These estimates appear as hollow triangles, hatched bars, and asterisks (<sup>&#42;</sup>). Stages 1 and 2 always run in full, and peak memory is always measured directly ([Appendix A](#appendix-a-benchmark-setup)).

### 2.1 Scaling with Parameter Count *p*

Figure 1 and Table 1 sweep parameter count $p$ at fixed $m = 1{,}024$:

- **Runtime:** Four-iteration runtime drops from 3.95 s to 0.071 s at $p = 1{,}024$ (56× faster), from 94.3 s to 0.35 s at $p = 16{,}384$ (267×), and from 3,210 s<sup>&#42;</sup> (54 min) to 4.50 s at $p = 200{,}000$ (713×<sup>&#42;</sup>). At $p = 524{,}288$, `enif_rs` finishes all four iterations in 14.3 s.

- **Peak memory:** Eliminating Python's worker processes reduces peak memory by 4.0× to 9.1× on small and medium grids (97 MB versus 883 MB at $p = 1{,}024$). On large grids ($p \ge 100{,}000$), avoiding explicitly forming $\mathbf{C}^\top\mathbf{C}$ (which has roughly five times as many nonzero entries as $\mathbf{C}$) keeps peak memory 1.93× to 2.20× below Python (1,629 MB versus 3,150 MB at $p = 200{,}000$).

- **Accuracy:** Posterior field CRPS matches or improves on Python on every full comparison (0.4330–0.5059 versus 0.4470–0.5156 for $p \ge 4{,}096$; lower is better).

![Four-iteration EnIF-MDA runtime and peak memory versus parameter count p](figures/fig1_scaling_p.png)

*Figure 1: Four-iteration EnIF-MDA runtime (a) and peak memory (b) versus parameter count $p$ ($m = 1{,}024$, $N = 100$). Because full Python runs take nearly an hour at $p = 200{,}000$, hollow triangles estimate Python runtime by timing a small sample of observations and realisations and scaling proportionally. Peak memory in (b) is measured directly.*

#### Table 1: Four-Iteration EnIF-MDA Scaling with Parameter Count *p*

<!-- BEGIN GENERATED TABLE: tab_scaling_p -->
| *p* | Py Time (s) | Py Mem. (MB) | Rust Total (s) | Rust S3 (s) | Rust CG (s / it.) | Rust Mem. (MB) | Speedup | Mem. ratio | Field CRPS (Py / Rust) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 3.95 | 883 (111) | 0.071 | 0.044 | 0.026 / 15.8 | 97 | 55.8× | 9.07× | 0.4527 / 0.4569 |
| 4,096 | 14.5 | 841 (118) | 0.14 | 0.066 | 0.075 / 14.2 | 127 | 101× | 6.62× | 0.4470 / 0.4330 |
| 16,384 | 94.3 | 1,005 (195) | 0.35 | 0.075 | 0.27 / 12.8 | 250 | 267× | 4.02× | 0.4714 / 0.4732 |
| 49,152 | 500.5 | 1,402 (373) | 1.27 | 0.12 | 1.13 / 12.8 | 534 | 393× | 2.63× | 0.5156 / 0.5059 |
| 100,000 | 1,205<sup>&#42;</sup> | 1,948 (630) | 2.17 | 0.17 | 1.96 / 12.1 | 885 | 556×<sup>&#42;</sup> | 2.20× | — / 0.5269 |
| 200,000 | 3,210<sup>&#42;</sup> | 3,150 (1,187) | 4.50 | 0.26 | 4.17 / 11.2 | 1,629 | 713×<sup>&#42;</sup> | 1.93× | — / 0.4812 |
| 524,288 | — | — | 14.3 | 0.64 | 13.5 / 10.4 | 4,115 | — | — | — / 0.5266 |
<!-- END GENERATED TABLE: tab_scaling_p -->

*Notes:* Runtime, peak memory, and posterior field CRPS at fixed $m = 1{,}024$ observations and $N = 100$ realisations (3D anisotropic Gaussian prior, two-hop grid, $\alpha = [15, 7.5, 3.75, 1.875]$). Python reports `iterative_ensemble_smoother` (`ies`) total process-tree memory with main-process memory in parentheses. Rust (`enif_rs`) uses factorised $\mathbf{C}$, coarse-to-fine Ridge-HOLP with local Ridge-OMP (Stage 3), and prior-Cholesky Block-CG (Stage 4). Asterisks (<sup>&#42;</sup>) mark Python runtimes estimated by timing a sample and scaling proportionally.

### 2.2 Scaling with Observation Count *m*

Figure 2 and Table 2 sweep observation count $m$ at $p = 16{,}384$ (which fits in CPU cache) and $p = 200{,}000$ (which exceeds CPU cache):

- **Runtime:** Large observation counts push Python to 1,183 s<sup>&#42;</sup> at $(16{,}384, 16{,}384)$ and 8,037 s<sup>&#42;</sup> (2.2 hours) at $(200{,}000, 4{,}096)$. In `enif_rs`, Stage 3 stays below 1 s across all four iterations (0.95 s and 0.61 s), lowering total assimilation to 1.81 s (654×<sup>&#42;</sup> faster) and 6.06 s (1,326×<sup>&#42;</sup> faster).

- **Peak memory:** Peak memory stays 1.90× to 4.02× below Python and barely grows with $m$.

![Four-iteration EnIF-MDA runtime and peak memory versus observation count m](figures/fig2_scaling_m.png)

*Figure 2: Four-iteration EnIF-MDA runtime and peak memory versus observation count $m$ ($N = 100$) at $p = 16{,}384$ (top) and $p = 200{,}000$ (bottom). Because full Python runs take up to 2.2 hours at $m = 4{,}096$, hollow triangles estimate Python runtime by timing a small sample and scaling proportionally.*

#### Table 2: Four-Iteration EnIF-MDA Scaling with Observation Count *m*

<!-- BEGIN GENERATED TABLE: tab_scaling_m -->
| *p* | *m* | Py Time (s) | Py Mem. (MB) | Rust Total (s) | Rust S3 (s) | Rust CG (s) | Rust Mem. (MB) | Speedup | Mem. ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 256 | 61.0 | 930 | 0.25 | 0.039 | 0.21 | 239 | 240× | 3.89× |
| 16,384 | 1,024 | 94.3 | 1,005 | 0.35 | 0.075 | 0.27 | 250 | 267× | 4.02× |
| 16,384 | 4,096 | 230.8 | 965 | 0.66 | 0.23 | 0.42 | 276 | 350× | 3.50× |
| 16,384 | 16,384 | 1,183<sup>&#42;</sup> | 1,038 | 1.81 | 0.95 | 0.85 | 379 | 654×<sup>&#42;</sup> | 2.74× |
| 200,000 | 256 | 2,084<sup>&#42;</sup> | 3,154 | 3.79 | 0.20 | 3.52 | 1,622 | 550×<sup>&#42;</sup> | 1.94× |
| 200,000 | 1,024 | 3,210<sup>&#42;</sup> | 3,150 | 4.50 | 0.26 | 4.17 | 1,629 | 713×<sup>&#42;</sup> | 1.93× |
| 200,000 | 4,096 | 8,037<sup>&#42;</sup> | 3,169 | 6.06 | 0.61 | 5.37 | 1,667 | 1,326×<sup>&#42;</sup> | 1.90× |
<!-- END GENERATED TABLE: tab_scaling_m -->

*Notes:* Runtime and peak memory across observation count $m$ ($N = 100$ realisations, $\alpha = [15, 7.5, 3.75, 1.875]$) at $p = 16{,}384$ and $p = 200{,}000$. Rust (`enif_rs`) uses factorised $\mathbf{C}$, coarse-to-fine Ridge-HOLP with local Ridge-OMP (S3), and prior-Cholesky Block-CG (CG). Asterisks (<sup>&#42;</sup>) mark Python runtimes estimated by timing a sample and scaling proportionally.

### 2.3 Closed-Loop 3D JutulDarcy Five-Spot Validation

Figure 3 and Table 3 test `enif_rs` inside a full nonlinear assimilation loop using the 3D reservoir waterflood simulator `JutulDarcy.jl` [[8](#ref-moyner2025jutuldarcy)], configured as a standard five-spot pattern (one central water injector and four corner producers). We use this problem as a realistic benchmark that mixes sparse non-local measurements with numerous local ones, not as a restriction on what EnIF can assimilate.

Each grid assimilates 74 non-local well histories (water cuts, oil rates, injector bottom-hole pressure) plus $p$ cell-level time-lapse (4D) seismic saturation observations ($m = p + 74$), without supplying observation coordinates.

Four-iteration assimilation drops from 5.89 s to 0.11 s on 17×17×4 (53.7×), from 53.2 s to 0.43 s on 25×25×8 (124×), and from 647.4 s<sup>&#42;</sup> to 2.11 s on 33×33×16 (307×<sup>&#42;</sup>, negligible against the 162 s simulator cost). Mean CG iterations fall from 45.6–81.4 to 12.7–21.0 without reaching the 500-iteration limit, while $\mathbf{H}_l$ keeps 3.6 to 3.8 nonzero entries per row.

Posterior field and withheld forecast CRPS stay comparable across the three single-seed runs (Table 3):

- **17×17×4:** `enif_rs` matches Python permeability and water-cut CRPS (0.3883 versus 0.3893; 0.0122 versus 0.0118) and improves oil-rate and pressure CRPS.

- **25×25×8:** Python attains slightly lower CRPS (0.3756 versus 0.3947 for permeability and 0.0144 versus 0.0200 for water cut), though `enif_rs` still cuts prior water-cut CRPS by 80%.

- **33×33×16:** `enif_rs` lowers permeability CRPS from 0.5546 to 0.3583 and withheld water-cut CRPS from 0.0831 to 0.0088.

Across all three grids, `enif_rs` maintains higher 90% prediction-interval coverage for permeability (0.824–0.848 versus 0.816–0.830).

![Closed-loop four-iteration 3D JutulDarcy five-spot validation](figures/fig4_five_spot_closed_loop.png)

*Figure 3: Closed-loop four-iteration 3D JutulDarcy five-spot validation ($N = 100$). (a) Assimilation runtime. Because a full Python run takes about 11 min on 33×33×16, the hatched bar estimates Python runtime by timing a sample and scaling proportionally. (b) Posterior log-permeability CRPS. (c) Withheld water-cut forecast CRPS.*

#### Table 3: Closed-Loop Four-Iteration 3D JutulDarcy Five-Spot Validation

<!-- BEGIN GENERATED TABLE: tab_tier1 -->
| Grid | *p* | Py (s) | Rust (s) | Speedup | CG it. (Py / Rust) | Field CRPS | WCT CRPS | ORAT CRPS | BHP CRPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17×17×4 | 1,156 | 5.89 | 0.11 | 53.7× | 45.6 / 12.7 | 0.5681 → 0.3893 / 0.3883 | 0.0732 → 0.0118 / 0.0122 | 28.09 → 7.37 / 5.71 | 6.44 → 0.91 / 0.80 |
| 25×25×8 | 5,000 | 53.2 | 0.43 | 124× | 70.8 / 14.9 | 0.5768 → 0.3756 / 0.3947 | 0.0996 → 0.0144 / 0.0200 | 16.66 → 4.20 / 7.45 | 35.91 → 2.48 / 3.69 |
| 33×33×16 | 17,424 | 647.4<sup>&#42;</sup> | 2.11 | 307×<sup>&#42;</sup> | 81.4 / 21.0 | 0.5546 → — / 0.3583 | 0.0831 → — / 0.0088 | 14.28 → — / 10.17 | 61.86 → — / 4.41 |
<!-- END GENERATED TABLE: tab_tier1 -->

*Notes:* Four MDA iterations with $N = 100$ realisations, $\alpha = [15, 7.5, 3.75, 1.875]$, diagonal observation covariance, and CG tolerance $10^{-5}$. Each case assimilates 74 well observations plus $p$ cell-level time-lapse (4D) seismic observations ($m = p + 74$). Rust (`enif_rs`) combines factorised prior-Cholesky Block-CG with coarse-to-fine Ridge-HOLP and local Ridge-OMP. CRPS columns show `Prior → Py / Rust` for log-permeability (Field) and withheld forecasts of water cut (WCT), oil rate (ORAT), and injector bottom-hole pressure (BHP). On 33×33×16, the asterisk (<sup>&#42;</sup>) marks Python runtime estimated by timing a sample and scaling proportionally.

### 2.4 Per-Stage Speedups and Runtime Balance

Figure 4 breaks down speedups and `enif_rs` runtime across the four stages:

1. **Stages 1 and 2 are negligible.** Direct parallel sparsity construction and factorised $\mathbf{C}$ fitting finish in 0.073 s at $p = 200{,}000$ and 0.19 s at $p = 524{,}288$ (4.0× to 104× faster than Python).

2. **Stage 3 achieves the largest gain.** Coarse-to-fine Ridge-HOLP with local Ridge-OMP accelerates Stage 3 by 55× at $p = 1{,}024$ up to 6,644×<sup>&#42;</sup> at $p = 200{,}000$ (1,713 s<sup>&#42;</sup> to 0.26 s), staying under 1 s even at $p = 524{,}288$ (0.64 s).

3. **Stage 4 keeps CG iteration counts nearly constant as the grid grows.** Prior-Cholesky preconditioning ([Section 3.3](#33-stage-4-factorised-prior-cholesky-block-cg)) holds mean Block-CG iterations to 10.4–15.8 without reaching the 500-iteration limit, versus 41.5–408 Jacobi CG iterations in Python (57× to 357×<sup>&#42;</sup> faster). Stage 4 therefore accounts for most remaining runtime at half a million parameters (13.5 s of 14.3 s at $p = 524{,}288$).

![Per-stage Python-to-Rust speedup and enif_rs stage runtimes](figures/fig3_mechanisms.png)

*Figure 4: (a) Per-stage Python-to-Rust speedup versus $p$ ($m = 1{,}024$, $N = 100$). (b) Four-iteration `enif_rs` stage runtimes. Stages 1–3 all stay under 1 s up to $p = 524{,}288$.*

## 3. Algorithm and Implementation

Algorithm 1 summarises EnIF-MDA [[3](#ref-emerick2013esmda), [6](#ref-lunde2026enif), [12](#ref-schaefer2021kolesky)]. Both implementations share the same prior ensemble, two-hop graph, Stage 2 penalty $\lambda_i = 2(d_i + 1)$, MDA weights, observation perturbations, and CG tolerance. Written in safe Rust (`#![forbid(unsafe_code)]`) with `rayon`, `faer` [[10](#ref-faercrate)], and PyO3 bindings, `enif_rs` accelerates every stage.

> **Algorithm 1: Ensemble Information Filter with Multiple Data Assimilation (EnIF-MDA)**
>
> **Input:** Prior ensemble $\mathbf{U}^{(0)} \in \mathbb{R}^{p \times N}$, observations $\mathbf{d} \in \mathbb{R}^m$, covariance $\mathbf{R} \in \mathbb{R}^{m \times m}$, forward model $\mathcal{G}\colon \mathbb{R}^p \to \mathbb{R}^m$, graph $G = (V, E)$, radius $h \in \mathbb{N}$, and weights $`\{\alpha_l\}_{l=1}^{L}`$ with $`\sum_{l=1}^{L} \alpha_l^{-1} = 1`$.
>
> **Output:** Posterior ensemble $\mathbf{U}^{(L)} \in \mathbb{R}^{p \times N}$.
>
> **Phase 1 — Prior precision estimation**
>
> 1. Construct lower-triangular sets $`\mathcal{N}_i = \{j < i : \mathrm{dist}_G(i, j) \le h\}`$ of $\mathbf{C} \in \mathbb{R}^{p \times p}$, with $d_i = |\mathcal{N}_i|$.
>
> 2. Standardise rows of $\mathbf{U}^{(0)}$ with scales $\sigma_i$ to form $\tilde{\mathbf{U}} \in \mathbb{R}^{p \times N}$ with rows $\tilde{\mathbf{u}}_i^\top$.
>
> 3. **For** $i = 1, \dots, p$:
>
>    - **If** $d_i > 0$:
>      - Solve $`(\tilde{\mathbf{U}}_{\mathcal{N}_i} \tilde{\mathbf{U}}_{\mathcal{N}_i}^\top + \lambda_i \mathbf{I})\boldsymbol{\beta}_i = \tilde{\mathbf{U}}_{\mathcal{N}_i} \tilde{\mathbf{u}}_i`$ ($\lambda_i = 2(d_i + 1)$); set $`\gamma_i \leftarrow \lVert\tilde{\mathbf{u}}_i\rVert_2^2 - (\tilde{\mathbf{U}}_{\mathcal{N}_i} \tilde{\mathbf{u}}_i)^\top \boldsymbol{\beta}_i`$.
>      - Set $C_{ii} \leftarrow \sqrt{N / \gamma_i} / \sigma_i$ and $C_{ij} \leftarrow -\beta_{i, j}\sqrt{N / \gamma_i} / \sigma_j$ for $j \in \mathcal{N}_i$.
>
>    - **Else:** set $C_{ii} \leftarrow 1 / \sigma_i$.
>
> 4. Define $\mathbf{\Lambda}^{(0)} = \mathbf{\Lambda}_x = \mathbf{C}^\top \mathbf{C}$ (explicit in Python, factorised in `enif_rs`).
>
> **Phase 2 — Multiple data assimilation**
>
> 5. **For** $l = 1, \dots, L$:
>
>    - Evaluate $\mathbf{Y}^{(l-1)} \in \mathbb{R}^{m \times N}$ via $\mathbf{y}_j^{(l-1)} \leftarrow \mathcal{G}(\mathbf{u}_j^{(l-1)})$.
>
>    - Fit sparse $\mathbf{H}_l \in \mathbb{R}^{m \times p}$ (boosted regression in Python; Ridge-HOLP + Ridge-OMP in `enif_rs`).
>
>    - Compute diagonal residual variance $`\mathbf{C}_{r, l}`$ of $`\mathbf{Y}^{(l-1)} - \mathbf{H}_l \mathbf{U}^{(l-1)}`$; set $`\mathbf{\Lambda}_{\varepsilon+r, l} \leftarrow (\alpha_l \mathbf{R} + \mathbf{C}_{r, l})^{-1}`$.
>
>    - Draw $`\boldsymbol{\varepsilon}_{l, j} \sim \mathcal{N}(\mathbf{0}, \alpha_l \mathbf{R})`$ and form $`\mathbf{D}_l`$ with columns $`\mathbf{d} + \boldsymbol{\varepsilon}_{l, j}`$.
>
>    - Accumulate $`\mathbf{\Lambda}^{(l)} \leftarrow \mathbf{\Lambda}^{(l-1)} + \mathbf{H}_l^\top \mathbf{\Lambda}_{\varepsilon+r, l} \mathbf{H}_l`$ (applied without forming $\mathbf{\Lambda}^{(l)}$ explicitly).
>
>    - Solve $`\mathbf{\Lambda}^{(l)} \Delta\mathbf{U}^{(l)} = \mathbf{H}_l^\top \mathbf{\Lambda}_{\varepsilon+r, l}(\mathbf{D}_l - \mathbf{Y}^{(l-1)})`$ via CG (Jacobi in Python; prior-Cholesky Block-CG in `enif_rs`).
>
>    - Update $\mathbf{U}^{(l)} \leftarrow \mathbf{U}^{(l-1)} + \Delta\mathbf{U}^{(l)}$.
>
> 6. **Return** $\mathbf{U}^{(L)}$.

### 3.1 Stages 1 and 2: Direct Sparsity and Factorised Cholesky Factor

Python expands the graph with `networkx`, loops sequentially over parameters, and forms $\mathbf{\Lambda}_x = \mathbf{C}^\top\mathbf{C}$ explicitly — creating roughly five times as many nonzero entries as $\mathbf{C}$ on 3D two-hop grids.

Instead, `enif_rs` builds the sparse lower-triangular structure (Compressed Sparse Row format) in parallel, transposes $\mathbf{U}^{(0)}$ to contiguous $(p, N)$ memory layout, solves the $d_i \times d_i$ ridge systems in parallel with `faer`, and retains $\mathbf{C}$ directly.

### 3.2 Stage 3: Coarse-to-Fine Ridge-HOLP Screening with Local Ridge-OMP

For each of the $m$ simulated observations, Stage 3 learns one row of $\mathbf{H}_l$: a sparse linear approximation expressing how that observation varies with a small subset of the $p$ model parameters, estimated from a small ensemble of $N$ realisations ($N \ll p$) and without using spatial coordinates for the observations (see [Section 4.1](#41-optional-spatial-priors-with-observation-coordinates) on optional observation coordinates). This is difficult because parameters far outnumber realisations and neighbouring grid cells are strongly correlated, so many parameters move together.

Python fits $\mathbf{H}_l$ via leave-one-out boosted regression across `joblib` workers, running $T$ boosting iterations per observation (140–185 in our benchmarks, each scanning all $p$ parameters) before pruning coefficients below $2\eta/\sqrt{N}$ (where $\eta = 0.5$ is the boosting learning rate) and retaining only $s$ nonzero weights per row — costing $\mathcal{O}(T m p N)$ with $T \gg s$.

To avoid scanning all $p$ parameters hundreds of times, `enif_rs` uses a two-step screening and fitting strategy: narrow the $p$ parameters to a diverse shortlist of 64 candidates per observation (Steps 1–2), fit a sparse regression only on that shortlist (Step 3), and run a second screening pass only for observations that remain poorly explained (Step 4).

Following standard regression layout (transposed relative to Algorithm 1), we place realisations in rows and standardise each column to mean 0 and unit variance to form $\tilde{\mathbf{U}} \in \mathbb{R}^{N \times p}$ and $\tilde{\mathbf{Y}} \in \mathbb{R}^{N \times m}$, then rescale the learned weights back to original units when assembling $\mathbf{H}_l$.

#### Step 1: Decorrelated Screening (Ridge-HOLP)

*High-dimensional Ordinary Least-squares Projection: Wang & Leng [[13](#ref-wang2016holp)]; corrigendum by Wang, Leng & Boot [[14](#ref-wang2021corrigendum)].*

##### Why not ordinary least squares, and why not plain correlation?

Because $p \gg N$, standard multivariate linear regression $(\tilde{\mathbf{U}}^\top\tilde{\mathbf{U}})^{-1}\tilde{\mathbf{U}}^\top\tilde{\mathbf{Y}}$ does not exist — the $p \times p$ matrix $\tilde{\mathbf{U}}^\top\tilde{\mathbf{U}}$ has rank at most $N - 1$ and cannot be inverted.

The simplest alternative is to drop the matrix inverse and score each parameter individually by its pairwise (marginal) correlation with the observation, $\tilde{\mathbf{U}}^\top\tilde{\mathbf{Y}}$ (equivalently, $p$ separate one-variable regressions ignoring how parameters correlate with one another — known as *Sure Independence Screening*, or SIS; Fan & Lv [[5](#ref-fan2008sis)], Section 2.1, Equation (2)).

On spatially correlated fields, however, simple pairwise correlation assigns high scores to large regions around a sensitive cell because neighbouring parameters vary together, and it can miss a directly influential parameter whose effect is partially offset by correlated neighbours. Adding a ridge penalty, $(\tilde{\mathbf{U}}^\top\tilde{\mathbf{U}} + \gamma \mathbf{I}_p)^{-1}\tilde{\mathbf{U}}^\top\tilde{\mathbf{Y}}$, makes the matrix invertible and reduces the effect of shared correlation across neighbours, separating direct sensitivities more clearly.

##### Solving in *N* × *N* Dimensions and the Role of *γ*

Forming or inverting a $p \times p$ matrix (e.g., $200{,}000 \times 200{,}000$) is infeasible, so `enif_rs` instead forms the small $N \times N$ inner-product matrix $\mathbf{G}_N = \tilde{\mathbf{U}}\tilde{\mathbf{U}}^\top$ (e.g., $100 \times 100$) once across all $m$ observations ($\mathcal{O}(N^2 p)$; Wang & Leng [[13](#ref-wang2016holp)], Section 2.1) and solves for $\mathbf{Q}$. By the Sherman–Morrison–Woodbury identity (Wang & Leng [[13](#ref-wang2016holp)], Section 2.1 and Supplementary Materials, Part A):

```math
(\mathbf{G}_N + \gamma \mathbf{I}_N)\mathbf{Q} = \tilde{\mathbf{Y}},
\qquad
\tilde{\mathbf{U}}^\top \mathbf{Q}
= (\tilde{\mathbf{U}}^\top\tilde{\mathbf{U}} + \gamma \mathbf{I}_p)^{-1}\tilde{\mathbf{U}}^\top\tilde{\mathbf{Y}}.
```

This produces the exact same ridge scores as the $p \times p$ system while reducing any parameter's score for an observation to a single length-$N$ dot product. The damping parameter $\gamma$ trades off de-correlation against stability:

- **As $\gamma \to \infty$:** $\gamma\mathbf{I}_p$ dominates $\tilde{\mathbf{U}}^\top\tilde{\mathbf{U}}$ and the ranking reduces to simple pairwise correlations (SIS).

- **As $\gamma \to 0^+$:** the projection approaches minimum-norm least squares (pure HOLP; Wang & Leng [[13](#ref-wang2016holp)], Section 2.1, Equation (1)), which attempts full de-correlation but amplifies sampling noise in directions where the ensemble has little variation (small singular values).

##### Choosing *γ* and why Step 1 is only a filter

Because centring removes one degree of freedom (columns sum to zero), $\mathbf{G}_N$ is singular and requires a positive ridge $\gamma > 0$ (Wang & Leng [[13](#ref-wang2016holp)], Section 2.1). Rather than using a fixed constant $r$ (Wang & Leng [[13](#ref-wang2016holp)], Section 3.1, Assumption A3; Section 3.2, Theorem 3; and Sections 4–5, which assume the parameter covariance stays well-conditioned as $p$ grows), `enif_rs` scales $\gamma$ with the average diagonal entry (equivalently, the average eigenvalue) of $\mathbf{G}_N$:

```math
\gamma = c\,\frac{\mathrm{tr}(\mathbf{G}_N)}{N} = c\,p_{\mathrm{active}}
```

where $p_{\mathrm{active}}$ is the number of parameters with nonzero variance across the ensemble and $c = 0.1$ by default (configurable via `holp_ridge_frac`).

Although $\mathbf{G}_N$ remains $N \times N$, each entry $`(\mathbf{G}_N)_{a,b} = \sum_{j=1}^{p}\tilde{U}_{a,j}\tilde{U}_{b,j}`$ sums over all $p$ parameters, so its diagonal entries and eigenvalues scale with $p_{\mathrm{active}}$ as a spatial mesh is refined (with mean eigenvalue $`\mathrm{tr}(\mathbf{G}_N)/N = p_{\mathrm{active}}`$). Keeping the ridge at a fixed fraction ($10\%$ by default) of the mean eigenvalue therefore keeps the level of regularisation independent of grid resolution on both rough and smooth random fields, whereas a fixed $r$ would become negligible relative to $\mathbf{G}_N$ as $p$ grows and amplify sampling noise.

Finally, because the corrigendum by Wang, Leng & Boot [[14](#ref-wang2021corrigendum)] (correcting Lemma 5 in the Supplementary Materials, Part C of Wang & Leng [[13](#ref-wang2016holp)]) restricts Theorem 3's ranking guarantee to a narrower class of covariance models (Condition C1) than general spatially correlated fields, `enif_rs` uses Ridge-HOLP only as a fast candidate screener and leaves final parameter selection to Steps 3–4.

#### Step 2: Block-Diverse Coarse-to-Fine Screening

*Variable grouping and centroid matching: Fan & Lv [[5](#ref-fan2008sis)]; Mendoza & Rusu [[7](#ref-mendoza2014stmp)].*

Even with $\mathbf{Q}$ precomputed, scoring all $p$ parameters for every observation would still cost $\mathcal{O}(m p N)$. Because nearby parameters behave similarly, `enif_rs` groups them into contiguous blocks of size $b$ on the Stage 1 grid (4×4×4 sub-cubes) or graph $G$ (breadth-first clusters; analogous to variable grouping in Fan & Lv [[5](#ref-fan2008sis)], Section 4.1.2, and distinct from splitting realisations in Divide-HOLP in Wang & Leng [[13](#ref-wang2016holp)], Section 5) and summarises each block by one unit-length average vector (its centroid, stored in 32-bit floating point, `f32`, for fast matrix multiplication).

A coarse pass scores only the $p/b$ block centroids against $\mathbf{Q}$ (analogous to centroid matching in Mendoza & Rusu [[7](#ref-mendoza2014stmp)], Section III-C, Algorithm 2) and searches only within the top $q = 32$ blocks.

Keeping at most the top 2 parameters per block (64 candidates total) rather than the global top 64 prevents a single strongly correlated region on a fine grid from taking all 64 candidate positions and excluding other relevant regions, while cutting per-observation screening cost from $\mathcal{O}(p N)$ to $\mathcal{O}((p/b + qb)N)$ (on top of the shared $\mathcal{O}(N^2 p + N^3)$ inner-product matrix setup).

#### Step 3: Local Ridge-OMP with EBIC

On the 64 shortlisted candidates for each observation, `enif_rs` runs Orthogonal Matching Pursuit (OMP; Pati, Rezaiifar & Krishnaprasad [[9](#ref-pati1993omp)], Section 2.1) in 64-bit floating point (`f64`). Starting from an empty model, OMP repeatedly picks whichever remaining candidate correlates most strongly with the part of the observation still unexplained (the current residual), adds it to the selected set, and refits all selected weights jointly.

Adding a small ridge penalty ($\lambda = 3$) stabilises the weights when two chosen neighbours are strongly correlated at small ensemble size $N$, and incremental Cholesky updates append one row at a time to the small $k \times k$ factor $\mathbf{L}_k$ instead of recomputing the factorisation at every step (Rubinstein, Zibulevsky & Elad [[11](#ref-rubinstein2008batchomp)], Section 2.1, Equations (2.3)–(2.4) and Algorithm 2).

To decide how many parameters $k$ to keep before fitting sampling noise, OMP tracks the Extended Bayesian Information Criterion (EBIC; Chen & Chen [[1](#ref-chen2008ebic)], Section 2, using the standard $k \ln p$ upper bound for $\ln\binom{p}{k}$ as in Wang & Leng [[13](#ref-wang2016holp)], Section 4.4) with $\gamma_{\mathrm{e}} = 0.5$:

```math
\mathrm{EBIC}_{\gamma_{\mathrm{e}}}(k)
= N \ln\!\left(\frac{\mathrm{RSS}_k}{N}\right)
+ \mathrm{df}_k \ln N
+ 2\gamma_{\mathrm{e}} k \ln p.
\tag{1}
```

The three terms trade off accuracy against keeping the number of parameters small:

- $N \ln(\mathrm{RSS}_k / N)$ rewards lowering the residual sum of squares $\mathrm{RSS}_k$;

- $\mathrm{df}_k \ln N$ is the standard BIC complexity penalty using the ridge fit's exact effective degrees of freedom $`\mathrm{df}_k = k - \lambda\lVert\mathbf{L}_k^{-1}\rVert_F^2`$ (slightly smaller than $k$ because the ridge penalty shrinks weights, updated incrementally alongside $\mathbf{L}_k$); and

- $2\gamma_{\mathrm{e}} k \ln p$ penalises searching across all $p$ original parameters (not just the 64 shortlisted ones) to guard against spurious correlations that occur by chance when $p$ is large.

OMP stops once EBIC fails to improve for 2 consecutive steps (or reaches $k = 20$) and keeps the parameter subset with the lowest EBIC.

#### Step 4: Conditional Second Pass on Residuals

*Iterative residual screening: Fan & Lv [[5](#ref-fan2008sis)]; Wang & Leng [[13](#ref-wang2016holp)].*

Pass 1 can occasionally miss a real sensitivity — for example, when a dominant region overshadows a weaker secondary region along a non-local flow path between wells, or when opposite-sign sensitivities inside one coarse block partially cancel in its centroid. If Pass 1 already explains at least 85% of an observation's variance (standardised residual mean squared error $\le 0.15$, typical for local observations), `enif_rs` stops immediately.

Otherwise, it applies Ridge-HOLP screening to the zero-mean residual from Pass 1 to select 16 additional blocks (analogous to iterative screening in Fan & Lv [[5](#ref-fan2008sis)], Section 4.1.1, and Iterative-HOLP in Wang & Leng [[13](#ref-wang2016holp)], Section 4), refits on the merged candidate pool with a slightly stricter EBIC penalty ($\gamma_{\mathrm{e}} = 0.65$), and keeps the expanded model only if the residual mean squared error drops by at least 0.03.

### 3.3 Stage 4: Factorised Prior-Cholesky Block-CG

Python runs SciPy's single-column Jacobi CG sequentially for each of the $N$ realisations, where iteration counts grow with grid size. Instead, `enif_rs` applies $\mathbf{\Lambda}_x \mathbf{V} = \mathbf{C}^\top(\mathbf{C}\mathbf{V})$ directly without forming $\mathbf{\Lambda}_x$, and solves for 4 realisations at a time in parallel via `faer` Block-CG with exact prior-Cholesky preconditioning $\mathbf{M}^{-1} = \mathbf{C}^{-1}\mathbf{C}^{-\top}$:

```math
\mathbf{C}^{-\top} \mathbf{\Lambda}^{(l)} \mathbf{C}^{-1}
= \mathbf{I} + \sum_{k=1}^{l} \mathbf{C}^{-\top} \mathbf{H}_k^\top \mathbf{\Lambda}_{\varepsilon+r, k} \mathbf{H}_k \mathbf{C}^{-1}.
\tag{2}
```

This removes prior spatial ill-conditioning completely (all eigenvalues of the preconditioned matrix are at least 1). Each 4-column block scales convergence tolerances per realisation, orthonormalises search directions via pivoted QR, and falls back to single-column CG if columns become linearly dependent. Both diagonal and full (dense) observation covariances $\mathbf{R}$ are supported.

> **What is preconditioning?**
>
> Conjugate Gradient (CG) converges in a few steps when the matrix $\mathbf{A}$ scales all directions similarly ($\mathbf{A} \approx \mathbf{I}$), but requires hundreds of steps when strong correlations make some directions much steeper than others (an ill-conditioned system). Preconditioning multiplies the system by an easy-to-invert approximation $\mathbf{M}^{-1} \approx \mathbf{A}^{-1}$ to solve $\mathbf{M}^{-1}\mathbf{A}\mathbf{x} = \mathbf{M}^{-1}\mathbf{b}$ instead: the solution $\mathbf{x}$ is unchanged, while the preconditioned matrix is much better scaled across directions.
>
> - **Jacobi preconditioning** approximates $\mathbf{\Lambda}^{(l)}$ by its diagonal alone, which is cheap but ignores correlations between neighbouring grid cells — so conditioning worsens on larger grids and CG iterations increase.
>
> - **Prior-Cholesky preconditioning** reuses Stage 2's sparse triangular factor $\mathbf{C}$ ($\mathbf{\Lambda}_x = \mathbf{C}^\top\mathbf{C}$) to invert the prior term exactly via fast triangular solves, removing the prior spatial correlations and keeping CG to roughly 10–20 iterations regardless of grid size.

### 3.4 Verification

- **Rust property tests** verify Stage 2 and Stage 3 optimality conditions (Karush–Kuhn–Tucker conditions), consistency under shifting and rescaling, independence from observation ordering, exact agreement between single-step and multi-step assimilation on linear-Gaussian problems, and agreement between linear solvers.

- **Cross-language tests** verify that `enif_rs`'s direct Rust ports of Python's boosting and Jacobi solvers match Python within $10^{-9}$.

## 4. Further Work

Two natural directions could extend `enif_rs` further while preserving its general, graph-based interface.

### 4.1 Optional Spatial Priors with Observation Coordinates

Stage 3 currently learns $\mathbf{H}_l$ without observation coordinates, keeping `enif_rs` applicable to arbitrary forward models and non-spatial measurements (such as global summaries or scalar parameters). Unlike ES-MDA — where observation coordinates are typically used to apply distance localisation to the Kalman gain $\mathbf{K}$ — spatial propagation in EnIF is already handled by the prior precision $\mathbf{\Lambda}_x = \mathbf{C}^\top\mathbf{C}$, so $\mathbf{H}_l$ only needs to capture direct physical sensitivity $`\mathbb{E}[\nabla_{\mathbf{u}} \mathcal{G}(\mathbf{u})]`$.

Because Stage 3 already finishes in under 1 s across our scaling benchmarks (though it accounts for roughly 60% of the 2.11 s assimilation time when $m \approx p$ with cell-level 4D seismic), the main benefit of optional observation coordinates is **statistical accuracy of $\mathbf{H}_l$ at small ensemble size $N$**, rather than runtime alone:

- **Why hard cutoffs are risky.** Restricting regression strictly to a small neighbourhood $\mathcal{S}_i$ around observation $i$ works well for genuinely local sensors (such as cell-level 4D seismic), cutting the EBIC search-space penalty from $\ln p$ to $\ln |\mathcal{S}_i|$ and eliminating distant false positives.

  For non-local measurements (such as well water cuts, oil rates, and bottom-hole pressure, which depend on permeability along entire injector–producer flow paths or across connected regions), however, a hard distance cutoff would drop real long-range sensitivities and bias $\mathbf{H}_l$.

- **Soft spatial priors (local candidate inclusion and distance-weighted EBIC).** In Chen & Chen [[1](#ref-chen2008ebic)], Section 2, the $2\gamma_{\mathrm{e}} k \ln p$ penalty in Equation (1) comes from a uniform prior over all $\binom{p}{k}$ parameter subsets. When observation coordinates (or graph distances $d_G(i, j)$) are supplied, that uniform prior could be replaced by a distance-weighted prior with a small nonzero weight for distant parameters, paired with always including a small local neighbourhood around observation $i$ in its Stage 3 candidate shortlist while retaining global Ridge-HOLP blocks.

  Local cells would never be lost to coarse-block cancellation and would pay a smaller complexity penalty, while strong distant sensitivities could still enter when supported by ensemble signal — and observations without coordinates would use the uniform penalty automatically without breaking the shared $\mathbf{G}_N$ factorisation.

- **Combining co-located observations.** When multiple observations share a location (such as a time series of water cuts, oil rates, and pressures at the same well), combining screening scores across those observations could improve signal-to-noise ratio over shared sensitive regions without imposing a short spatial radius.

### 4.2 Accelerating Stage 4 Beyond Half a Million Parameters

With Stages 1–3 each under 1 s up to $p = 524{,}288$, Stage 4 prior-Cholesky Block-CG accounts for 93%–94% of total assimilation runtime at $p \ge 200{,}000$ (13.5 s of 14.3 s at $p = 524{,}288$; Table 1). Because the triangular solves $\mathbf{C}^{-1}\mathbf{C}^{-\top}$ and sparse products $\mathbf{C}^\top(\mathbf{C}\mathbf{V})$ are limited by memory bandwidth on large grids, three directions could reduce runtime further:

- **Mixed-precision preconditioning:** storing $\mathbf{C}$ in 32-bit floating point (`f32`) inside 64-bit (`f64`) Block-CG;

- **Larger column blocks:** solving more realisations simultaneously so $\mathbf{C}$ is read from memory fewer times; and

- **Running on GPUs:** accelerating the memory-intensive sparse matrix products and triangular solves at very large $p$.

## 5. Conclusion

Compared with `iterative_ensemble_smoother`, pairing compiled Rust with factorised prior-Cholesky Block-CG and coarse-to-fine Ridge-HOLP and Ridge-OMP removes the main EnIF-MDA bottlenecks at large $p$ and $m$.

Across synthetic 3D scaling benchmarks and a coupled `JutulDarcy.jl` reservoir benchmark, `enif_rs` runs **54× to 1,326×<sup>&#42;</sup> faster** using **1.90× to 9.07× less memory**, with comparable field and withheld forecast CRPS. [Appendix B](#appendix-b-contribution-of-each-change) attributes these gains stage by stage.

---

## Appendix A: Benchmark Setup

- **Hardware and software:** 12-core Apple M2 Max (32 GB RAM, macOS) with Python 3.12.14, NumPy 2.4.6, SciPy 1.17.1, `rustc 1.91.1`, and `faer` [[10](#ref-faercrate)], using 8 Python worker processes and default `rayon` threads.

- **Shared EnIF-MDA parameters:** $L = 4$ MDA steps ($\alpha = [15, 7.5, 3.75, 1.875]$), $N = 100$ realisations, two-hop prior precision ($h = 2$), diagonal $\mathbf{R}$, relative tolerance $10^{-5}$, and a 500-iteration limit.

### Isolated 3D Scaling

3D anisotropic Gaussian priors are generated via FFT circulant embedding [[2](#ref-dietrich1997circulant)] with a synthetic nonlinear local observation map, sweeping $p$ at $m = 1{,}024$ (Table 1) and $m$ at $p = 16{,}384$ and $200{,}000$ (Table 2).

Each run executes in a fresh subprocess from pre-generated arrays, measuring total process-tree peak memory. When $pm > 10^8$ or $p > 55{,}000$, Python times 64 observations in Stage 3 and 10 realisations in Stage 4 using the same intermediate ensembles and scales the timings linearly.

### Closed-Loop 3D JutulDarcy Validation

Four-iteration nonlinear two-phase waterflood assimilation with `JutulDarcy.jl` [[8](#ref-moyner2025jutuldarcy)] runs across three 3D grids, assimilating 74 well histories and $p$ cell-level time-lapse (4D) seismic observations (Table 3). On 33×33×16, Python times 200 observations in Stage 3 and 10 realisations in Stage 4 using the same intermediate ensembles and scales the timings linearly.

## Appendix B: Contribution of Each Change

To separate compiled execution from solver and regression upgrades, `enif_rs` retains direct ports of Python's explicit $\mathbf{\Lambda}_x$ Jacobi solver and Stage 3 boosted regression. Figure 5 and Tables 4–6 compare four configurations on identical data and seeds as each change is added in turn:

1. **Python (`ies`)** — baseline implementation.

2. **Rust Jacobi + boosting** — direct port with explicit $\mathbf{\Lambda}_x$ and 8-column Jacobi Block-CG.

3. **Rust Cholesky + boosting** — factorised $\mathbf{C}$ and 4-column prior-Cholesky Block-CG (Equation (2)), with exact boosting.

4. **Rust Cholesky + HOLP-OMP** — replacing Stage 3 boosting with coarse-to-fine Ridge-HOLP and local Ridge-OMP.

![Runtime and peak memory across progressive variants](figures/fig5_ablation.png)

*Figure 5: Runtime (a) and peak memory (b) across parameter count $p$ ($m = 1{,}024$, $N = 100$) as each change is added in turn.*

### Compiled Rust (Jacobi and Boosting)

Porting Python's exact algorithm to Rust already gives 3.3× to 16.3×<sup>&#42;</sup> speedup up to $p = 200{,}000$ (Table 4). However, explicit $\mathbf{C}^\top\mathbf{C}$ creates 4.5×–5.2× more nonzero entries than $\mathbf{C}$ (keeping peak memory near Python at $p = 200{,}000$: 2,858 versus 3,150 MB), and Jacobi CG still reaches the 500-iteration limit on 54 realisations at $p = 524{,}288$.

### Prior-Cholesky Preconditioning (Cholesky and Boosting)

Retaining $\mathbf{C}$ directly avoids those extra nonzero entries, cuts peak memory nearly in half (1,625 versus 2,858 MB at $p = 200{,}000$), and holds mean CG iterations to 8.7–14.9 without reaching the iteration limit, reducing total time from 691.2 s to 215.8 s at $p = 524{,}288$. Stage 3 boosting then represents 94%–97% of remaining runtime across $p$ (and up to 99% at large observation counts).

### Stage 3 Ridge-HOLP and Ridge-OMP (Cholesky and HOLP-OMP)

Replacing boosting accelerates Stage 3 by 26×–325× across $p$ (203.4 s to 0.64 s at $p = 524{,}288$), and by 146× at $(16{,}384, 16{,}384)$ and 570× at $(200{,}000, 4{,}096)$ at large observation counts (Table 5). Peak memory remains comparable, $\mathbf{H}_l$ is sparser (2.5–4.9 versus 8.0–10.5 nonzero entries per row), and field CRPS is lower on 8 of 12 distinct test cases (within 0.002 on two more).

On closed-loop 3D `JutulDarcy.jl` (Table 6), Stage 3 speeds up by 16.6×–88.4× (116.9 s to 1.32 s on 33×33×16). Because HOLP-OMP is a different sparse regression method rather than an exact reformulation of boosting, single-seed trajectories differ slightly: boosting has lower CRPS on 25×25×8, while HOLP-OMP matches field CRPS on 17×17×4, lowers permeability, water-cut, and oil-rate CRPS on 33×33×16, and raises 90% prediction-interval coverage for permeability on all three grids (0.824–0.848 versus 0.763–0.829).

Both Stage 3 estimators remain available in `enif_rs`.

### Detailed Comparison Tables

#### Table 4: Progressive Comparison Across Parameter Count *p*

<!-- BEGIN GENERATED TABLE: tab_app_ablation_p -->
| *p* | Fill (Λ<sub><i>x</i></sub> / **C**) | Py Total (s) | Jacobi+boosting Total (s) | Jacobi+boosting CG / MB | Chol.+boosting Total (s) | Chol.+boosting S3 (s) | Chol.+boosting CG / MB | HOLP-OMP Total (s) | HOLP-OMP S3 (s) | HOLP-OMP CG / MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 4.5× | 3.95 | 1.21 | 34 / 105 | 1.16 | 1.13 | 14.9 / 102 | 0.071 | 0.044 | 15.8 / 97 |
| 4,096 | 4.6× | 14.5 | 3.11 | 71 / 158 | 2.92 | 2.83 | 13.7 / 136 | 0.14 | 0.066 | 14.2 / 127 |
| 16,384 | 5.0× | 94.3 | 10.9 | 112 / 353 | 9.00 | 8.74 | 11.1 / 270 | 0.35 | 0.075 | 12.8 / 250 |
| 49,152 | 5.1× | 500.5 | 35.9 | 191 / 876 | 24.4 | 23.4 | 10.9 / 540 | 1.27 | 0.12 | 12.8 / 534 |
| 100,000 | 5.1× | 1,205<sup>&#42;</sup> | 85.5 | 260 / 1,590 | 46.5 | 44.7 | 10.1 / 878 | 2.17 | 0.17 | 12.1 / 885 |
| 200,000 | 5.2× | 3,210<sup>&#42;</sup> | 197.0 | 332 / 2,858 | 87.8 | 83.9 | 9.5 / 1,625 | 4.50 | 0.26 | 11.2 / 1,629 |
| 524,288 | 5.2× | — | 691.2 | 472 (54) / 5,823 | 215.8 | 203.4 | 8.7 / 3,966 | 14.3 | 0.64 | 10.4 / 4,115 |
<!-- END GENERATED TABLE: tab_app_ablation_p -->

*Notes:* Four MDA iterations at $m = 1{,}024$ and $N = 100$, adding each change in turn: Python (`ies`), Rust Jacobi + boosting (direct port with explicit $\mathbf{\Lambda}_x = \mathbf{C}^\top\mathbf{C}$), Rust Cholesky + boosting (factorised $\mathbf{C}$ and prior-Cholesky Block-CG), and Rust Cholesky + HOLP-OMP (replacing Stage 3 boosting with coarse-to-fine Ridge-HOLP and Ridge-OMP). Fill gives the ratio of nonzero entries $\mathrm{nnz}(\mathbf{\Lambda}_x)/\mathrm{nnz}(\mathbf{C})$, which the two Cholesky variants avoid. Parentheses on Jacobi CG show the number of solves across the four iterations that reached the 500-iteration limit; both Cholesky variants always converged within the limit.

#### Table 5: Progressive Comparison Across Observation Count *m*

<!-- BEGIN GENERATED TABLE: tab_app_ablation_m -->
| *p* | *m* | Py Total (s) | Jacobi+boosting Total (s) | Chol.+boosting S3 (s) | Chol.+boosting Total (s) | HOLP-OMP S3 (s) | HOLP-OMP Total (s) | S3 Speedup (B / H) | Field CRPS (boosting / HOLP) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 256 | 61.0 | 4.41 | 2.04 | 2.23 | 0.039 | 0.25 | 52.4× | 0.4703 / 0.4725 |
| 16,384 | 1,024 | 94.3 | 10.9 | 8.74 | 9.00 | 0.075 | 0.35 | 116× | 0.4745 / 0.4732 |
| 16,384 | 4,096 | 230.8 | 37.8 | 36.3 | 36.8 | 0.23 | 0.66 | 157× | 0.4872 / 0.4652 |
| 16,384 | 16,384 | 1,183<sup>&#42;</sup> | 144.2 | 138.7 | 139.7 | 0.95 | 1.81 | 146× | 0.5115 / 0.4897 |
| 200,000 | 256 | 2,084<sup>&#42;</sup> | 146.9 | 21.4 | 24.7 | 0.20 | 3.79 | 110× | 0.4849 / 0.4860 |
| 200,000 | 1,024 | 3,210<sup>&#42;</sup> | 197.0 | 83.9 | 87.8 | 0.26 | 4.50 | 325× | 0.4873 / 0.4812 |
| 200,000 | 4,096 | 8,037<sup>&#42;</sup> | 443.8 | 349.8 | 355.1 | 0.61 | 6.06 | 570× | 0.4971 / 0.4878 |
<!-- END GENERATED TABLE: tab_app_ablation_m -->

*Notes:* Four MDA iterations with $N = 100$ at $p = 16{,}384$ and $p = 200{,}000$. Stage 3 speedup compares Rust Cholesky + HOLP-OMP against Rust Cholesky + boosting. Field CRPS compares Rust Cholesky + boosting against HOLP-OMP (lower is better).

#### Table 6: Closed-Loop 3D JutulDarcy Stage 3 Comparison

<!-- BEGIN GENERATED TABLE: tab_app_ablation_tier1 -->
| Grid | boosting S3 / Total (s) | HOLP-OMP S3 / Total (s) | Speedup S3 / Total | CG it. (B / H) | Field CRPS | WCT CRPS | ORAT CRPS | BHP CRPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17×17×4 | 1.34 / 1.38 | 0.081 / 0.11 | 16.6× / 12.5× | 11.4 / 12.7 | 0.3881 / 0.3883 | 0.0103 / 0.0122 | 6.82 / 5.71 | 1.27 / 0.80 |
| 25×25×8 | 12.8 / 13.0 | 0.28 / 0.43 | 45.4× / 30.4× | 14.0 / 14.9 | 0.3764 / 0.3947 | 0.0103 / 0.0200 | 5.08 / 7.45 | 3.62 / 3.69 |
| 33×33×16 | 116.9 / 117.7 | 1.32 / 2.11 | 88.4× / 55.9× | 19.4 / 21.0 | 0.3745 / 0.3583 | 0.0131 / 0.0088 | 15.39 / 10.17 | 2.20 / 4.41 |
<!-- END GENERATED TABLE: tab_app_ablation_tier1 -->

*Notes:* Four MDA iterations with factorised prior-Cholesky Block-CG, comparing exact Rust boosted regression against coarse-to-fine Ridge-HOLP with local Ridge-OMP. Speedups compare HOLP-OMP against Rust boosting (Stage 3 and total). Posterior CRPS columns compare `boosting / HOLP-OMP` for log-permeability (Field) and withheld forecasts of water cut (WCT), oil rate (ORAT), and injector bottom-hole pressure (BHP).

---

## References

1. <a id="ref-chen2008ebic"></a>Jiahua Chen and Zehua Chen. Extended Bayesian Information Criteria for Model Selection with Large Model Spaces. *Biometrika*, 95(3):759–771, 2008. [doi:10.1093/biomet/asn034](https://doi.org/10.1093/biomet/asn034)

2. <a id="ref-dietrich1997circulant"></a>C. R. Dietrich and G. N. Newsam. Fast and Exact Simulation of Stationary Gaussian Processes through Circulant Embedding of the Covariance Matrix. *SIAM Journal on Scientific Computing*, 18(4):1088–1107, 1997. [doi:10.1137/S1064827592240555](https://doi.org/10.1137/S1064827592240555)

3. <a id="ref-emerick2013esmda"></a>Alexandre A. Emerick and Albert C. Reynolds. Ensemble smoother with multiple data assimilation. *Computers & Geosciences*, 55:3–15, 2013. [doi:10.1016/j.cageo.2012.03.011](https://doi.org/10.1016/j.cageo.2012.03.011)

4. <a id="ref-iesrepo"></a>Equinor and contributors. `iterative_ensemble_smoother`: Open-source Python library for iterative ensemble smoothers (`main`, revision `c02ddc2e19`), 2026. [github.com/equinor/iterative_ensemble_smoother](https://github.com/equinor/iterative_ensemble_smoother/tree/c02ddc2e19bc2d026d737202fc01a63f7ddfae90)

5. <a id="ref-fan2008sis"></a>Jianqing Fan and Jinchi Lv. Sure Independence Screening for Ultrahigh Dimensional Feature Space. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 70(5):849–911, 2008. [doi:10.1111/j.1467-9868.2008.00674.x](https://doi.org/10.1111/j.1467-9868.2008.00674.x)

6. <a id="ref-lunde2026enif"></a>Berent Ånund Strømnes Lunde. An Ensemble Information Filter: Learning and encoding sparse structures in ensemble Kalman methods. *arXiv preprint arXiv:2501.09016v2*, 2026. [doi:10.48550/arXiv.2501.09016](https://doi.org/10.48550/arXiv.2501.09016)

7. <a id="ref-mendoza2014stmp"></a>Mauricio Mendoza and Cristian Rusu. Fast Sublinear Sparse Representation using Shallow Tree Matching Pursuit. *arXiv preprint arXiv:1412.0680*, 2014. [doi:10.48550/arXiv.1412.0680](https://doi.org/10.48550/arXiv.1412.0680)

8. <a id="ref-moyner2025jutuldarcy"></a>Olav Møyner. `JutulDarcy.jl` – a fully differentiable high-performance reservoir simulator based on automatic differentiation. *Computational Geosciences*, 29:30, 2025. [doi:10.1007/s10596-025-10366-6](https://doi.org/10.1007/s10596-025-10366-6)

9. <a id="ref-pati1993omp"></a>Yagyensh C. Pati, Ramin Rezaiifar, and Perinkulam S. Krishnaprasad. Orthogonal Matching Pursuit: Recursive Function Approximation with Applications to Wavelet Decomposition. In *Proceedings of the 27th Asilomar Conference on Signals, Systems and Computers*, pages 40–44, 1993. [doi:10.1109/ACSSC.1993.342465](https://doi.org/10.1109/ACSSC.1993.342465)

10. <a id="ref-faercrate"></a>Sarah Quiñones and contributors. `faer`: Pure-Rust linear algebra library (v0.24.4), 2026. [codeberg.org/sarah-quinones/faer](https://codeberg.org/sarah-quinones/faer)

11. <a id="ref-rubinstein2008batchomp"></a>Ron Rubinstein, Michael Zibulevsky, and Michael Elad. Efficient Implementation of the K-SVD Algorithm using Batch Orthogonal Matching Pursuit. Technical Report CS-2008-08, Computer Science Department, Technion, 2008.

12. <a id="ref-schaefer2021kolesky"></a>Florian Schäfer, Matthias Katzfuss, and Houman Owhadi. Sparse Cholesky Factorization by Kullback–Leibler Minimization. *SIAM Journal on Scientific Computing*, 43(3):A2019–A2046, 2021. [doi:10.1137/20M1336254](https://doi.org/10.1137/20M1336254)

13. <a id="ref-wang2016holp"></a>Xiangyu Wang and Chenlei Leng. High Dimensional Ordinary Least Squares Projection for Screening Variables. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 78(3):589–611, 2016 (with online Supplementary Materials; preprint including Supplementary Materials at [arXiv:1506.01782](https://arxiv.org/abs/1506.01782)). [doi:10.1111/rssb.12127](https://doi.org/10.1111/rssb.12127)

14. <a id="ref-wang2021corrigendum"></a>Xiangyu Wang, Chenlei Leng, and Tom Boot. Corrigendum: Wang and Leng (2016), High-dimensional ordinary least-squares projection for screening variables, *Journal of the Royal Statistical Society Series B*, 78, 589–611. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 83(4):880–881, 2021. [doi:10.1111/rssb.12427](https://doi.org/10.1111/rssb.12427)
