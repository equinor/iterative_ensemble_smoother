# `enif_rs`: Pure-Rust Ensemble Information Filter and Benchmarks

Self-contained Rust implementation of the Ensemble Information Filter with
Multiple Data Assimilation (EnIF-MDA), Python bindings, cross-language parity
tests against `iterative_ensemble_smoother`, scaling and closed-loop 3D
`JutulDarcy.jl` benchmarks, and the accompanying benchmark report
([`docs/README.md`](docs/README.md)).

## Directory layout

- `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `src/`, `examples/`: Pure-Rust
  (`#![forbid(unsafe_code)]`) `enif_rs` crate with optional PyO3/NumPy bindings.
- `tests/`: Rust `proptest` mathematical property suites (`properties_*.rs`) and
  Python cross-language parity and FFI boundary tests (`test_enif_rust.py`).
- `python/`: High-level Python wrappers (`enif_rust.py`) plus the 2D/3D
  five-spot waterflood and FFT circulant-embedding benchmark harness
  (`five_spot.py`, `five_spot_backend.jl`, `scoring.py`).
- `benchmarks/`: Isolated runtime/memory scaling runner
  (`run_memory_scaling.py`), closed-loop 3D `JutulDarcy.jl` validation runner
  (`run_five_spot_benchmark.py`), figure/table generator
  (`generate_figures.py`), saved raw results (`data/*.json`), and pinned Julia
  environment (`julia_env/`).
- `docs/`: GitHub-rendered Markdown benchmark report ([`README.md`](docs/README.md))
  and generated PNG figures (`figures/`).
- `EnIFCGBug.md`: Companion issue draft documenting the two `SPDSolver._solve_cg`
  fixes applied to the Python baseline for conservative benchmark comparisons.

## Quick start

Run commands from the repository root (`iterative_ensemble_smoother/`) after
`uv sync --extra dev` (or use `make -C enif_rs <target>`).

### 1. Rust tests and standalone example (no Python required)

```console
cargo test --manifest-path enif_rs/Cargo.toml
cargo run --release --manifest-path enif_rs/Cargo.toml --example linear_gaussian_enif_mda
```

### 2. Build the Python extension and run parity tests

```console
VIRTUAL_ENV="$PWD/.venv" uvx maturin develop --release -m enif_rs/Cargo.toml
uv run --no-sync pytest enif_rs/tests -v
```

### 3. Regenerate report figures and Markdown tables from saved benchmark data

```console
uv run --no-sync python enif_rs/benchmarks/generate_figures.py
```

(Or `make -C enif_rs docs`.)

### 4. Re-run benchmarks (optional)

Isolated 4-step runtime and peak-memory scaling sweeps (`benchmarks/data/isolated_scaling.json`):

```console
uv run --no-sync python -u enif_rs/benchmarks/run_memory_scaling.py --fresh
```

Closed-loop 3D `JutulDarcy.jl` five-spot validation (`benchmarks/data/enif_rust_benchmark.json`; first run downloads the pinned Julia runtime into `enif_rs/benchmarks/julia_env/pyjuliapkg/`):

```console
uv run --no-sync --with jutuldarcy==1.3.0 --with filelock \
  python -u enif_rs/benchmarks/run_five_spot_benchmark.py --fresh
```
