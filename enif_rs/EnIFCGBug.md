# Issue Draft: `EnIF(solver="cg")` allocates a scaled sparse matrix in `matvec_A` every iteration and silently returns unconverged updates

Target repository: `equinor/iterative_ensemble_smoother` (`main` at `c7eac5e`, assuming `matvec_M` Jacobi diagonal hoisting PR is merged)

---

### Summary

`SPDSolver._solve_cg` (`src/iterative_ensemble_smoother/enif_utils.py`) and `EnIF.__init__` (`src/iterative_ensemble_smoother/enif.py`) have two remaining issues when using `solver="cg"`:

1. **`matvec_A` allocates a new scaled sparse matrix on every CG iteration (`enif_utils.py`, lines 201–202).**
   Despite the comment about applying the product right-to-left, the parentheses scale the sparse matrix `H.T` first instead of scaling the 1D vector `H @ v`:

   ```python
   # Its important to apply product right-to-left
   result += (H.T * Prec_eps_r) @ (H @ v)
   ```

   Writing `H.T @ (Prec_eps_r * (H @ v))` scales a length-`m` vector instead of constructing a new sparse matrix on every iteration. On the docstring problem size (`p = 5000`, `m = 2500`, `N = 250`, 1% sparse `H`, 15 iterations), this alone makes `_solve_cg` roughly 4× faster (after hoisting `diag` in `matvec_M`).

2. **Unconverged CG updates are returned silently, and the default cap `maxiter=15` is too low for 2D/3D spatial priors (`enif.py`, lines 192–193; `enif_utils.py`, lines 242–245).**
   When `solver_options is None`, `EnIF(..., solver="cg")` sets `solver_options = {"maxiter": 15}`. In `_solve_cg`, the return code `info` from `scipy.sparse.linalg.cg` is discarded (`# TODO: log CG errors?`). On a 2D spatial precision matrix, Jacobi CG typically needs tens to hundreds of iterations, so default runs stop after 15 iterations and silently return large posterior errors with no warning.

### Minimal reproducers

#### 1. Repeated sparse matrix allocation in `matvec_A`

```python
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

rng = np.random.default_rng(0)
p, m, n_ens = 5000, 2500, 250
Prec_x = (
    sp.diags_array([2.0] * p, format="csc")
    + sp.diags_array([-0.5] * (p - 1), offsets=1, format="csc")
    + sp.diags_array([-0.5] * (p - 1), offsets=-1, format="csc")
)
H = sp.random_array((m, p), density=0.01, rng=rng, format="csc")
Prec_eps_r = np.ones(m)
B = rng.standard_normal((p, n_ens))

diag = Prec_x.diagonal().copy() + (Prec_eps_r[:, None] * H**2).sum(axis=0)
M = spla.LinearOperator((p, p), matvec=lambda v: v / diag)

# Current matvec_A: allocates a new sparse matrix (H.T * Prec_eps_r) every iteration
A_old = spla.LinearOperator(
    (p, p), matvec=lambda v: Prec_x @ v + (H.T * Prec_eps_r) @ (H @ v)
)
t0 = time.perf_counter()
for i in range(n_ens):
    spla.cg(A_old, B[:, i], M=M, x0=np.zeros(p), maxiter=15)
t_old = time.perf_counter() - t0

# Right-to-left matvec_A: scales the 1D vector (H @ v)
HT = H.T.tocsc()
A_new = spla.LinearOperator(
    (p, p), matvec=lambda v: Prec_x @ v + HT @ (Prec_eps_r * (H @ v))
)
t0 = time.perf_counter()
for i in range(n_ens):
    spla.cg(A_new, B[:, i], M=M, x0=np.zeros(p), maxiter=15)
t_new = time.perf_counter() - t0

print(
    f"Current matvec_A: {t_old:.2f}s | Right-to-left: {t_new:.2f}s | Speedup: {t_old / t_new:.1f}x"
)
```

#### 2. Silent non-convergence with default `solver="cg"`

```python
import numpy as np
import scipy.sparse as sp
from iterative_ensemble_smoother.enif import EnIF

rng = np.random.default_rng(0)
side = 32
p, m, n_ens = side * side, 400, 100

# 2D Matérn SPDE-like prior precision: (kappa^2 I - Delta)^2 on a 32x32 grid
d1 = sp.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(side, side))
L2 = sp.kron(sp.eye_array(side), d1) + sp.kron(d1, sp.eye_array(side))
A1 = L2 + 0.1 * sp.eye_array(p)
Prec_x = (A1 @ A1).tocsc()

H = sp.random_array((m, p), density=0.01, rng=rng, format="csc")
X = rng.standard_normal((p, n_ens))
Y = H @ X
obs = rng.standard_normal(m)
cov = np.ones(m)
res_var = np.full(m, 0.01)

enif_dense = EnIF(
    covariance=cov,
    observations=obs,
    parameter_precision=Prec_x,
    alpha=4,
    seed=42,
    solver="dense",
)
enif_dense.prepare_assimilation(Y=Y)
X_dense = enif_dense.assimilate(X=X, linearized_model=H, residual_covariance=res_var)

enif_cg = EnIF(
    covariance=cov,
    observations=obs,
    parameter_precision=Prec_x,
    alpha=4,
    seed=42,
    solver="cg",
)
enif_cg.prepare_assimilation(Y=Y)
X_cg = enif_cg.assimilate(X=X, linearized_model=H, residual_covariance=res_var)

update_rel_err = np.linalg.norm((X_cg - X) - (X_dense - X)) / np.linalg.norm(
    X_dense - X
)
print(f"Relative error in delta_X: {update_rel_err:.2%}")
```

All 100 right-hand sides fail to converge within `maxiter=15` and the script prints:

```text
Relative error in delta_X: 24.06%
```

with no warning logged or raised. Increasing `maxiter` to 500 converges in ~96 iterations with 0.0017% relative error.

### Suggested fix

1. In `matvec_A`, change `(H.T * Prec_eps_r) @ (H @ v)` to `H.T @ (Prec_eps_r * (H @ v))` (optionally caching `H.T` once before the CG loop).
2. Check `info != 0` returned by `scipy.sparse.linalg.cg` and log a warning when any right-hand side fails to converge.
3. Raise the default `maxiter` for `solver="cg"` in `EnIF.__init__` (for example, `{"maxiter": 200, "rtol": 1e-5}`, or leaving `maxiter=None` to use SciPy's default) and add a unit test for `EnIF(..., solver="cg")` in `tests/test_enif.py`.
