# omtlib

`omtlib` is the unified implementation of Optimal Mixture Transport (OMT) used by every experiment in this repository. It contains the solvers for exponential, Gaussian and mixed component families, on CPU and GPU.

```bash
pip install -e .            # from the repository root
pip install -e ".[gpu]"     # with PyTorch, for device="cuda"
```

## Layout

| Module | Content |
|---|---|
| `solver.py` | `omt` (general mixture OMT: `fitting_mode` `'exp'`, `'gauss'` or `'mix'`; `device`), `gmm_omt` (Gaussian-mixture OMT with the entropic Gaussian cost), the $\Omega$ step (`solve_coupling`, `mm_ot`), the GMM fitting and the sample-level baselines `ot_w2` and `ot_sinkh` |
| `functions.py` | All component functions, with CPU/GPU dispatch: `points_transport`, `exp_fitting`, `vectorized_W2_cost_matrix`, `vectorized_eogt_dist`, `compute_distance_diagonal`, ... |
| `gauss.py`, `exp_cpu.py`, `exp_gpu.py` | Backends: Gaussian components (NumPy), exponential components (NumPy) and exponential components (PyTorch) |
| `utils.py` | Device helpers: `resolve_device`, `gpu_available` (the synthetic data generators are in `experiments/Synthetic/synthetic_data.py`) |
| `vis_tools.py` | `plot_gmm_ellipses`, `plot_ot_map` |
| `presets.py` | Settings of each original experiment copy |
| `compat/` | Drop-in namespaces: `compat.merfish` (MERFISH and ImageNet), `compat.w2benchmark` (W2 Gaussian scripts), `compat.omt_src` (`omt/src`) |

## Usage

```python
import omtlib

# Exponential mixtures; the EM fit and the cost matrix run on the GPU
omt_w, sd = omtlib.omt(X, Y, n_components=(10, 50), eps_gmm=0.01, eps_w=0.01,
                       method="cvx", fitting_mode="exp", cov_type="diag",
                       device="cuda")            # None / "cpu" (default), "auto", "cuda:1"
Y_hat = omtlib.points_transport(X_test, omt_w, sd, device="cuda")

# Gaussian mixtures with the entropic Gaussian cost
omt_w, _, _, sd = omtlib.gmm_omt(X, Y, n_components=(10, 10), eps_gmm=0.1, eps_w=0.01,
                                  method="sinkhorn")
Y_hat = omtlib.points_transport(X_test, omt_w, sd, selection="posterior")
```

## Relation to the experiment copies

Each experiment folder still has its own copy of the OMT code, and those copies are kept unchanged for reproducibility. The copies differed in a few places. `omtlib` has one implementation, and each of those differences is a keyword argument:

| Difference | Keyword | `omt/src` | MERFISH / ImageNet | W2 benchmark |
|---|---|---|---|---|
| Gaussian map: choice of the component pair | `selection` | `'nearest'` | `'posterior'` | `'posterior'`, `normalize_posterior=True` |
| Sinkhorn $\varepsilon_2$ clip in the $\Omega$ step | `eps_w_max` | 0.1 | 0.1 (vectorised), 0.01 (loop) | 0.01 |
| GMM fit | `shallow_gmm(...)` | sklearn defaults | sklearn defaults | `n_init=5`, k-means++, `tol/d`, warm start |
| Real cast of $\mathrm{eig}(\Sigma_0\Sigma_1)$ | `cast_real` | yes | yes | no (real part of the cost taken afterwards) |
| `vectorized_eogt_dist` return value | `return_plan` | `dist` | `(dist, 1, 1)` | `(dist, 1, 1)` |
| `ot_w2` inputs and return value | `flatten`, `return_cost` | 1-D, with cost | 1-D, with cost | $d$-D, without cost |
| `omt` defaults | – | – | `vectorize=True`, `check_outlier=False` | `vectorize=False`, `check_outlier=True` |

The `compat` modules apply these settings, so `from omtlib.compat.merfish import omt` behaves like the original MERFISH `solver.omt`.

The following changes do not affect any valid run:

- A complex or non-finite cost matrix used to stop in `pdb`. It is now cast to its real part and clamped.
- For $\varepsilon = 0$, the entropic Gaussian cost now always reduces to the Bures–W2 cost; the `omt/src` copy returned NaN.
- `omt_gpu` is kept unchanged. Its Sinkhorn uses $\max(\varepsilon_2, 0.1)$, whereas `omt(..., device="cuda")` uses the same $\Omega$ step as the CPU solver.
