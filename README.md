# OMT: Optimal Mixture Transport


> **A Biconvex Formulation for Stable Transport of Mixture Models with a Unique Solution**
> Yeganeh Marghi, Kelly Jin, Uygar Sümbül — Allen Institute, Brain Science
> *40th Conference on Neural Information Processing Systems (NeurIPS 2026)*

**Optimal Mixture Transport (OMT)** is a scalable framework that shifts the transport paradigm from individual samples to mixtures of subpopulations, reformulating the transport problem as a strictly biconvex optimization with a unique global minimizer.

- **Strictly biconvex with a unique solution.** Entropic regularization at the component level ($\varepsilon_1$) and at the mixing-weight level ($\varepsilon_2$) turns the non-convex mixture-transport objective into a strictly biconvex problem (Lemma 1). The GOP algorithm reaches its unique global minimizer in a single iteration (Theorem 1).
- **Stable.** Under weak regularity conditions, which hold for unbounded densities, the OMT map is Lipschitz and tilt-stable. Bounded perturbations of the marginals produce bounded changes in the map (Theorem 2).
- **Scalable.** Each subpopulation is an exponential-family component (Gaussian, $p = q = 2$, or asymmetric Laplace / double-exponential, $p = q = 1$). These have closed-form component-to-component maps, so the cost scales with the number of components, $O(K_0 K_1)$, rather than with the number of samples.

<p align="center">
  <img src="figures/OMT_diagram.png" alt="Overview of Optimal Mixture Transport" width="90%">
</p>

## Method at a glance

As the figure shows, OMT models the source and target as mixtures of subpopulations,

```math
\nu_0(x) = \sum_{i=1}^{K_0} \alpha_0^i \, \mu_0^i(x), \qquad \nu_1(y) = \sum_{j=1}^{K_1} \alpha_1^j \, \mu_1^j(y)
```

and solves the transport problem at two coupled levels:

1. **Discrete transport between subpopulations (grey arrows).** A component-coupling matrix $\Omega = [\omega_{ij}] \in \mathbb{R}^{K_0 \times K_1}$ decides how much mass each source component sends to each target component. Its marginals must match the mixing weights: $\Omega \mathbf{1} = \alpha_0$ and $\Omega^\top \mathbf{1} = \alpha_1$.
2. **Continuous transport within each matched pair (blue band).** For each pair $(i, j)$, a local plan $p_{ij}$ moves $\mu_0^i$ to $\mu_1^j$ at the entropic Wasserstein cost $D_{\varepsilon_1}(p_{ij}) = \int \lVert x - y \rVert^2 dp_{ij}(x, y) - \varepsilon_1 H(p_{ij})$.

Both levels are optimized jointly through the OMT objective (Eq. 7–8):

```math
\min_{\Omega, P} \; \sum_{i,j} \omega_{ij} \, D_{\varepsilon_1}(p_{ij}) - \varepsilon_2 H(\Omega)
\quad \text{s.t.} \quad \Omega \mathbf{1} = \alpha_0, \quad \Omega^\top \mathbf{1} = \alpha_1,
```

where the marginals of each $p_{ij}$ are consistent with $\mu_0^i$ and $\mu_1^j$.

The resulting OMT map is a barycentric combination of closed-form component maps (Eq. 9):

```math
T_{\mathrm{omt}}(x) = \sum_{i,j} \tilde{\omega}_{ij}(x) \, T_{ij}(x), \qquad \tilde{\omega}_{ij}(x) = \frac{\omega_{ij} \, \mu_0^i(x)}{\nu_0(x)}
```

**Component families (Eq. 11–13).** Each $\mu$ is a piecewise (possibly asymmetric) exponential density with tail exponents $p, q$:

- $p = q = 2$: Gaussian components. $T_{ij}$ and $p_{ij}$ are the closed-form Gaussian (Bures–Wasserstein) solutions, and the OMT coupling is itself a GMM with $K_0 K_1$ components (Corollary 1).
- $p = q = 1$: factorized asymmetric Laplace (double-exponential) components. $T_{ij}$ is computed per dimension as $F_{1j}^{-1}(F_{0i}(x_k))$ (CDF → quantile), in the same way as sliced OT.

---

## Repository structure

```
OMT/
├── README.md
├── pyproject.toml              # `pip install -e .` -> omtlib
├── src/omtlib/                 # Unified OMT package used by all experiments (CPU + GPU)
├── tests/                      # Short validation tests (pytest) and manuscript_checks.py
├── figures/                    # README figures (method diagram)
├── omt/                        # Original OMT library (reference copy)
│   ├── src/
│   │   ├── general_solver.py   # Main entry point: omt(), mm_ot(), mixture fitting, point transport
│   │   ├── exp_functions.py    # Asymmetric exponential (p,q ∈ {1,2}) components: EM fitting,
│   │   │                       #   closed-form W2 costs, CDF/quantile maps, points_transport()
│   │   ├── exp_functions_gpu.py# GPU (PyTorch) versions of the exponential-family routines
│   │   ├── omt_mix.py          # Mixture-model classes (DoubleExponential, ...)
│   │   ├── functions.py        # Gaussian/Bures-Wasserstein utilities, entropy, MMD, transport cost
│   │   ├── utils.py            # Synthetic data generators (GMMs, shapes, SPD matrices)
│   │   ├── fid.py              # FID evaluation for image experiments
│   │   └── omt_exp_w2.py       # Driver for the Wasserstein-2 benchmark
│   └── examples/
│       └── distributions.py    # Toy source/target distributions for quick demos
│
└── experiments/                # Scripts and notebooks that reproduce the paper
    ├── Synthetic/              # §5 "Impact of mixture parameterization" (Fig. 1, 6, 7)
    ├── W2benchmark/            # §5 "Stability under noise" on the W2 benchmark (App. D, Fig. 2, 8–12)
    ├── sci-Plex/               # §5 single-cell drug perturbation, human scRNA-seq (Table 1, Fig. 13)
    ├── MERFISH/                # §5 spatial alignment of mouse brain slices (Table 2, Fig. 4, 14, 15)
    ├── MNIST/                  # §5 / App. F.1 unpaired image-to-image translation, MNIST & CIFAR-10 (Fig. 5, 20, Table 7)
    └── ImageNet/               # §5 / App. F.2 high-dimensional alignment (Table 3)
```

### `omt/` — original library (reference copy; `omtlib` is the unified version)

| Module | Role |
|---|---|
| `general_solver.py` | `omt(data_source, data_target, ...)` fits source/target mixtures and solves the OMT problem. Also contains `mm_ot` (solver on pre-fitted mixtures), `gmm_fitting`, `sample_mm`, baseline `ot_w2` / `ot_sinkh`, and `points_transport_mm`. |
| `exp_functions.py` | Factorized asymmetric exponential components (Eq. 12): `em_mixture`, `exp_fitting`, `vectorized_W2_cost_matrix`, and `points_transport` (the barycentric map in Eq. 9 and Eq. 13). |
| `exp_functions_gpu.py` | Torch/CUDA counterparts for large datasets. |
| `functions.py`, `utils.py` | Shared math utilities and synthetic data generation. |
| `fid.py` | FID metric for image tasks. |

### `experiments/` — reproducing the paper

Each subfolder is self-contained. **Planned contents:** a short `README.md` (data source, preprocessing, and how to run), the scripts or notebooks, and a `configs/` or parameter block holding the settings used in the paper.

| Folder | Paper section | Data | Baselines | Main outputs | Paper settings | Status |
|---|---|---|---|---|---|---|
| `Synthetic/` | §5, App. C | 2D/3D shapes (circles, star, cube, cross, rings, half-moon, …) | — | Fig. 1, 6, 7 | Gaussian ($K_G$ up to 100) vs. Laplace ($K_{\mathrm{Exp}}$) components | `5_circles.ipynb`, `12_star.ipynb`, `8_cube.ipynb`, `simulations.ipynb` |
| [`W2benchmark/`](experiments/W2benchmark) | §5, App. D | Wasserstein-2 benchmark [Korotin et al.], $d \in \lbrace 2, 16, 64, 128, 256 \rbrace$, $n$ = 10k–50k, 10k test samples | W2-OT, ExNOT, ENOT, PROGOT, GMM-OT | Fig. 2, 8–12 (noise robustness, runtime, OMT vs. GMM-OT, component ablation) | $p = q = 2$: $(K_0, K_1) = (3, 15)$; $p = q = 1$: $(10, 30)$; 10 seeds | run scripts for OMT and all baselines (see folder README) |
| `sci-Plex/` | §5, App. E.4 | sci-Plex3: A549/K562/MCF7, 5 drugs, 24 h (77,920 cells, 34,636 genes) → PCA | EOT, HiRef, PROGOT, GMM-OT | Table 1, Fig. 13, Tables 4–5 | $(K_0, K_1) = (3, 5)$, $\varepsilon_1 = \varepsilon_2 = 0.01$, $d_{\mathrm{PCA}} = 16$, 5 seeds | *to be added* |
| `MERFISH/` | §5, App. E.3/E.5 | Vizgen MERFISH Mouse Brain Receptor Map, 2 slices (85,958 / 84,172 cells), spatial $(x, y)$ only | HiRef, GMM-OT | Table 2, Fig. 4, 14, 15, Table 6 | $(K_0, K_1) = (1000, 1000)$ Gaussian components | `fit_components.py`, `aligment_task.ipynb` |
| `MNIST/` | §5, App. F.1 | MNIST (conv. dual-decoder VAE, $d_z = 10$) and CIFAR-10 (DoubleResNet, $d_z = 32$) | WGAN, WGAN-GP (FID) | Fig. 5, 20, Table 7 | $K = 10$ per side, $\varepsilon = 0.01$, 10 seeds | *to be added* |
| `ImageNet/` | §5, App. F.2 | ImageNet ILSVRC, 2048-d ResNet-50 embeddings, $2 \times 640{,}500$ images | Mini-batch OT, FRLC, HiRef | Table 3 | 1000 components per side, diagonal covariance | *to be added* |

> The mouse brain development (visual cortex, E11.5–P28, 32,998 cells) and ageing (adult vs. aged oligodendrocyte lineage, 253,468 cells) analyses in Fig. 3, 16–19 and App. E.6 will go in a separate folder, e.g. `experiments/MouseBrain/`. OMT is trained on 10-d VAE embeddings with 5–25 components, roughly twice the number of known cell types at each timepoint.

### Data sources (App. E.1)

- **sci-Plex3:** NCBI GEO [GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944)
- **MERFISH Mouse Brain Receptor Map:** [Vizgen](https://info.vizgen.com/mouse-brain-map)
- **Mouse visual cortex development (10x scRNA-seq):** NeMO, [dat-0oyried](https://assets.nemoarchive.org/dat-0oyried)
- **Mouse ageing (10x scRNA-seq):** NeMO, [dat-61kfys3](https://assets.nemoarchive.org/dat-61kfys3)
- **W2 benchmark, MNIST, CIFAR-10, ImageNet:** public benchmarks; see the respective experiment folders.

Large data files (`*.h5ad`, `*.pkl`) are git-ignored. Each experiment README should explain how to download or regenerate its data.

---

## Environment setup

All experiments use the same installed package, **`omtlib`** (`src/omtlib`). The per-experiment OMT copies (`omt/src`, `experiments/*/omt*`) are kept unchanged for reference only and are not needed to run anything.

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/AllenInstitute/OMT.git
cd OMT
# if you already cloned without submodules (needed only for the W2 benchmark):
git submodule update --init experiments/W2benchmark/Wasserstein2Benchmark
```

### 2. Create an environment

Python ≥ 3.11 is recommended (the experiment configs use `tomllib`; on 3.9/3.10 also `pip install tomli`).

```bash
conda create -n omt python=3.11 -y
conda activate omt
```

### 3. Install `omtlib`

```bash
pip install -e .              # core: numpy, scipy, scikit-learn, matplotlib, POT, cvxpy, tqdm
pip install -e ".[gpu]"       # + PyTorch, for device="cuda" (install the CUDA build of torch that matches your driver)
pip install -e ".[test]"      # + pytest, for the validation tests
```

Check the install:

```bash
python -c "import omtlib; print(omtlib.__file__, omtlib.gpu_available())"
```

### 4. Extra dependencies per experiment

`omtlib` covers the OMT solver. Each experiment needs a few more packages for data loading, baselines, and plotting:

| Experiment | Extra packages | Hardware |
|---|---|---|
| `Synthetic/` | `jupyter pandas seaborn` | CPU |
| `W2benchmark/` | `torch pandas jax ott-jax optax flax wandb "scipy<1.16"` (the benchmark code calls `sqrtm(..., disp=False)`, removed in SciPy 1.16) | CUDA GPU |
| `MERFISH/` | `torch pandas boto3 jupyter` (`boto3` only if the CSVs are read from S3) | GPU recommended |
| `ImageNet/` | `torch torchvision pillow anndata h5py fsspec faiss-cpu` (or `faiss-gpu`; `s3fs` for `s3://` image paths) | GPU recommended |

For example, everything at once:

```bash
pip install jupyter pandas seaborn torch torchvision pillow anndata h5py fsspec faiss-cpu boto3 \
            jax ott-jax optax flax wandb "scipy<1.16"
```

### 5. Configure paths (`config.toml` / `config.local.toml`)

Every experiment folder has a `config.toml` (committed, with portable defaults) and a `config.py` that loads it. Put **machine-specific paths** (data, model weights, output folders, S3 profiles) in a `config.local.toml` next to it. That file is gitignored and overrides `config.toml` key by key. Relative paths resolve against the experiment folder, not the current directory.

```toml
# experiments/<Experiment>/config.local.toml
[paths]
data_dir    = "/path/to/data"
results_dir = "/path/to/results"
```

See each folder's `config.toml` for the full list of keys.

---

## Quick start

```python
import numpy as np
import omtlib

X_src = np.random.randn(5000, 2)              # source samples
X_tgt = np.random.randn(5000, 2) * 0.5 + 3.0  # target samples

# fitting_mode: 'gauss' (p=q=2, GMM), 'exp' (asymmetric exponential), or 'mix'
omt_w, solver = omtlib.omt(
    X_src, X_tgt,
    n_components=(3, 15),   # (K0, K1)
    eps_gmm=0.1,            # component-level entropic regularization (ε1)
    eps_w=0.0,              # mixing-matrix entropic regularization (ε2)
    method='cvx',           # 'cvx' | 'sinkhorn' | 'w2'
    fitting_mode='gauss',
    random_seed=0,
    device=None,            # None/'cpu', or 'cuda' (exp EM fit and cost matrix on the GPU)
)

X_mapped = omtlib.points_transport(X_src, omt_w, solver)   # T_omt(x)
```

`omt_w` is the $K_0 \times K_1$ component-coupling matrix $\Omega$. `solver` holds the fitted mixtures (`mm_s`, `mm_t`), timings, and iteration counts. See [`src/omtlib/README.md`](src/omtlib/README.md) for the full API (`gmm_omt`, `points_transport` options, the `compat` namespaces that reproduce each original experiment copy).

---

## Running the experiments

Run each experiment **from its own folder**. Full-scale runs take hours and need the real datasets. Every command below has a smaller variant for a quick check.

### Synthetic (§5, App. C; Fig. 1, 6, 7)

No external data: the shapes are generated by `synthetic_data.py`.

```bash
cd experiments/Synthetic
jupyter lab    # open 5_circles.ipynb, 12_star.ipynb, 8_cube.ipynb, or simulations.ipynb
```

Figures are written to the folders set in `config.toml` (`figures/`, ...).

### W2 benchmark (§5, App. D; Fig. 2, 8–12)

Needs the `Wasserstein2Benchmark` submodule (step 1) and a CUDA GPU. Details: [`experiments/W2benchmark/README.md`](experiments/W2benchmark/README.md).

```bash
cd experiments/W2benchmark
PYTHONPATH=. python scripts/omt_exp.py --device cuda                 # OMT, full grid (d = 2…256, 10 reps)
PYTHONPATH=. python scripts/omt_exp.py --dims 2 --n-samples 2000 --reps 1   # quick check
PYTHONPATH=. python scripts/gmmot.py                                 # baselines: same pattern for scripts/*.py
```

Metrics go to `<results_dir>/<method>/<experiment-name>/metrics.npy`.

### MERFISH (§5, App. E.3/E.5; Table 2, Fig. 4, 14, 15)

1. Download the Vizgen MERFISH Mouse Brain Receptor Map, Slice 2 Replicates 2 and 3 (`cell_metadata` and `cell_by_gene` CSVs, file names in `config.toml` `[data]`), from [Vizgen](https://info.vizgen.com/mouse-brain-map). Put them in `data_dir`, or set `[s3]` to read them from a bucket.
2. The HiRef baseline code (`FRLC.py`, `HR_OT.py`, `rank_annealing.py`, `util_merfish.py`) is in `experiments/ImageNet/src`. Point `code_dirs` at it in `config.local.toml`:

   ```toml
   [paths]
   code_dirs = [".", "../ImageNet/src"]
   data_dir  = "/path/to/MERFISH/vizgen"
   ```
3. Run:

   ```bash
   cd experiments/MERFISH
   python fit_components.py        # fits the (1000, 1000) source/target Gaussian mixtures
   jupyter lab aligment_task.ipynb # OMT, GMM-OT and HiRef alignment, gene-imputation metrics
   ```

### ImageNet (§5, App. F.2; Table 3)

Needs the ImageNet ILSVRC train images and the torchvision ResNet-50 weights; set their paths in `config.local.toml`. Details: [`experiments/ImageNet/README.md`](experiments/ImageNet/README.md).

```bash
cd experiments/ImageNet
python embedding.py --split train                     # 2048-d ResNet-50 embeddings (or: sbatch imagent.sh)
python fit_gmm.py --split random --n-pairs 640500 --n-components 1000
python omt.py     --split random --n-pairs 640500 --n-components 1000 \
                  --method omt --omt-solver sinkhorn --eps-gmm 0.01 --eps-w 0.01
python minibatch.py --split random --n-pairs 640500 --batch-size 1024 --method sinkhorn   # baselines
python frlc.py      --split random --n-pairs 640500 --rank 1000
python hiref.py     --split random --n-pairs 640500
```

Quick check: `python embedding.py --split train --max-images 1000`, then use `--n-classes 100 --per-class 50` instead of `--split random --n-pairs 640500` (pass the same split arguments to `fit_gmm.py` and `omt.py`).

### sci-Plex, MNIST / CIFAR-10, mouse brain

Code for these experiments will be added.

---

## Validation tests

Short tests check that `omtlib` installs, runs every experiment's entry point on small synthetic stand-ins (no real datasets needed), and matches the original experiment copies and the closed-form results in the paper:

```bash
pip install -e ".[test]"
pytest tests/                          # GPU tests are skipped if CUDA is not available
python tests/manuscript_checks.py      # numerical checks vs. the manuscript (~2 min with a GPU; --skip-w2 to skip the W2 proxy)
```

---

## Highlights from the paper

**sci-Plex (Table 1).** Sinkhorn divergence $D_\varepsilon$ ↓, $d_{\mathrm{PCA}} = 16$, mean over 5 seeds.

| Method | Belinostat | Dacinostat | Givinostat | Quisinostat | Hesperadin |
|---|---|---|---|---|---|
| EOT | 17.4 | 18.4 | 17.5 | 17.6 | 17.5 |
| HiRef | 19.9 | 24.0 | 19.2 | 22.8 | 17.3 |
| PROGOT | 8.4 | 8.8 | 8.8 | 9.5 | 8.1 |
| GMM-OT (3, 5) | 8.0 | 8.9 | 8.9 | 8.8 | 8.1 |
| **OMT (3, 5)** | **7.9** | **8.1** | **8.7** | **8.7** | **8.0** |

**MERFISH (Table 2).** Cosine similarity ↑ of imputed marker-gene expression, and spatial Euclidean cost ↓. The map is fit on cell spatial coordinates only.

| Method | Slc17a7 | Grm4 | Olig1 | Gad1 | Peg10 | Cost |
|---|---|---|---|---|---|---|
| HiRef | 0.81 | 0.80 | 0.75 | 0.49 | 0.60 | 330.33 |
| GMM-OT (1000, 1000) | 0.89 | 0.90 | 0.90 | 0.73 | 0.73 | 107.20 |
| **OMT (1000, 1000)** | **0.90** | **0.93** | **0.90** | **0.78** | **0.75** | **101.69** |

**ImageNet alignment (Table 3).** Alignment cost ↓ and class-preserving kNN accuracy ↑.

| Method | Cost | top-1 / top-5 (%) |
|---|---|---|
| Mini-batch OT ($B = 1024$) | 19.58 | 39.63 / 77.38 |
| FRLC ($r = 1000$) | 24.12 | 8.45 / 31.50 |
| HiRef | 18.97 | 40.09 / 61.39 |
| **OMT (1000)** | **14.30** | **84.45 / 98.59** |

On the W2 benchmark (Fig. 2, 9), OMT degrades least under both Gaussian and dropout noise in the source data. Its advantage is largest under non-Gaussian (dropout) perturbations.

---

## Citation

```bibtex
@inproceedings{marghi2026omt,
  title     = {A Biconvex Formulation for Stable Transport of Mixture Models with a Unique Solution},
  author    = {Marghi, Yeganeh and Jin, Kelly and S{\"u}mb{\"u}l, Uygar},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
