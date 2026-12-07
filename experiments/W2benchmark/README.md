# W2 benchmark: stability of OT solvers under noise

This folder contains the code for the Wasserstein-2 benchmark experiments in the paper: §5 *"Stability under noise"*, App. D, Fig. 2 and Fig. 8–12.

<p align="center">
  <img src="../../figures/w2_benchmark.png" alt="W2 benchmark stability setup" width="65%">
</p>

## The stability study (briefly)

We use the continuous **Mix3toMix10** task from the Wasserstein-2 benchmark of Korotin et al. [1, 2]. The source $\mathbb{P}$ is a 3-component Gaussian mixture. The target is the push-forward $\nabla\psi^{\ast} \sharp \mathbb{P}$ through a known, pretrained convex potential $\psi^{\ast}$, so the ground-truth OT map $\nabla\psi^{\ast}$ is available for every sample.

To test robustness (Theorem 2), each solver is fit on **perturbed source samples**: the blue points in the figure are clean samples (grey) shifted by noise (red). Each solver is then evaluated on a **clean** test set of 10,000 samples against the ground-truth map. Two perturbation types are used:

- **Additive Gaussian noise** $\mathcal{N}(0, \sigma^2 I)$, $\sigma \in \lbrace 0.1, 0.25, 0.5, 1.0 \rbrace$
- **Dropout noise**: each feature is zeroed with probability $p \in \lbrace 0.05, 0.1, 0.25, 0.5 \rbrace$. This mimics gene dropout in single-cell data.

The reported quantity is the relative increase in MSE ($\Delta\mathrm{MSE}$, %) over the noise-free fit, averaged over 10 random initializations, for $d \in \lbrace 2, 16, 64, 128, 256 \rbrace$ with $n$ = 10k / 20k / 30k / 50k / 50k training samples. OMT degrades least under both noise types, and its margin is largest under the non-Gaussian dropout noise (Fig. 2, 9).

## Contents

```
W2benchmark/
├── src/        # Benchmark code from Korotin et al. [1]: map_benchmark (Mix3ToMix10Benchmark), ICNNs,
│               #   samplers, L2-UVP / cosine metrics, plotting
├── omt/        # Original OMT copy (reference); OMT scripts now use omtlib.compat.w2benchmark,
│               #   enot*/ernot/w2ot still use omt.functions_ (data sampling / MMD only)
├── omtnew/     # Snapshot of the OMT library (general_solver, exp_functions, ...) used for the W2 runs
├── Wasserstein2Benchmark/  # git submodule: Korotin et al. benchmark repo with the pretrained potentials
└── scripts/    # Run scripts, one per method
```

| Script | Method | Paper setting |
|---|---|---|
| `scripts/omt_exp.py` (uses `omtlib`; original: [`omt/src/omt_exp_w2.py`](../../omt/src/omt_exp_w2.py)) | **OMT** | $\varepsilon_1 = \varepsilon_2 = 0.01$, CVX solver, exponential components, diagonal scales |
| `scripts/gmm-omt.py` | OMT vs. GMM-OT under input perturbation | App. D.4, Fig. 11 |
| `scripts/gmmot.py` | GMM-OT | $(K_0, K_1) = (3, 15)$, unregularized $W_2$ coupling |
| `scripts/progot.py` | PROGOT (OTT-JAX) | exponential $\alpha$-schedule, tuned $\varepsilon$-schedule |
| `scripts/eot.py` | EOT / Sinkhorn (OTT-JAX) | $\varepsilon = 0.1$ |
| `scripts/w2ot.py` | W2-OT (amortized ICNN neural dual, OTT-JAX) | |
| `scripts/ernot.py` | ExNOT (expectile-regularized neural OT, OTT-JAX) | |
| `scripts/enot.py`, `scripts/enot_inv.py` | ENOT (SDE-based entropic neural OT), forward / inverse training | |
| `scripts/enot_post.py` | ENOT evaluation of saved forward/inverse models over the noise grid | |

Each run writes `metrics.npy` (MMD, L2, L2-UVP, cosine similarity, Sinkhorn divergence, runtime, CPU/GPU memory) to `<results_dir>/<method>/<experiment-name>/` (`results_dir` is set in `config.toml`; default `results/` in this folder).

## Running

1. **Get the benchmark potentials.** They come with the [Wasserstein2Benchmark](https://github.com/iamalexkorotin/Wasserstein2Benchmark) repository, included here as a git submodule (`Wasserstein2Benchmark/`, pretrained `benchmarks/Mix3toMix10/{dim}_v1.pt`, `{dim}_v2.pt` and `CelebA64/`):

   ```bash
   git clone --recurse-submodules https://github.com/AllenInstitute/OMT.git
   # or, in an existing clone:
   git submodule update --init experiments/W2benchmark/Wasserstein2Benchmark
   ```

   `benchmarks_dir` in [`config.toml`](config.toml) points to `Wasserstein2Benchmark/benchmarks`. To use another copy, set `benchmarks_dir` in a `config.local.toml` next to it (gitignored).
2. **Install dependencies:** `pip install -e ../..` (omtlib) and `"scipy<1.16" pandas torch jax ott-jax optax flax wandb`. A CUDA GPU is required (`GPU_DEVICE = 0`).
3. **Run from this folder**, with it on the path:

```bash
cd experiments/W2benchmark
PYTHONPATH=. python scripts/gmmot.py          # baselines: same pattern for the other scripts/*.py
PYTHONPATH=. python scripts/omt_exp.py         # OMT (add --device cuda for the GPU path)
```

Dimensions, sample sizes, number of components, regularization, and repetitions are set as constants at the top of each script.

## References

If you use this benchmark, please also cite:

[1] A. Korotin, L. Li, A. Genevay, J. Solomon, A. Filippov, E. Burnaev. *Do Neural Optimal Transport Solvers Work? A Continuous Wasserstein-2 Benchmark.* NeurIPS 2021. Code: <https://github.com/iamalexkorotin/Wasserstein2Benchmark>

[2] M. Cuturi et al. *Optimal Transport Tools (OTT): A JAX Toolbox for all things Wasserstein.* Implementations of the PROGOT, EOT, W2-OT and ExNOT baselines. <https://github.com/ott-jax/ott>

```bibtex
@inproceedings{korotin2021neural,
  title     = {Do Neural Optimal Transport Solvers Work? A Continuous Wasserstein-2 Benchmark},
  author    = {Korotin, Alexander and Li, Lingxiao and Genevay, Aude and Solomon, Justin M and Filippov, Alexander and Burnaev, Evgeny},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {14593--14605},
  year      = {2021}
}
```
