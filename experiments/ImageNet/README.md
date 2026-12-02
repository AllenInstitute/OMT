# Alignment and class preservation on ImageNet

This experiment evaluates how well an OT solver scales to large, high-dimensional data. The task is to align two disjoint halves of ImageNet in the 2048-d ResNet-50 embedding space and to measure how well the alignment keeps each image with images of the same class.

<p align="center">
  <img src="../../figures/translation_imagenet.png" alt="OMT alignment of ImageNet images: source images mapped to target images of the same class" width="45%">
</p>

*OMT maps each source image $x \sim \mathbb{P}_0$ to the target domain $\mathbb{P}_1$. Arrows connect a source image to the target image closest to its transported embedding $T_{\mathrm{OMT}}(x)$. The mapping is learned without access to class labels, yet it aligns each image with an image from the same class.*

---

## Task

Following the setup of HiRef ([Halmos et al., 2025](https://github.com/raphael-group/HiRef)), we treat alignment as an unpaired transport problem.

1. **Data.** The ImageNet ILSVRC training set: 1,281,166 images, resized to 224 $\times$ 224.
2. **Embedding.** A pretrained torchvision ResNet-50 encodes each image into its 2048-d penultimate-layer feature. The transport runs directly in this space, with no dimensionality reduction.
3. **Source and target.** The embeddings are randomly split into a source set and a target set of 640,500 images each.
4. **Transport.** OMT fits a mixture of 1,000 components to each side and solves the mixture transport problem between them. Learning full covariances in 2048-d is impractical, so every component has a **diagonal covariance**.
5. **Evaluation.** For each transported source embedding $T_{\mathrm{OMT}}(x)$, we look up its nearest target embeddings and check whether they have the same class label as $x$.

Because the transport problem is solved between components rather than between samples, its cost scales with $K_0 K_1 = 10^6$ component pairs. A sample-level solver would need $640{,}500^2 \approx 4 \cdot 10^{11}$ pairs.

### Method details

- **Mixture fitting** (`fit_gmm.py`). GPU k-means (faiss) with $K = 1000$ clusters on each side. Each cluster gives one diagonal Gaussian component: its weight is the cluster's share of the points, its mean is the cluster mean, and its variance is the per-dimension cluster variance ($+10^{-6}$). There is no EM refinement.
- **Component cost.** The closed-form entropic Gaussian cost $D_{\varepsilon_1}$ between every source/target component pair, with $\varepsilon_1 = 0.01$. For diagonal covariances it reduces to the per-dimension form in `omt/functions.py: compute_distance_diagonal`.
- **Component coupling $\Omega$.** Entropic OT between the mixing weights (Sinkhorn, $\varepsilon_2 = 0.01$) on the max-normalized cost matrix.
- **Point map.** Each source point $x$ is assigned to its most likely source component $i$. The target component is $j = \arg\max_j \omega_{ij}$, and the point is moved by the diagonal Gaussian map between the two components:

  ```math
  T(x) = (x - \mu_i) \odot \sqrt{\sigma_j^2 / \sigma_i^2} + \mu_j
  ```

### Metrics

| Metric | Definition |
|---|---|
| **Cost** ↓ | Euclidean cost of the alignment, i.e. the mean displacement $\lVert x - T(x) \rVert$ |
| **kNN Acc top-1 / top-5** ↑ | Fraction of transported images for which at least one of the $k$ nearest target images has the same label, for $k = 1$ and $k = 5$ |

---

## Folder contents

| File | Role |
|---|---|
| `embedding.py` | Reads the raw ImageNet images, encodes them with ResNet-50 and writes `imagenet_embeddings_<split>.h5ad` (2048-d `X`; `obs` holds `synset_id`, `class_idx`, `image_path`) |
| `imagent.sh` | SLURM job (1×A100, 64 GB) that runs `embedding.py` on the train split |
| `fit_gmm.py` | Fits the diagonal source and target mixtures (faiss k-means) and saves `gmm_{s,t}_n<n>_c<classes>_K<K>.pkl` |
| `run_omt.py` | Main driver. `--method omt` runs OMT on the saved mixtures. It also provides the sample-level baselines (`sinkhorn`, `emd`, `cvx`), GMM-OT (`gmmot`), the shared data split and the evaluation code |
| `gmm.py` | GMM-OT baseline: k-means + EM mixtures with a Bures-$W_2$ (non-entropic) component cost |
| `minibatch.py` | Mini-batch OT baseline (Sinkhorn or EMD per batch, barycentric map within each batch) |
| `frlc.py` | FRLC low-rank OT baseline (rank $r$, barycentric map) |
| `hiref.py` | HiRef baseline (hierarchical refinement; returns one-to-one Monge pairs) |
| `ImageNet.ipynb` | OMT on the paper's random 640,500-per-side split: fits the mixtures, solves OMT and reports the cost and kNN top-1/top-5 accuracy |
| `omt/` | The OMT helpers used by these scripts (`functions.py`, `solver.py`, `utils.py`, `vis_tools.py`) |
| `HiRef/src/` | Source code of [HiRef](https://github.com/raphael-group/HiRef), used by `frlc.py` and `hiref.py` |
| `config.py`, `config.toml` | Data, model and code paths (see below) |

All scripts share `load_source_target` from `run_omt.py`. It builds a **class-stratified** split: every class contributes `--per-class` distinct images to the source and as many different images to the target, so both sides have identical class histograms. The smallest ImageNet class has 732 images, so `--per-class` can be at most 366 (366,000 images per side). For the 640,500-per-side random split used in the paper, use `ImageNet.ipynb`.

---

## Setup

### Dependencies

```bash
pip install numpy scipy scikit-learn torch torchvision pot cvxpy h5py anndata fsspec pillow matplotlib tqdm jupyter
pip install faiss-gpu-cu12      # GPU k-means for fit_gmm.py (or faiss-cpu, which is slower)
```

Install a PyTorch build that matches your CUDA driver (see [pytorch.org](https://pytorch.org/get-started/locally/)).

### Paths

Every location is read from `config.toml`. Relative paths resolve against this folder. Machine-specific values belong in `config.local.toml` (gitignored), which overrides `config.toml` key by key:

```toml
# config.local.toml
[paths]
imagenet_dir   = "/path/to/ILSVRC/Data/CLS-LOC"     # raw images: train/<synset>/*.JPEG
resnet_weights = "/path/to/resnet50-0676ba61.pth"   # torchvision ResNet-50 weights
model_dir      = "/path/to/model"                   # embeddings + fitted mixtures
embeddings     = "/path/to/model/imagenet_embeddings_train.h5ad"
gmm            = "/path/to/model/gmm_1000.pkl"
results_dir    = "results"
```

ImageNet ILSVRC is available from [image-net.org](https://www.image-net.org/) and the Kaggle ILSVRC challenge. The raw images are needed only by `embedding.py`; every later step reads the `.h5ad` file that it writes. The ResNet-50 weights are the torchvision `IMAGENET1K_V1` checkpoint, [`resnet50-0676ba61.pth`](https://download.pytorch.org/models/resnet50-0676ba61.pth).

---

## Running the experiment

```bash
# 1. ResNet-50 embeddings of the train split (~1.28M images; GPU recommended)
python embedding.py --split train              # or: sbatch imagent.sh
#    quick test: python embedding.py --split train --max-images 1000

# 2. OMT on the paper's split (Table 3): run ImageNet.ipynb
jupyter notebook ImageNet.ipynb

# 3. Or, on the class-stratified split: fit the mixtures, then run OMT
python fit_gmm.py --per-class 366 --n-components 1000
python run_omt.py --method omt --per-class 366 --n-components 1000 \
                  --omt-solver sinkhorn --eps-gmm 0.01 --eps-w 0.01

# 4. Baselines on the same split
python minibatch.py --per-class 366 --batch-size 1024 --method sinkhorn
python frlc.py      --per-class 366 --rank 1000
python hiref.py     --per-class 366
python gmm.py       --per-class 366 --n-components 1000
```

To test on a smaller problem, pass a smaller `--per-class` or `--n-classes` (for example `--n-classes 100 --per-class 50`). Run `fit_gmm.py` with the same values so that `run_omt.py --method omt` finds the matching mixture files.

Every script writes a JSON report to `results_dir` and prints a summary. The report includes the alignment cost (`mean_displacement_L2`), the 1-NN class accuracy (`nearest_neighbour_class_accuracy`) and a chance baseline (`random_matching_class_accuracy`).
