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
4. **Evaluation.** For each transported source embedding $T(x)$, we look up its nearest target embeddings and check whether they have the same class label as $x$.

---

### Metrics

| Metric | Definition |
|---|---|
| **Cost** ↓ | Euclidean cost of the alignment, i.e. the mean displacement $\lVert x - T(x) \rVert$ |
| **kNN Acc top-1 / top-5** ↑ | Fraction of transported images for which at least one of the $k$ nearest target images has the same label, for $k = 1$ and $k = 5$. Chance is $k / 1000$. |

Every method computes both metrics with the same function, `evaluate_alignment()` in `omt.py`, applied to its transported points $T(x)$. The JSON reports store them as `cost`, `knn_acc_top1` and `knn_acc_top5`.

---

## Folder contents

| File | Role |
|---|---|
| `embedding.py` | Reads the raw ImageNet images, encodes them with ResNet-50 and writes `imagenet_embeddings_<split>.h5ad` (2048-d `X`; `obs` holds `synset_id`, `class_idx`, `image_path`) |
| `imagent.sh` | SLURM job (1×A100, 64 GB) that runs `embedding.py` on the train split |
| `fit_gmm.py` | Fits the diagonal source and target mixtures (faiss k-means) and saves `gmm_{s,t}_[random_]n<n>_c<classes>_K<K>.pkl` |
| `omt.py` | Main driver. `--method omt` runs OMT on the saved mixtures. It also provides the sample-level baselines (`sinkhorn`, `emd`, `cvx`), the shared data split (`load_source_target`) and the shared evaluation (`evaluate_alignment`) |
| `gmmot.py` | GMM-OT baseline: k-means + EM mixtures with a Bures-$W_2$ (non-entropic) component cost |
| `minibatch.py` | Mini-batch OT baseline (Sinkhorn or EMD per batch, barycentric map within each batch) |
| `frlc.py` | FRLC low-rank OT baseline (rank $r$, barycentric map) |
| `hiref.py` | HiRef baseline (hierarchical refinement; returns one-to-one Monge pairs) |
| `ImageNet.ipynb` | Step-by-step walkthrough of OMT on the paper's split; it uses the same functions as `fit_gmm.py` and `omt.py` |
| `omt_src/` | The OMT helpers used by these scripts (`functions.py`, `solver.py`, `utils.py`, `vis_tools.py`) |
| `HiRef/src/` | Source code of [HiRef](https://github.com/raphael-group/HiRef), used by `frlc.py` and `hiref.py` |
| `config.py`, `config.toml` | Data, model and code paths (see below) |

All scripts share `load_source_target` from `omt.py`, which builds one of two splits:

- `--split random --n-pairs 640500`: **the paper's split** (Table 3). The images are shuffled and 640,500 go to each side, regardless of class.
- `--split stratified --per-class <m>` (default): every class contributes $m$ distinct images to the source and $m$ different images to the target, so both sides have identical class histograms. The smallest ImageNet class has 732 images, so $m \le 366$ (366,000 images per side).

Both splits use `--seed` (default 0), so every script draws the same source and target sets for the same arguments.

---

## Setup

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
#    python embedding.py --split train --max-images 1000

# 2. OMT on the paper's split (Table 3): fit the mixtures, then run OMT
python fit_gmm.py --split random --n-pairs 640500 --n-components 1000
python omt.py     --split random --n-pairs 640500 --n-components 1000 \
                  --method omt --omt-solver sinkhorn --eps-gmm 0.01 --eps-w 0.01

# 3. Baselines on the same split
python minibatch.py --split random --n-pairs 640500 --batch-size 1024 --method sinkhorn
python frlc.py      --split random --n-pairs 640500 --rank 1000
python hiref.py     --split random --n-pairs 640500
python gmmot.py     --split random --n-pairs 640500 --n-components 1000
```

For the class-stratified split, replace `--split random --n-pairs 640500` with `--per-class 366`. To test on a smaller problem, pass a smaller `--n-pairs` / `--per-class` or `--n-classes` (for example `--n-classes 100 --per-class 50`). Always run `fit_gmm.py` with the same split arguments as `omt.py --method omt`, so that it finds the matching mixture files.

Every script prints a summary and writes a JSON report to `results_dir` (files from the random split end in `_random.json`). The Table 3 metrics are `cost`, `knn_acc_top1` and `knn_acc_top5`, with chance levels `knn_chance_top1` and `knn_chance_top5`. The report also has method-specific diagnostics, such as the plan cost $\langle P, C \rangle$ (`transport_cost_plan`) and the ResNet-50 classifier accuracy on $T(x)$ (`clf_top1_transported`).
