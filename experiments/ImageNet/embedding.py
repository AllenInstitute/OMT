#!/usr/bin/env python3
"""
Extract ResNet50 embeddings from ImageNet images and save them as h5ad.

The images are read from `imagenet_dir` in config.toml: a local directory or any
remote location fsspec can list (s3://, gs://, az://, ...). Under
`imagenet_dir/<split>/` the images must sit in one sub-folder per class
(`<synset>/<image>.JPEG`), as in the ILSVRC CLS-LOC train split.

Usage:
    python embedding.py [--split train|val] [--max-images N]
    python embedding.py --image-dir s3://my-bucket/ImageNet/ILSVRC/Data/CLS-LOC

Output:
    <model_dir>/imagenet_embeddings_{split}.h5ad   (model_dir set in config.toml)
        adata.X            : (n_images, 2048) float32 ResNet50 embeddings
        adata.obs columns  : synset_id, class_idx, image_path, split
                             (image_path is relative to imagenet_dir)
        adata.uns          : model / image_dir / class_to_idx metadata
"""

import argparse
import io
import os

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import anndata as ad
import fsspec

# ── Config ──────────────────────────────────────────────────────────────────
# Image location, storage options and local paths come from config.toml
# (+ config.local.toml).
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG, PATHS

IMAGE_DIR       = PATHS["imagenet_dir"]
STORAGE_OPTIONS = CONFIG.get("storage", {})
IMAGE_EXTS      = (".jpeg", ".jpg", ".png")

MODEL_PATH = PATHS["resnet_weights"]
SAVE_DIR   = PATHS["model_dir"]

BATCH_SIZE  = 256
NUM_WORKERS = 8

# Standard ImageNet normalisation for pretrained ResNet
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ── Dataset ──────────────────────────────────────────────────────────────────
class ImageFolderDataset(Dataset):
    """Streams ImageNet images from a local folder or remote storage, no caching.

    `root` is a local path or an fsspec URL; the images are expected under
    `root/<synset>/<image>`. `storage_options` are passed to fsspec for remote
    URLs (e.g. {"profile": "my-aws-profile"} for S3).
    """

    def __init__(self, root: str, storage_options: dict | None = None,
                 transform=None, max_images: int | None = None):
        self.storage_options = dict(storage_options or {})
        self.transform = transform
        self._fs = None

        fs, self.root = fsspec.core.url_to_fs(root, **self.storage_options)
        self.root = self.root.rstrip("/")
        self.protocol = fs.protocol if isinstance(fs.protocol, str) else fs.protocol[0]
        print(f"Listing images under {root} …", flush=True)
        if not fs.isdir(self.root):
            raise FileNotFoundError(f"Image directory not found: {root}")

        files, synsets = [], []
        # Walk in sorted order so the image (row) order is reproducible.
        for dirpath, dirnames, filenames in fs.walk(self.root):
            dirnames.sort()
            for name in sorted(filenames):
                if name.lower().endswith(IMAGE_EXTS):
                    rel = f"{dirpath.rstrip('/')}/{name}"[len(self.root) + 1:]
                    if "/" not in rel:
                        raise ValueError(
                            f"{root} must hold one sub-folder per class "
                            f"(<synset>/<image>), found the image {rel} at the top level")
                    files.append(rel)                       # <synset>/.../<image>
                    synsets.append(rel.split("/")[0])
                    if max_images and len(files) >= max_images:
                        break
            if max_images and len(files) >= max_images:
                break

        self.files        = files
        self.synsets      = synsets
        classes           = sorted(set(synsets))
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        print(f"Found {len(files):,} images across {len(classes):,} classes.",
              flush=True)

    # The filesystem is opened lazily so each DataLoader worker gets its own handle.
    @property
    def fs(self):
        if self._fs is None:
            self._fs = fsspec.filesystem(self.protocol, **self.storage_options)
        return self._fs

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fs"] = None                                  # not shared across workers
        return state

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with self.fs.open(f"{self.root}/{self.files[idx]}", "rb") as fh:
            img = Image.open(io.BytesIO(fh.read())).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.synsets[idx], self.files[idx]


# ── Feature extraction ───────────────────────────────────────────────────────
def extract_features(loader: DataLoader, model: torch.nn.Module,
                     device: torch.device):
    embeddings, labels, paths = [], [], []
    total = len(loader)
    with torch.no_grad():
        for idx, (images, batch_labels, batch_paths) in enumerate(loader):
            if idx % 50 == 0:
                print(f"  batch {idx:5d}/{total} | images: "
                      f"{idx * loader.batch_size:,}", flush=True)
            feats = model(images.to(device))
            embeddings.append(feats.cpu().numpy())
            labels.extend(batch_labels)
            paths.extend(batch_paths)
    return np.vstack(embeddings), labels, paths


# ── Build & save AnnData ─────────────────────────────────────────────────────
def save_h5ad(embeddings: np.ndarray, labels: list, paths: list,
              dataset: ImageFolderDataset, image_dir: str, split: str,
              save_path: str):
    adata = ad.AnnData(X=embeddings.astype(np.float32))

    adata.obs["synset_id"]  = labels
    adata.obs["class_idx"]  = [dataset.class_to_idx[l] for l in labels]
    adata.obs["image_path"] = [f"{split}/{p}" for p in paths]  # relative to image_dir
    adata.obs["split"]      = split

    # Reset index to simple integers
    adata.obs.index = [str(i) for i in range(len(labels))]

    adata.uns["model"]        = "resnet50"
    adata.uns["model_path"]   = MODEL_PATH
    adata.uns["image_dir"]    = image_dir
    adata.uns["embedding_dim"] = int(embeddings.shape[1])
    adata.uns["n_classes"]    = len(dataset.class_to_idx)
    # Store class mapping as arrays (h5ad-compatible)
    adata.uns["class_synsets"] = list(dataset.class_to_idx.keys())
    adata.uns["class_indices"] = list(dataset.class_to_idx.values())

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    adata.write_h5ad(save_path)
    print(f"\nSaved → {save_path}", flush=True)
    print(adata)
    return adata


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val"],
                        help="ImageNet split to embed")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional cap on number of images (for testing)")
    parser.add_argument("--image-dir", default=IMAGE_DIR,
                        help="ImageNet CLS-LOC directory holding <split>/<synset>/*; "
                             "local path or URL (default: imagenet_dir in config.toml)")
    parser.add_argument("--device", default=None,
                        help="e.g. cuda:0 or cpu (default: cuda:0 if available)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    split     = args.split
    image_dir = args.image_dir.rstrip("/")
    save_path = os.path.join(SAVE_DIR, f"imagenet_embeddings_{split}.h5ad")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({name})", flush=True)

    # Model
    print("Loading ResNet50 …", flush=True)
    model = models.resnet50()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.fc = torch.nn.Identity()   # drop classification head → 2048-d output
    model.eval()
    model.to(device)

    # Dataset & loader
    dataset = ImageFolderDataset(f"{image_dir}/{split}", STORAGE_OPTIONS,
                                 transform=TRANSFORM,
                                 max_images=args.max_images)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    # Extract
    print("\nExtracting embeddings …", flush=True)
    embeddings, labels, paths = extract_features(loader, model, device)
    print(f"Embeddings shape: {embeddings.shape}", flush=True)

    # Save
    save_h5ad(embeddings, labels, paths, dataset, image_dir, split, save_path)


if __name__ == "__main__":
    main()
