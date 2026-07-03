#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
officecaltech10_to_npy_split.py

Load Office-Caltech-10 images, preprocess to ResNet18-ready tensors (3x224x224, ImageNet normalized),
and for each domain split (STRATIFIED) into train/val/test with ratio 8:1:1, then save 3 npy files per domain.

Each .npy stores a Python dict (requires allow_pickle=True to load):
{
  "domain": str,
  "split": str,  # "train" | "val" | "test"
  "x": float32 ndarray, shape [N, 3, 224, 224], ImageNet normalized
  "y": int64 ndarray, shape [N]
  "paths": list[str],
  "class_names": list[str], index -> name
}

Example:
  python officecaltech10_to_npy_split.py \
    --root /data/OfficeCaltech10 \
    --out_dir /data/OfficeCaltech10_npy \
    --batch_size 128 \
    --num_workers 8 \
    --seed 42
"""

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
from PIL import Image, UnidentifiedImageError

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms


# -----------------------------
# Office-Caltech-10 helpers
# -----------------------------
# Common domain folder names vary across different releases.
# You can override by passing --domains.
DEFAULT_DOMAINS = ["amazon", "caltech10", "dslr", "webcam"]
CALTECH_ALIASES = ["caltech10", "caltech", "Caltech10", "Caltech", "caltech_10"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def is_image_file(fn: str) -> bool:
    fn_l = fn.lower()
    return fn_l.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))


def resolve_domain_dir(root: str, domain: str) -> str:
    """
    Resolve domain directory path with a bit of robustness for caltech naming.
    """
    cand = os.path.join(root, domain)
    if os.path.isdir(cand):
        return cand

    # caltech name compatibility
    if domain.lower() in ["caltech", "caltech10", "caltech_10"]:
        for a in CALTECH_ALIASES:
            cand2 = os.path.join(root, a)
            if os.path.isdir(cand2):
                return cand2

    # also try case-insensitive match
    if os.path.isdir(root):
        for name in os.listdir(root):
            if name.lower() == domain.lower() and os.path.isdir(os.path.join(root, name)):
                return os.path.join(root, name)

    raise FileNotFoundError(f"Domain dir not found under root={root}: domain={domain}")


def list_class_names_across_domains(root: str, domains: List[str]) -> List[str]:
    """
    Collect union of class folder names across all domains (sorted).
    (Kept consistent with your PACS script.)
    """
    classes = set()
    for d in domains:
        dom_dir = resolve_domain_dir(root, d)
        for name in os.listdir(dom_dir):
            p = os.path.join(dom_dir, name)
            if os.path.isdir(p) and not name.startswith("."):
                classes.add(name)
    class_names = sorted(classes)
    if not class_names:
        raise RuntimeError("No class folders found. Check your Office-Caltech-10 directory structure.")
    return class_names


@dataclass
class Sample:
    path: str
    label: int


class OfficeCaltechDomainDataset(Dataset):
    def __init__(
        self,
        root: str,
        domain: str,
        class_to_idx: Dict[str, int],
        transform=None,
        strict: bool = False,
    ):
        self.root = root
        self.domain = domain
        self.domain_dir = resolve_domain_dir(root, domain)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.strict = strict

        self.samples: List[Sample] = self._scan()
        if len(self.samples) == 0:
            raise RuntimeError(f"No images found for domain={domain} under {self.domain_dir}")

    def _scan(self) -> List[Sample]:
        samples: List[Sample] = []
        for cls_name in os.listdir(self.domain_dir):
            cls_dir = os.path.join(self.domain_dir, cls_name)
            if not os.path.isdir(cls_dir) or cls_name.startswith("."):
                continue
            if cls_name not in self.class_to_idx:
                continue
            y = self.class_to_idx[cls_name]
            for fn in os.listdir(cls_dir):
                if fn.startswith("."):
                    continue
                if not is_image_file(fn):
                    continue
                samples.append(Sample(path=os.path.join(cls_dir, fn), label=y))
        # stable order before shuffling indices (reproducibility)
        samples.sort(key=lambda s: s.path)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        try:
            img = Image.open(s.path).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            if self.strict:
                raise
            raise RuntimeError(f"Failed to read image: {s.path} ({e})")

        if self.transform is not None:
            img = self.transform(img)
        return img, s.label, s.path


def build_transform_resnet18(size: int = 224) -> transforms.Compose:
    """
    Standard ImageNet-style preprocessing to feed ResNet18:
    Resize(256) -> CenterCrop(size) -> ToTensor -> Normalize
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def stratified_split_indices_8_1_1(
    labels: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified split by class labels into train/val/test ~ 8:1:1.

    Small-class handling (best-effort, avoids empty val/test when possible):
      - m >= 10: n_train=floor(0.8m), n_val=floor(0.1m), n_test=rest
      - 3 <= m <= 9: n_train=m-2, n_val=1, n_test=1
      - m == 2: n_train=1, n_val=1, n_test=0
      - m == 1: n_train=1, n_val=0, n_test=0
    """
    labels = np.asarray(labels)
    n = labels.shape[0]
    if n <= 0:
        z = np.array([], dtype=np.int64)
        return z, z, z

    buckets = defaultdict(list)
    for i, y in enumerate(labels.tolist()):
        buckets[int(y)].append(i)

    train_all, val_all, test_all = [], [], []

    for y, idxs in buckets.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        rng.shuffle(idxs)
        m = idxs.size

        if m >= 10:
            n_train = int(m * 0.8)
            n_val = int(m * 0.1)
            n_test = m - n_train - n_val
        elif m >= 3:
            n_val = 1
            n_test = 1
            n_train = m - 2
        elif m == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:  # m == 1
            n_train, n_val, n_test = 1, 0, 0

        train_all.append(idxs[:n_train])
        val_all.append(idxs[n_train:n_train + n_val])
        test_all.append(idxs[n_train + n_val:n_train + n_val + n_test])

    train_idx = np.concatenate(train_all) if train_all else np.array([], dtype=np.int64)
    val_idx   = np.concatenate(val_all)   if val_all   else np.array([], dtype=np.int64)
    test_idx  = np.concatenate(test_all)  if test_all  else np.array([], dtype=np.int64)

    # shuffle within each split to avoid class-block ordering
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx.astype(np.int64), val_idx.astype(np.int64), test_idx.astype(np.int64)


def export_subset_to_npy(
    *,
    dataset: Dataset,
    indices: np.ndarray,
    out_path: str,
    domain: str,
    split: str,
    class_names: List[str],
    batch_size: int,
    num_workers: int,
    img_size: int,
) -> None:
    subset = Subset(dataset, indices.tolist())

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    paths: List[str] = []

    for batch in loader:
        x, y, p = batch  # x: [B,3,H,W], y: [B], p: list[str]
        x_np = x.detach().cpu().numpy().astype(np.float32, copy=False)
        y_np = y.detach().cpu().numpy().astype(np.int64, copy=False)

        xs.append(x_np)
        ys.append(y_np)
        paths.extend(list(p))

    if len(xs) == 0:
        # empty split
        X = np.zeros((0, 3, img_size, img_size), dtype=np.float32)
        Y = np.zeros((0,), dtype=np.int64)
    else:
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)

    obj = {
        "domain": domain,
        "split": split,
        "x": X,
        "y": Y,
        "paths": paths,
        "class_names": class_names,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, obj, allow_pickle=True)
    print(f"[OK] Saved {domain}/{split}: X={X.shape} Y={Y.shape} -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="Office-Caltech-10 root directory")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for npy files")
    ap.add_argument("--domains", type=str, default=",".join(DEFAULT_DOMAINS),
                    help=f"Comma-separated domains (default: {','.join(DEFAULT_DOMAINS)})")
    ap.add_argument("--img_size", type=int, default=224, help="CenterCrop size (default 224)")
    ap.add_argument("--batch_size", type=int, default=128, help="Batch size for export")
    ap.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    ap.add_argument("--strict", action="store_true", help="Fail on bad images instead of skipping")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for per-domain splitting")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    # validate domains
    for d in domains:
        try:
            dom_dir = resolve_domain_dir(args.root, d)
        except FileNotFoundError as e:
            print(f"[ERR] {e}", file=sys.stderr)
            print(f"[HINT] Your root should contain one folder per domain, e.g.: amazon, dslr, webcam, caltech10.", file=sys.stderr)
            print(f"[HINT] Or pass correct names via --domains.", file=sys.stderr)
            sys.exit(1)
        if not os.path.isdir(dom_dir):
            print(f"[ERR] Missing domain folder: {dom_dir}", file=sys.stderr)
            sys.exit(1)

    class_names = list_class_names_across_domains(args.root, domains)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    print(f"[INFO] Found {len(class_names)} classes: {class_names}")

    tfm = build_transform_resnet18(size=args.img_size)

    for domain in domains:
        ds = OfficeCaltechDomainDataset(
            root=args.root,
            domain=domain,
            class_to_idx=class_to_idx,
            transform=tfm,
            strict=args.strict,
        )

        # Per-domain reproducible RNG (seed + stable domain hash)
        dom_hash = sum(str(domain).encode("utf-8")) % (10**9 + 7)
        rng = np.random.default_rng(args.seed + dom_hash)

        # ---- STRATIFIED split ----
        labels = np.array([s.label for s in ds.samples], dtype=np.int64)
        train_idx, val_idx, test_idx = stratified_split_indices_8_1_1(labels, rng)

        for split, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            out_path = os.path.join(args.out_dir, f"officecaltech_{domain}_{split}_{args.img_size}.npy")
            export_subset_to_npy(
                dataset=ds,
                indices=idxs,
                out_path=out_path,
                domain=domain,
                split=split,
                class_names=class_names,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                img_size=args.img_size,
            )


if __name__ == "__main__":
    main()
