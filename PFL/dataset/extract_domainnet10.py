#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_domainnet_topk.py

Given DomainNet folder with 6 domains:
  root/{clipart,infograph,painting,quickdraw,real,sketch}/{class_name}/*.jpg

Compute top-K classes by total image count across ALL domains,
then extract those classes into out_dir, preserving structure:
  out_dir/{domain}/{class_name}/*

Default extraction mode: symlink (fast, no extra disk usage).
"""

import argparse
import os
import shutil
from collections import defaultdict
from typing import Dict, List, Tuple

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def is_image(fn: str) -> bool:
    return fn.lower().endswith(IMG_EXTS)


def list_domains(root: str, domains_arg: str) -> List[str]:
    if domains_arg.strip():
        domains = [d.strip() for d in domains_arg.split(",") if d.strip()]
    else:
        domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

    # validate
    for d in domains:
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Domain folder not found: {p}")
    return domains


def scan_counts(root: str, domains: List[str]) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
    """
    Returns:
      total_count[class] = sum over domains of image count
      per_domain_count[domain][class] = image count in that domain
    """
    total_count = defaultdict(int)
    per_domain_count: Dict[str, Dict[str, int]] = {d: defaultdict(int) for d in domains}

    for d in domains:
        dom_dir = os.path.join(root, d)
        # each subfolder is a class
        for cls in os.listdir(dom_dir):
            cls_dir = os.path.join(dom_dir, cls)
            if not os.path.isdir(cls_dir) or cls.startswith("."):
                continue
            cnt = 0
            # count image files in this class folder (non-recursive)
            for fn in os.listdir(cls_dir):
                if fn.startswith("."):
                    continue
                if is_image(fn):
                    cnt += 1
            if cnt > 0:
                per_domain_count[d][cls] += cnt
                total_count[cls] += cnt

    return dict(total_count), {d: dict(per_domain_count[d]) for d in domains}


def pick_topk(total_count: Dict[str, int], k: int) -> List[Tuple[str, int]]:
    items = sorted(total_count.items(), key=lambda x: (-x[1], x[0]))
    return items[:k]


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def link_or_copy(src: str, dst: str, mode: str) -> None:
    """
    mode: symlink | hardlink | copy
    """
    ensure_dir(os.path.dirname(dst))
    if os.path.exists(dst):
        return

    if mode == "symlink":
        # use relative symlink when possible (more portable if moving out_dir together with root)
        try:
            rel = os.path.relpath(src, start=os.path.dirname(dst))
            os.symlink(rel, dst)
        except Exception:
            os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def extract_classes(
    root: str,
    out_dir: str,
    domains: List[str],
    top_classes: List[str],
    mode: str,
    overwrite: bool,
) -> None:
    if overwrite and os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)

    for d in domains:
        dom_in = os.path.join(root, d)
        dom_out = os.path.join(out_dir, d)
        ensure_dir(dom_out)

        for cls in top_classes:
            cls_in = os.path.join(dom_in, cls)
            if not os.path.isdir(cls_in):
                # some domains might miss a class folder; just skip
                continue
            cls_out = os.path.join(dom_out, cls)
            ensure_dir(cls_out)

            for fn in os.listdir(cls_in):
                if fn.startswith("."):
                    continue
                if not is_image(fn):
                    continue
                src = os.path.join(cls_in, fn)
                dst = os.path.join(cls_out, fn)
                link_or_copy(src, dst, mode=mode)


def write_report(
    out_dir: str,
    domains: List[str],
    topk_items: List[Tuple[str, int]],
    per_domain_count: Dict[str, Dict[str, int]],
) -> None:
    ensure_dir(out_dir)
    top_classes = [c for c, _ in topk_items]

    # top classes list
    txt_path = os.path.join(out_dir, "topk_classes.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for c, n in topk_items:
            f.write(f"{c}\t{n}\n")

    # per-domain breakdown
    csv_path = os.path.join(out_dir, "topk_breakdown.tsv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("class\ttotal\t" + "\t".join(domains) + "\n")
        for c, total in topk_items:
            row = [c, str(total)]
            for d in domains:
                row.append(str(per_domain_count.get(d, {}).get(c, 0)))
            f.write("\t".join(row) + "\n")

    # also print to console
    print("\n[Top-K Classes]")
    for c, n in topk_items:
        parts = [f"{d}:{per_domain_count.get(d, {}).get(c, 0)}" for d in domains]
        print(f"  {c:25s} total={n:6d} | " + " ".join(parts))
    print(f"\n[OK] Wrote: {txt_path}")
    print(f"[OK] Wrote: {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="DomainNet root folder (contains 6 domain dirs)")
    ap.add_argument("--out_dir", type=str, required=True, help="Output folder for extracted subset")
    ap.add_argument("--domains", type=str, default="clipart,infograph,painting,quickdraw,real,sketch",
                    help="Comma-separated domain folder names")
    ap.add_argument("--topk", type=int, default=10, help="Number of classes to keep (default 10)")
    ap.add_argument("--mode", type=str, default="symlink", choices=["symlink", "hardlink", "copy"],
                    help="How to materialize files in out_dir (default symlink)")
    ap.add_argument("--overwrite", action="store_true", help="Delete out_dir first if exists")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_dir = os.path.abspath(args.out_dir)
    domains = list_domains(root, args.domains)

    total_count, per_domain_count = scan_counts(root, domains)
    if not total_count:
        raise RuntimeError(f"No images found under root={root}. Check folder structure.")

    topk_items = pick_topk(total_count, args.topk)
    top_classes = [c for c, _ in topk_items]

    print(f"[INFO] root={root}")
    print(f"[INFO] out_dir={out_dir}")
    print(f"[INFO] domains={domains}")
    print(f"[INFO] found_classes={len(total_count)}")
    print(f"[INFO] extracting top-{args.topk} classes with mode={args.mode}")

    # write reports first
    write_report(out_dir, domains, topk_items, per_domain_count)

    # extract
    extract_classes(root, out_dir, domains, top_classes, mode=args.mode, overwrite=args.overwrite)
    print(f"\n[OK] Extraction done -> {out_dir}")



if __name__ == "__main__":
    main()
