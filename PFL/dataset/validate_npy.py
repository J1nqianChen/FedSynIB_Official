#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import os
import sys
from collections import Counter
import numpy as np


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser(
        description="Verify whether two machines have the same split by hashing raw image bytes."
    )
    ap.add_argument("--npy_path", required=True, help="Path to .npy dict file (contains paths/y)")
    ap.add_argument("--save_manifest", type=str, default="",
                    help="Optional: save per-sample lines 'sha256,label' to this txt")
    ap.add_argument("--max_missing", type=int, default=0,
                    help="Allow up to K missing files before failing (default 0)")
    args = ap.parse_args()

    obj = np.load(args.npy_path, allow_pickle=True).item()
    paths = list(obj["paths"])
    y = np.asarray(obj["y"], dtype=np.int64)
    domain = obj.get("domain", "unknown")
    split = obj.get("split", "unknown")

    if len(paths) != len(y):
        raise RuntimeError(f"len(paths)={len(paths)} != len(y)={len(y)}")

    per_class = Counter(y.tolist())

    missing = []
    pairs = []  # list of "sha256,label" strings
    for p, label in zip(paths, y.tolist()):
        if not os.path.isfile(p):
            missing.append(p)
            continue
        fh = sha256_file(p)
        pairs.append(f"{fh},{label}")

    if missing:
        print(f"[WARN] Missing files: {len(missing)}")
        if len(missing) > args.max_missing:
            print("[ERR] Too many missing files. First 10 missing:")
            for m in missing[:10]:
                print("  ", m)
            sys.exit(2)

    # Make split fingerprint independent of ordering:
    # sort all per-sample IDs then hash the concatenation
    pairs.sort()
    joined = "\n".join(pairs)
    split_digest = sha256_text(joined)

    print(f"domain={domain} split={split} n_total={len(paths)} n_hashed={len(pairs)} n_missing={len(missing)}")
    print("split_digest:", split_digest)

    # Quick sanity check: per-class counts
    # (hashing doesn't verify counts by itself if missing exists)
    print("per_class_count:", dict(sorted(per_class.items())))

    if args.save_manifest:
        with open(args.save_manifest, "w", encoding="utf-8") as f:
            f.write(joined + ("\n" if joined else ""))
        print(f"[OK] manifest saved to: {args.save_manifest}")


if __name__ == "__main__":
    main()
