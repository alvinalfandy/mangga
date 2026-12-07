#!/usr/bin/env python3
"""Prep: dedup dataset Roboflow (buang kembaran augmented), split 70/15/15 stratified, seed tetap."""
import os, re, shutil, random
from collections import Counter
from pathlib import Path

random.seed(42)
SRC = Path("data/train")
OUT = Path("dataset")
TRAIN_R, VAL_R, TEST_R = 0.70, 0.15, 0.15
CLASSES = ["1_SangatMentah", "2_Mentah", "3_Mengkal", "4_Matang", "5_SangatMatang"]

def dedup_one(base_counts):
    """Satu base name (mis. Sangat_Mentah-1-) = 1 gambar asli, ambil 1 hash aja."""
    files = sorted(SRC.glob(f"{cls}/*"))
    seen = {}
    for f in files:
        b = re.sub(r"\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", "", f.name)
        if b not in seen:
            seen[b] = f
    return list(seen.values())

if OUT.exists():
    shutil.rmtree(OUT)

orig_counts, splits = {}, {}
for cls in CLASSES:
    originals = [f for f in sorted(SRC.glob(f"{cls}/*")) if re.search(r"\.rf\.", f.name)]
    unique = dedup_one(originals) if False else []
    # dedup by base name
    bybase = {}
    for f in originals:
        b = re.sub(r"\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", "", f.name)
        bybase.setdefault(b, f)
    uniq = list(bybase.values())
    uniq.sort(key=lambda p: p.name)
    random.shuffle(uniq)
    n = len(uniq)
    n_tr = round(n * TRAIN_R)
    n_va = round(n * VAL_R)
    parts = {"train": uniq[:n_tr], "valid": uniq[n_tr:n_tr+n_va], "test": uniq[n_tr+n_va:]}
    orig_counts[cls] = n
    splits[cls] = {k: len(v) for k, v in parts.items()}
    for part, files in parts.items():
        for f in files:
            dst = OUT / part / cls / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

print("Asli per kelas (setelah dedup):", orig_counts)
print("Total asli:", sum(orig_counts.values()))
print("Split per kelas:", splits)
for part in ("train", "valid", "test"):
    n = sum(len(list((OUT/part/cls).glob("*"))) for cls in CLASSES)
    print(f"{part}: {n} gambar")