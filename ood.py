#!/usr/bin/env python3
"""MangoSense OOD — hitung statistik fitur (Mahalanobis) dari data latih untuk deteksi "bukan mangga".
Menghasilkan outputs/ood_stats.npz: per-class mean, precision matrix (pooled), thresholds."""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BASE = Path(__file__).parent
OUT = BASE / "outputs"
CLASSES = ["1_SangatMentah", "2_Mentah", "3_Mengkal", "4_Matang", "5_SangatMatang"]

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class CustomCNN(nn.Module):
    def __init__(self, n_class=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(256 * 14 * 14, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_class),
        )
    def forward(self, x): return self.classifier(self.features(x))

def load_model(name):
    torch.set_num_threads(2)
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 5)
    else:
        m = CustomCNN()
    m.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu"))
    m.eval()
    return m

def extract_features(model, name, x):
    """Fitur sebelum classifier (penultimate)."""
    with torch.no_grad():
        if name == "resnet18":
            x = model.conv1(x); x = model.bn1(x); x = model.relu(x); x = model.maxpool(x)
            x = model.layer1(x); x = model.layer2(x); x = model.layer3(x); x = model.layer4(x)
            x = model.avgpool(x); return x.flatten(1)
        else:
            return model.features(x).flatten(1)

def main():
    split_dir = BASE / "dataset" / "test"
    if not split_dir.exists():
        print("test split tidak ada:", split_dir); sys.exit(1)
    name = "resnet18"
    model = load_model(name)

    feats, labels = [], []
    for ci, cname in enumerate(CLASSES):
        cdir = split_dir / cname
        if not cdir.exists():
            print("skip (kosong):", cname); continue
        for p in sorted(cdir.glob("*.jpg")) + sorted(cdir.glob("*.jpeg")) + sorted(cdir.glob("*.png")):
            img = Image.open(p).convert("RGB")
            x = eval_tf(img).unsqueeze(0)
            f = extract_features(model, name, x)[0].numpy()
            feats.append(f); labels.append(ci)
    F = np.stack(feats); y = np.array(labels)
    print(f"total fitur: {F.shape}, per kelas:", {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))})

    # mean per kelas + pooled covariance (regularized) + precision
    dim = F.shape[1]
    means = {}
    cov_all = np.zeros((dim, dim))
    n_all = 0
    for i in range(len(CLASSES)):
        fi = F[y == i]
        mu = fi.mean(axis=0)
        means[i] = mu
        cov_all += (fi - mu).T @ (fi - mu)
        n_all += len(fi)
    cov = cov_all / max(n_all - len(CLASSES), 1)
    reg = 1e-3 * np.trace(cov) / dim  # regularisasi shrinkage
    cov = cov + reg * np.eye(dim)
    prec = np.linalg.inv(cov)

    # jarak Mahalanobis ke mean kelas terdekat utk data in-distribution
    dists = []
    for i in range(len(CLASSES)):
        diff = F[y == i] - means[i]
        d = np.sqrt(np.einsum("ij,jk,ik->i", diff, prec, diff))
        dists.extend(d.tolist())
    dists = np.array(dists)

    # threshold: P95 & P97.5 jarak in-dist (threshold deteksi "bukan mangga")
    p95, p975, p99 = np.percentile(dists, [95, 97.5, 99])
    print(f"jarak in-dist: mean={dists.mean():.2f} p95={p95:.2f} p97.5={p975:.2f} p99={p99:.2f}")

    np.savez_compressed(
        OUT / "ood_stats.npz",
        means=np.array([means[i] for i in range(len(CLASSES))]),
        prec=prec,
        threshold=p975,
        threshold_strict=p99,
        in_dist_distances=dists,
    )
    print("saved:", OUT / "ood_stats.npz")

if __name__ == "__main__":
    main()