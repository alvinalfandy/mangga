#!/usr/bin/env python3
"""Tes OOD: hitung jarak Mahalanobis utk gambar tertentu vs threshold."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BASE = Path(__file__).parent
OUT = BASE / "outputs"

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_model():
    torch.set_num_threads(2)
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 5)
    m.load_state_dict(torch.load(OUT / "resnet18.pt", map_location="cpu"))
    m.eval()
    return m

def features(model, x):
    with torch.no_grad():
        x = model.conv1(x); x = model.bn1(x); x = model.relu(x); x = model.maxpool(x)
        x = model.layer1(x); x = model.layer2(x); x = model.layer3(x); x = model.layer4(x)
        x = model.avgpool(x); return x.flatten(1)

def main():
    st = np.load(OUT / "ood_stats.npz")
    means, prec, thr = st["means"], st["prec"], float(st["threshold"])
    model = load_model()
    for path in sys.argv[1:]:
        try:
            img = Image.open(path).convert("RGB")
            x = eval_tf(img).unsqueeze(0)
            f = features(model, x)[0].numpy()
            dists = [np.sqrt((f - mu) @ prec @ (f - mu)) for mu in means]
            dmin = min(dists)
            verdict = "BUKAN MANGGAA" if dmin > thr else "MANGGA (in-dist)"
            print(f"{Path(path).name}: d_min={dmin:.2f} (thr={thr:.2f}) -> {verdict}")
        except Exception as e:
            print(f"{path}: ERROR {e}")

if __name__ == "__main__":
    main()