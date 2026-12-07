#!/usr/bin/env python3
"""Visualisasi: kurva training/validation + confusion matrix + contoh prediksi."""
import json, numpy as np, torch
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from train import CLASSES, eval_tf, ImgDS, get_model
from torch.utils.data import DataLoader

OUT = Path("outputs")
plt.rcParams.update({"font.size": 11, "figure.dpi": 110})

MODELS = ["cnn", "resnet18"]

# 1) Kurva loss & akurasi
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for name in MODELS:
    h = json.load(open(OUT / f"{name}_hist.json"))
    e = range(1, len(h["train_loss"]) + 1)
    axs[0].plot(e, h["train_loss"], "o-", ms=3, label=f"{name} train")
    axs[0].plot(e, h["val_loss"], "s--", ms=3, label=f"{name} valid")
    axs[1].plot(e, h["train_acc"], "o-", ms=3, label=f"{name} train")
    axs[1].plot(e, h["val_acc"], "s--", ms=3, label=f"{name} valid")
axs[0].set_title("Loss"); axs[0].set_xlabel("Epoch"); axs[0].legend(); axs[0].grid(alpha=.3)
axs[1].set_title("Accuracy"); axs[1].set_xlabel("Epoch"); axs[1].legend(); axs[1].grid(alpha=.3)
fig.suptitle("Kurva Training & Validation — Klasifikasi Kematangan Mangga", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "curves.png", bbox_inches="tight"); plt.close(fig)

# 2) Confusion matrix per model
for name in MODELS:
    cm = np.load(OUT / f"{name}_cm.npy")
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([c.split("_", 1)[1] for c in CLASSES], rotation=30, ha="right")
    ax.set_yticklabels([c.split("_", 1)[1] for c in CLASSES])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix — {name} (test)")
    fig.colorbar(im, shrink=.8); fig.tight_layout()
    fig.savefig(OUT / f"cm_{name}.png", bbox_inches="tight"); plt.close(fig)

# 3) Contoh prediksi (grid 4x4, resnet18)
model = get_model("resnet18"); model.load_state_dict(torch.load(OUT / "resnet18.pt")); model.eval()
te = ImgDS("test", eval_tf)
dl = DataLoader(te, batch_size=1, shuffle=False)
rows = [next(iter(dl)) for _ in range(16)]
fig, axs = plt.subplots(4, 4, figsize=(10, 10))
mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1), torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
for ax, (x, y) in zip(axs.flat, rows):
    with torch.no_grad():
        p = model(x).argmax(1).item()
    img = x[0] * std + mean
    ax.imshow(img.permute(1,2,0).clamp(0,1)); ax.axis("off")
    ok = "✓" if p == y.item() else "✗"
    ax.set_title(f"Aktual: {CLASSES[y.item()].split('_',1)[1]}\nPred: {CLASSES[p].split('_',1)[1]} {ok}", fontsize=9)
fig.suptitle("Contoh Prediksi — ResNet18 (data test)", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "prediksi.png", bbox_inches="tight"); plt.close(fig)

print("Grafik tersimpan:", sorted(p.name for p in OUT.glob("*.png")))