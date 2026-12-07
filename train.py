#!/usr/bin/env python3
"""Training kematangan mangga: CNN custom vs Transfer Learning ResNet18.
Eval: accuracy, precision, recall, F1 per class + macro/weighted, confusion matrix, curves."""
import json, os, random, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)

CLASSES = ["1_SangatMentah", "2_Mentah", "3_Mengkal", "4_Matang", "5_SangatMatang"]
DATA = Path("dataset")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
IMG_SIZE = 224
BATCH = 32

# ---------- augmentasi & normalisasi ----------
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class ImgDS(Dataset):
    def __init__(self, split, tf):
        self.paths, self.labels = [], []
        for i, c in enumerate(CLASSES):
            for p in sorted((DATA / split / c).glob("*")):
                self.paths.append(p); self.labels.append(i)
        self.tf = tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]

# ---------- CNN custom (arsitektur sederhana, dari nol) ----------
class CustomCNN(nn.Module):
    def __init__(self, n_class=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 112
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 56
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),# 28
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),# 14
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256 * 14 * 14, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_class),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

def get_model(name):
    if name == "cnn":
        return CustomCNN()
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, 5)
        return m
    raise ValueError(name)

# ---------- training loop ----------
def train(model, name, epochs):
    tr = ImgDS("train", train_tf); va = ImgDS("valid", eval_tf)
    dl_tr = DataLoader(tr, BATCH, shuffle=True, num_workers=0)
    dl_va = DataLoader(va, BATCH, shuffle=False, num_workers=0)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best = {"acc": 0, "state": None}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run_l, run_c, nb = 0.0, 0, 0
        for xb, yb in dl_tr:
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward(); opt.step()
            run_l += loss.item() * len(xb); run_c += (out.argmax(1) == yb).sum().item(); nb += len(xb)
        tr_l, tr_a = run_l / nb, run_c / nb
        model.eval()
        v_l, v_c, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in dl_va:
                out = model(xb); loss = crit(out, yb)
                v_l += loss.item() * len(xb); v_c += (out.argmax(1) == yb).sum().item(); vn += len(xb)
        va_l, va_a = v_l / vn, v_c / vn
        sched.step(va_a)
        hist["train_loss"].append(tr_l); hist["train_acc"].append(tr_a)
        hist["val_loss"].append(va_l); hist["val_acc"].append(va_a)
        if va_a > best["acc"]:
            best = {"acc": va_a, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        print(f"[{name}] ep {ep:02d}/{epochs} | loss {tr_l:.4f}/{va_l:.4f} | acc {tr_a:.4f}/{va_a:.4f} | best {best['acc']:.4f} | {time.time()-t0:.0f}s")
    model.load_state_dict(best["state"])
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    json.dump(hist, open(OUT / f"{name}_hist.json", "w"))
    return model, hist

# ---------- evaluasi ----------
def evaluate(model, name):
    te = ImgDS("test", eval_tf)
    dl_te = DataLoader(te, BATCH, shuffle=False, num_workers=0)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in dl_te:
            out = model(xb)
            ys.extend(yb.tolist()); ps.extend(out.argmax(1).tolist())
    acc = accuracy_score(ys, ps)
    rep = classification_report(ys, ps, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(ys, ps)
    np.save(OUT / f"{name}_cm.npy", cm)
    json.dump({"accuracy": acc, "report": rep}, open(OUT / f"{name}_report.json", "w"), indent=1)
    print(f"[{name}] TEST accuracy: {acc:.4f}")
    print(classification_report(ys, ps, target_names=CLASSES, zero_division=0))
    print("Confusion matrix:\n", cm)
    return {"y": ys, "p": ps}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="cnn,resnet18")
    ap.add_argument("--epochs", default="25,15")   # cnn, resnet18
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]
    epochs = [int(e) for e in args.epochs.split(",")]
    results = {}
    for name, ep in zip(models, epochs):
        print(f"\n===== TRAINING {name} ({ep} epochs) =====")
        m = get_model(name)
        print(f"params: {sum(p.numel() for p in m.parameters()):,}")
        m, hist = train(m, name, ep)
        results[name] = evaluate(m, name)
    json.dump({"models": models}, open(OUT / "meta.json", "w"))

if __name__ == "__main__":
    main()