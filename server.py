#!/usr/bin/env python3
"""MangoSense — API klasifikasi kematangan mangga (TIF701 Kelompok 2).
Auto-loads checkpoint dari outputs/ saat tersedia (tanpa restart)."""
import io, json, time, re
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
OUT = BASE / "outputs"
CLASSES = ["1_SangatMentah", "2_Mentah", "3_Mengkal", "4_Matang", "5_SangatMatang"]
LABELS = ["Sangat Mentah", "Mentah", "Mengkal", "Matang", "Sangat Matang"]
RIPENESS = [1, 2, 3, 4, 5]  # indeks kematangan

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---- arsitektur (sama persis dgn train.py) ----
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

class Predictor:
    """Lazy loader: model aktif otomatis begitu checkpoint muncul."""
    def __init__(self):
        self.model = None
        self.name = None
        self.loaded_at = None
        self.prefer = ["resnet18", "cnn"]
        self.ood = None  # dict statistik OOD (means, prec, threshold)

    def available_checkpoint(self):
        for n in self.prefer:
            p = OUT / f"{n}.pt"
            if p.exists():
                return n, p
        return None, None

    def _load_ood(self):
        p = OUT / "ood_stats.npz"
        if p.exists():
            st = np.load(p)
            self.ood = {
                "means": st["means"], "prec": st["prec"],
                "threshold": float(st["threshold"]),
            }

    def ensure_loaded(self):
        name, path = self.available_checkpoint()
        if name is None:
            return False
        if self.model is None or (self.name != name and self.loaded_at and path.stat().st_mtime > self.loaded_at):
            torch.set_num_threads(2)
            if name == "resnet18":
                m = models.resnet18(weights=None)
                m.fc = nn.Linear(m.fc.in_features, 5)
            else:
                m = CustomCNN()
            m.load_state_dict(torch.load(path, map_location="cpu"))
            m.eval()
            self.model, self.name, self.loaded_at = m, name, path.stat().st_mtime
            self._load_ood()
        return True

    def _features(self, x):
        """Fitur penultimate (sebelum classifier) — untuk deteksi bukan-mangga."""
        m = self.model
        with torch.no_grad():
            if self.name == "resnet18":
                x = m.conv1(x); x = m.bn1(x); x = m.relu(x); x = m.maxpool(x)
                x = m.layer1(x); x = m.layer2(x); x = m.layer3(x); x = m.layer4(x)
                x = m.avgpool(x); return x.flatten(1)
            return m.features(x).flatten(1)

    def _oo_distance(self, feat):
        """Jarak Mahalanobis ke kelas mangga terdekat."""
        if self.ood is None:
            return None
        d = [np.sqrt((feat - mu) @ self.ood["prec"] @ (feat - mu)) for mu in self.ood["means"]]
        return float(min(d))

    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        x = eval_tf(img).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
        feat = self._features(x)[0].numpy()
        ood_dist = self._oo_distance(feat)
        is_mango = ood_dist is None or ood_dist <= self.ood["threshold"]
        order = torch.argsort(probs, descending=True)
        top = [{"class": CLASSES[i], "label": LABELS[i], "ripeness": RIPENESS[i],
                "confidence": round(float(probs[i]), 4)} for i in order.tolist()]
        if not is_mango:
            top = [{"class": "bukan_mangga", "label": "Bukan Mangga", "ripeness": None,
                    "confidence": None}] + top[:3]
        return {
            "model": self.name,
            "is_mango": is_mango,
            "ood_distance": round(ood_dist, 2) if ood_dist is not None else None,
            "ood_threshold": round(self.ood["threshold"], 2) if self.ood else None,
            "top": top,
            "probs": [round(float(p), 4) for p in probs.tolist()],
            "labels": LABELS,
        }

predictor = Predictor()
app = FastAPI(title="MangoSense API")

def _report(model):
    p = OUT / f"{model}_report.json"
    if p.exists():
        return json.load(open(p))
    return None

@app.get("/api/health")
def health():
    name, _ = predictor.available_checkpoint()
    metrics = {}
    for m in ("cnn", "resnet18"):
        r = _report(m)
        if r:
            metrics[m] = r.get("accuracy")
    return {"model_ready": name is not None, "model": name, "classes": CLASSES, "metrics": metrics}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not predictor.ensure_loaded():
        return JSONResponse({"error": "model_belum_ready", "message": "Model masih dilatih, coba lagi nanti."}, status_code=503)
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        return JSONResponse({"error": "file_terlalu_besar", "message": "Maks 10 MB."}, status_code=400)
    t0 = time.time()
    try:
        result = predictor.predict(data)
    except Exception as e:
        return JSONResponse({"error": "prediksi_gagal", "message": str(e)}, status_code=422)
    result["latency_ms"] = round((time.time() - t0) * 1000)
    return result

# SPA
@app.get("/")
def index(): return FileResponse(BASE / "static" / "index.html")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8093)