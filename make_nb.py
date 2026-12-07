#!/usr/bin/env python3
"""Generate notebook Klasifikasi Kematangan Mangga (Colab-ready)."""
import nbformat as nbf

API_KEY = "ISI_API_KEY_ROBOFLOW_LO"  # isi dari .env / langsung di sini

cells = []

# 1. Install
cells.append(nbf.v4.new_markdown_cell("""# 🥭 Klasifikasi Kematangan Mangga — Deep Learning
**TIF701 Kecerdasan Buatan — Project Kelompok 2** (Prediksi Tingkat Kematangan Buah Berdasarkan Citra)

- **Dataset:** [Roboflow — Klasifikasi kematangan mangga](https://universe.roboflow.com/ds-conversion/klasifikasi-kematangan-mangga-qvigo) (CC BY 4.0)
- **Isi:** 1575 gambar asli (315/kelas), 5 kelas: SangatMentah, Mentah, Mengkal, Matang, SangatMatang
- **Model:** CNN custom (dari nol) vs Transfer Learning ResNet18
- **Protokol anti data-leakage:** dedup duplikat augmentasi Roboflow → split 70/15/15 stratified → augmentasi hanya di train
- **Evaluasi:** accuracy, precision, recall, F1, confusion matrix, kurva training"""))

cells.append(nbf.v4.new_code_cell(
"!pip -q install roboflow scikit-learn matplotlib torch torchvision\n"
"from roboflow import Roboflow\n"
"from pathlib import Path\n"
"import os, re, random, shutil, json, time, math\n"
"import numpy as np\n"
"import torch, torch.nn as nn\n"
"from torch.utils.data import Dataset, DataLoader\n"
"from torchvision import models, transforms\n"
"from PIL import Image\n"
"from collections import Counter\n"
"from sklearn.metrics import classification_report, confusion_matrix, accuracy_score\n"
"\n"
"SEED = 42\n"
"random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)\n"
"DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
"print('Device:', DEVICE, '| cuda name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"))

# 2. download dataset
cells.append(nbf.v4.new_markdown_cell("""## 1) Download Dataset (Roboflow)
Masukkan **API key Roboflow** lo sendiri di bawah (Settings → API Key), lalu jalankan."""))
cells.append(nbf.v4.new_code_cell(
"import os\nAPI_KEY = os.environ.get('ROBOFLOW_API_KEY', 'ISI_API_KEY_ROBOFLOW_LO')\n"
"rf = Roboflow(api_key=API_KEY)\n"
"project = rf.workspace('ds-conversion').project('klasifikasi-kematangan-mangga-qvigo')\n"
"version = project.version(1)\n"
"if not Path('data/train').exists():\n"
"    version.download(model_format='folder', location='data')\n"
"print('Dataset siap:', len(list(Path('data/train').glob('*/*'))), 'gambar (termasuk duplikat augmentasi Roboflow)')"))

# 3. dedup + split
cells.append(nbf.v4.new_markdown_cell("""## 2) Deduplikasi & Split Anti Leakage
Dataset Roboflow berisi duplikat (tiap gambar asli × 2 hasil augmentasi). Duplikat tidak boleh nyebrang split, jadi: **buang duplikat → simpan 1575 asli → split stratified 70/15/15 → augmentasi baru diterapkan saat training**."""))
cells.append(nbf.v4.new_code_cell(
"CLASSES = ['1_SangatMentah', '2_Mentah', '3_Mengkal', '4_Matang', '5_SangatMatang']\n"
"SRC = Path('data/train'); OUT = Path('dataset')\n"
"if OUT.exists(): shutil.rmtree(OUT)\n"
"for cls in CLASSES:\n"
"    bybase = {}\n"
"    for f in sorted((SRC/cls).glob('*')):\n"
"        b = re.sub(r'\\.rf\\.[0-9a-f]+\\.(jpg|jpeg|png)$', '', f.name)\n"
"        bybase.setdefault(b, f)\n"
"    uniq = sorted(bybase.values(), key=lambda p: p.name)\n"
"    random.shuffle(uniq)\n"
"    n = len(uniq); n_tr, n_va = round(n*0.70), round(n*0.15)\n"
"    parts = {'train': uniq[:n_tr], 'valid': uniq[n_tr:n_tr+n_va], 'test': uniq[n_tr+n_va:]}\n"
"    for part, files in parts.items():\n"
"        for f in files:\n"
"            dst = OUT/part/cls/f.name; dst.parent.mkdir(parents=True, exist_ok=True)\n"
"            shutil.copy2(f, dst)\n"
"for part in ('train','valid','test'):\n"
"    print(part, sum(len(list((OUT/part/c).glob('*'))) for c in CLASSES), 'gambar')"))

# 4. data loader + model
cells.append(nbf.v4.new_markdown_cell("""## 3) Data Loader, Augmentasi & Model"""))
cells.append(nbf.v4.new_code_cell(
"IMG_SIZE, BATCH = 224, 64 if torch.cuda.is_available() else 32\n"
"train_tf = transforms.Compose([\n"
"    transforms.Resize((IMG_SIZE+32, IMG_SIZE+32)),\n"
"    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),\n"
"    transforms.RandomHorizontalFlip(),\n"
"    transforms.RandomRotation(20),\n"
"    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),\n"
"    transforms.ToTensor(),\n"
"    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])\n"
"eval_tf = transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)), transforms.ToTensor(),\n"
"    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])\n"
"\n"
"class ImgDS(Dataset):\n"
"    def __init__(self, split, tf):\n"
"        self.paths, self.labels = [], []\n"
"        for i, c in enumerate(CLASSES):\n"
"            for p in sorted((OUT/split/c).glob('*')):\n"
"                self.paths.append(p); self.labels.append(i)\n"
"        self.tf = tf\n"
"    def __len__(self): return len(self.paths)\n"
"    def __getitem__(self, i):\n"
"        img = Image.open(self.paths[i]).convert('RGB')\n"
"        return self.tf(img), self.labels[i]\n"
"\n"
"class CustomCNN(nn.Module):\n"
"    def __init__(self, n_class=5):\n"
"        super().__init__()\n"
"        self.features = nn.Sequential(\n"
"            nn.Conv2d(3,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),\n"
"            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),\n"
"            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),\n"
"            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2))\n"
"        self.classifier = nn.Sequential(\n"
"            nn.Flatten(), nn.Dropout(0.4),\n"
"            nn.Linear(256*14*14, 256), nn.ReLU(), nn.Dropout(0.4),\n"
"            nn.Linear(256, n_class))\n"
"    def forward(self, x): return self.classifier(self.features(x))\n"
"\n"
"def get_model(name):\n"
"    if name == 'cnn': return CustomCNN().to(DEVICE)\n"
"    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)\n"
"    m.fc = nn.Linear(m.fc.in_features, 5)\n"
"    return m.to(DEVICE)"))

# 5. train function
cells.append(nbf.v4.new_code_cell(
"def train(name, epochs):\n"
"    tr, va = ImgDS('train', train_tf), ImgDS('valid', eval_tf)\n"
"    dl_tr = DataLoader(tr, BATCH, shuffle=True, num_workers=2)\n"
"    dl_va = DataLoader(va, BATCH, shuffle=False, num_workers=2)\n"
"    model, crit = get_model(name), nn.CrossEntropyLoss()\n"
"    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)\n"
"    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=4)\n"
"    hist = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}\n"
"    best = {'acc':0, 'state': None}\n"
"    for ep in range(1, epochs+1):\n"
"        model.train(); rl=rc=nb=0.0\n"
"        for xb, yb in dl_tr:\n"
"            xb, yb = xb.to(DEVICE), yb.to(DEVICE)\n"
"            opt.zero_grad(); out = model(xb); loss = crit(out, yb)\n"
"            loss.backward(); opt.step()\n"
"            rl += loss.item()*len(xb); rc += (out.argmax(1)==yb).sum().item(); nb += len(xb)\n"
"        model.eval(); vl=vc=vn=0.0\n"
"        with torch.no_grad():\n"
"            for xb, yb in dl_va:\n"
"                xb, yb = xb.to(DEVICE), yb.to(DEVICE)\n"
"                out = model(xb); loss = crit(out, yb)\n"
"                vl += loss.item()*len(xb); vc += (out.argmax(1)==yb).sum().item(); vn += len(xb)\n"
"        sched.step(vc/vn)\n"
"        hist['train_loss'].append(rl/nb); hist['train_acc'].append(rc/nb)\n"
"        hist['val_loss'].append(vl/vn); hist['val_acc'].append(vc/vn)\n"
"        if vc/vn > best['acc']:\n"
"            best = {'acc': vc/vn, 'state': {k: v.clone() for k, v in model.state_dict().items()}}\n"
"        print(f'[{name}] ep {ep:02d}/{epochs} | loss {rl/nb:.4f}/{vl/vn:.4f} | acc {rc/nb:.4f}/{vc/vn:.4f}')\n"
"    model.load_state_dict(best['state'])\n"
"    torch.save(model.state_dict(), f'{name}.pt')\n"
"    return model, hist"))

# 6. run both models
cells.append(nbf.v4.new_markdown_cell("""## 4) Training — CNN Custom (25 epoch)"""))
cells.append(nbf.v4.new_code_cell(
"t0 = time.time()\n"
"cnn, hist_cnn = train('cnn', 25)\n"
"print(f'Selesai dalam {(time.time()-t0)/60:.1f} menit')"))
cells.append(nbf.v4.new_markdown_cell("""## 5) Training — Transfer Learning ResNet18 (15 epoch)"""))
cells.append(nbf.v4.new_code_cell(
"t0 = time.time()\n"
"resnet, hist_res = train('resnet18', 15)\n"
"print(f'Selesai dalam {(time.time()-t0)/60:.1f} menit')"))

# 7. evaluate
cells.append(nbf.v4.new_markdown_cell("""## 6) Evaluasi — Test Set"""))
cells.append(nbf.v4.new_code_cell(
"def evaluate(model, name):\n"
"    te = ImgDS('test', eval_tf)\n"
"    dl = DataLoader(te, BATCH, shuffle=False, num_workers=2)\n"
"    model.eval(); ys, ps = [], []\n"
"    with torch.no_grad():\n"
"        for xb, yb in dl:\n"
"            out = model(xb.to(DEVICE)); ys += yb.tolist(); ps += out.argmax(1).tolist()\n"
"    print(f'\\n===== {name} =====')\n"
"    print('Accuracy:', round(accuracy_score(ys, ps), 4))\n"
"    print(classification_report(ys, ps, target_names=CLASSES, zero_division=0))\n"
"    print('Confusion matrix:'); print(confusion_matrix(ys, ps))\n"
"    return ys, ps\n"
"\n"
"r1 = evaluate(cnn, 'CNN Custom')\n"
"r2 = evaluate(resnet, 'ResNet18 (transfer learning)')"))

# 8. plots
cells.append(nbf.v4.new_markdown_cell("""## 7) Visualisasi — Kurva & Confusion Matrix"""))
cells.append(nbf.v4.new_code_cell(
"import matplotlib.pyplot as plt\n"
"fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))\n"
"for name, h, lab in [('cnn', hist_cnn, 'CNN custom'), ('resnet18', hist_res, 'ResNet18')]:\n"
"    e = range(1, len(h['train_loss'])+1)\n"
"    axs[0].plot(e, h['train_loss'], 'o-', ms=3, label=f'{lab} train')\n"
"    axs[0].plot(e, h['val_loss'], 's--', ms=3, label=f'{lab} valid')\n"
"    axs[1].plot(e, h['train_acc'], 'o-', ms=3, label=f'{lab} train')\n"
"    axs[1].plot(e, h['val_acc'], 's--', ms=3, label=f'{lab} valid')\n"
"axs[0].set_title('Loss'); axs[0].legend(); axs[0].grid(alpha=.3)\n"
"axs[1].set_title('Accuracy'); axs[1].legend(); axs[1].grid(alpha=.3)\n"
"plt.tight_layout(); plt.show()\n"
"\n"
"for name, (ys, ps), lab in [('cnn', r1, 'CNN Custom'), ('resnet18', r2, 'ResNet18')]:\n"
"    cm = confusion_matrix(ys, ps)\n"
"    fig, ax = plt.subplots(figsize=(6, 5))\n"
"    im = ax.imshow(cm, cmap='Blues')\n"
"    ax.set_xticks(range(5)); ax.set_yticks(range(5))\n"
"    ax.set_xticklabels([c.split('_',1)[1] for c in CLASSES], rotation=30, ha='right')\n"
"    ax.set_yticklabels([c.split('_',1)[1] for c in CLASSES])\n"
"    for i in range(5):\n"
"        for j in range(5):\n"
"            ax.text(j, i, cm[i,j], ha='center', va='center', color='white' if cm[i,j]>cm.max()/2 else 'black')\n"
"    ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual'); ax.set_title(f'Confusion Matrix — {lab}')\n"
"    plt.colorbar(im); plt.show()"))

# 9. save
cells.append(nbf.v4.new_markdown_cell("""## 8) Simpan Hasil & Kesimpulan
- `cnn.pt` / `resnet18.pt` = model terlatih (checkpoint)
- Data train/valid/test: folder `dataset/`
- Konfigurasi: input 224×224, Adam lr 1e-3 + ReduceLROnPlateau, weight decay 1e-4, batch 64 (GPU)
- **Kesimpulan:** bandingkan akurasi & F1 CNN custom vs ResNet18, sebut kelas mana paling sering salah (biasanya kelas berdekatan: Mentah↔Mengkal), dan jelaskan overfitting/underfitting dari kurva."""))
cells.append(nbf.v4.new_code_cell(
"import shutil\n"
"!zip -rq hasil_project.zip cnn.pt resnet18.pt dataset\n"
"shutil.copy('hasil_project.zip', '/content/hasil_project.zip')\n"
"from google.colab import files\n"
"files.download('/content/hasil_project.zip')  # download model + dataset" if False else
"print('Checkpoint tersimpan: cnn.pt, resnet18.pt')\n"
"print('Folder dataset siap: dataset/ (train/valid/test)')"))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "name": "klasifikasi-kematangan-mangga-TIF701.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"}
}
nbf.write(nb, "Klasifikasi_Kematangan_Mangga_TIF701.ipynb")
print("Notebook dibuat")