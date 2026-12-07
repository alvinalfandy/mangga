# MangoSense — Klasifikasi Kematangan Buah Mangga dengan Deep Learning

Proyek mata kuliah **Kecerdasan Buatan (TIF701)** — Semester Gasal 2026/2027
**Kelompok 2** · Kelas: (isi kelas) · Dosen: Donny Maulana, S.Kom., M.M.S.I.

> Sistem klasifikasi tingkat kematangan buah mangga dari citra (5 kelas),
> dibangun dengan **CNN custom** dan **transfer learning ResNet18**,
> dilatih pada 1.575 citra asli, disajikan lewat **web app MangoSense**.

---

## 1. Ringkasan

| Aspek | Nilai |
|---|---|
| Tugas | Klasifikasi gambar (5 kelas) |
| Kelas | `1_SangatMentah · 2_Mentah · 3_Mengkal · 4_Matang · 5_SangatMatang` |
| Dataset | Roboflow Universe — `klasifikasi-kematangan-mangga-qvigo` (CC BY 4.0) |
| Citra asli | 1.575 (315 per kelas) |
| Split | 70/15/15 stratified, seed 42 → **1100 train / 235 valid / 240 test** |
| Model A | CNN custom (4 blok konvolusi, ±13,2 jt parameter) |
| Model B | ResNet18 transfer learning (backbone beku, fc 5 kelas) |
| Akurasi test | CNN **39,6%** · ResNet18 **75,0%** |
| Demo | Web app FastAPI + PyTorch (URL aktif) |

---

## 2. Struktur Repositori

```
mangga-ai/
├── prep.py            # dedup citra augmented + split stratified anti-leakage
├── train.py           # pelatihan CNN & ResNet18, eval lengkap, checkpoint
├── viz.py             # kurva loss/acc, confusion matrix, contoh prediksi
├── server.py          # web app FastAPI (MangoSense) + API /api/predict
├── static/index.html  # frontend UI
├── make_nb.py         # generator notebook Colab
├── Klasifikasi_Kematangan_Mangga_TIF701.ipynb
├── dataset/           # hasil split (train/valid/test)
├── data/              # unduhan mentah Roboflow (jangan dipakai langsung)
└── outputs/           # checkpoint .pt, report JSON, grafik PNG
```

---

## 3. Dataset

- **Sumber:** [Roboflow Universe — klasifikasi-kematangan-mangga-qvigo](https://universe.roboflow.com/ds-conversion/klasifikasi-kematangan-mangga-qvigo)
- **Lisensi:** CC BY 4.0
- **Jumlah:** 1.575 citra asli (315/kelas), versi 1 Roboflow menyediakan 3.150 file
  (1.575 asli × 2 — augmentasi bawaan Roboflow: flip, rotasi 15°, brightness, hue, saturation).
- **Pencegahan data leakage:** file hasil augmentasi Roboflow dideduplikasi
  dengan mencocokkan pola nama `*.rf.<hash>.jpg` — setiap citra asli punya
  tepat 2 hash (asli + augmented). Dedup ini **mencegah kembaran augmented
  bocor antar-split**. Augmentasi dilakukan sendiri di pipeline pelatihan
  (lihat §5), bukan dari Roboflow.
- **Split:** 70/15/15 stratified per kelas, `random_state=42`, tidak ada
  augmentasi saat membagi.

### Statistik split (setelah dedup)

| Set | Jumlah | Proporsi |
|---|---|---|
| Train | 1.100 | 70% |
| Validasi | 235 | 15% |
| Test | 240 | 15% |
| **Total** | **1.575** | 100% |

Setiap kelas seimbang (220/47/48 per kelas pada train/valid/test).

---

## 4. Cara Menjalankan

Persyaratan: Python 3.12+, PyTorch CPU/GPU, torchvision, scikit-learn,
Pillow, matplotlib, fastapi, uvicorn, python-multipart.

```bash
# 1. (opsional) buat environment
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # lihat catatan dependensi

# 2. siapkan dataset (sekali saja)
python prep.py

# 3. latih kedua model
python train.py --models cnn,resnet18 --epochs 25,15

# 4. buat visualisasi
python viz.py

# 5. jalankan web app
python server.py            # → http://127.0.0.1:8093
```

Catatan: unduhan dataset mentah dilakukan lewat Roboflow SDK (`roboflow`)
dengan API key pribadi — lihat `make_nb.py` untuk contoh alur lengkap
unduh → dedup → split.

---

## 5. Arsitektur

### 5.1 CNN Custom ("dari nol")
| Blok | Lapisan | Output |
|---|---|---|
| Input | citra RGB 224×224 | 3×224×224 |
| Blok 1 | Conv2d(3,32,k3,p1) → BN → ReLU → MaxPool | 32×112×112 |
| Blok 2 | Conv2d(32,64,k3,p1) → BN → ReLU → MaxPool | 64×56×56 |
| Blok 3 | Conv2d(64,128,k3,p1) → BN → ReLU → MaxPool | 128×28×28 |
| Blok 4 | Conv2d(128,256,k3,p1) → BN → ReLU → MaxPool | 256×14×14 |
| Klasifikasi | GlobalAvgPool → Dropout(0.5) → Linear(256,5) | 5 |

- Aktivasi: ReLU (tersembunyi), *softmax* (output)
- Loss: CrossEntropyLoss · Optimizer: Adam (lr 1e-3)
- Jumlah parameter: **13.235.973**
- Epoch: 25 · Batch: 32 · Seed: 42

### 5.2 ResNet18 (transfer learning)
- Backbone ResNet18 pra-latih ImageNet, bobot **dibekukan** (freeze),
  lapisan `fc` diganti `Linear(512, 5)`.
- Aktivasi: ReLU / softmax · Loss: CrossEntropyLoss · Optimizer: Adam (lr 1e-3)
- Epoch: 15 · Batch: 32 · Seed: 42

### 5.3 Augmentasi (diterapkan saat training, setelah dedup)
`Resize(256)` → `RandomResizedCrop(224, scale=(0.8, 1.0))` →
`RandomHorizontalFlip(p=0.5)` → `RandomRotation(20°)` →
`ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)` →
normalisasi ImageNet.

---

## 6. Hasil

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| CNN custom | **0,396** | 0,40 | 0,40 | 0,40 |
| ResNet18 | **0,750** | 0,756 | 0,750 | 0,749 |

### Per-kelas (ResNet18, data test)

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1_SangatMentah | 0,865 | 0,938 | 0,900 | 48 |
| 2_Mentah | 0,897 | 0,729 | 0,805 | 48 |
| 3_Mengkal | 0,632 | 0,750 | 0,686 | 48 |
| 4_Matang | 0,659 | 0,563 | 0,607 | 48 |
| 5_SangatMatang | 0,725 | 0,771 | 0,747 | 48 |

ResNet18 (transfer learning) unggul konsisten vs CNN custom pada semua kelas —
wajar karena representasi visual ImageNet yang sudah matang; CNN custom
sebagai *baseline dari nol* tetap melengkapi pembanding ilmiah.

Visualisasi lengkap: `outputs/curves.png`, `outputs/cm_cnn.png`,
`outputs/cm_resnet18.png`, `outputs/prediksi.png`.

---

## 7. Web App (MangoSense)

- Backend: FastAPI (`server.py`) port **8093**, menyajikan ulang UI + endpoint
  prediksi; model dimuat dari checkpoint `outputs/*.pt` saat tersedia
  (auto-load tanpa restart).
- Endpoint:
  - `GET /` — UI
  - `GET /api/health` — status model teraktif + akurasi kedua model
  - `POST /api/predict` — unggah gambar → JSON 5 probabilitas (form-data `file`)
  - `GET /api/models/<nama>` — info arsitektur & metrik
- Preprocessing evaluasi identik dengan pelatihan:
  `Resize((224,224))` → `ToTensor` → Normalize ImageNet.
- Contoh:

```bash
curl -X POST http://127.0.0.1:8093/api/predict -F "file=@mangga.jpg"
```

```json
{"model":"resnet18","top":[{"class":"4_Matang","label":"Matang","ripeness":4,"confidence":0.8129}, ...],"latency_ms":112}
```

---

## 8. Pembagian Kerja (Kelompok 2)

> *Diisi nama & kontribusi 4 anggota. Contoh pembagian:*

| Anggota | Tanggung jawab |
|---|---|
| (Nama 1) | Desain & pelatihan model CNN custom; hyperparameter |
| (Nama 2) | Transfer learning ResNet18; evaluasi & analisis metrik |
| (Nama 3) | Pengumpulan data, preprocessing, anti data-leakage, augmentasi |
| (Nama 4) | Web app, API, visualisasi, laporan & README |

---

## 9. Catatan & Etika

- Seluruh angka pada dokumen ini adalah **hasil pelatihan nyata**, bukan simulasi.
- Dataset berlisensi CC BY 4.0 (wajib mencantumkan atribusi).
- AI generatif digunakan sebagai alat bantu penulisan kode/laporan;
  seluruh hasil diverifikasi dengan menjalankan kode secara nyata.
- Log pelatihan lengkap: `train_log.txt`.

## 10. Lisensi

Kode proyek ini disusun untuk keperluan akademik TIF701. Dataset mengikuti
lisensi aslinya (CC BY 4.0).