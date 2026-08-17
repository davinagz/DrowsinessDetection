# 👁️ Sistem Deteksi Kantuk Real-time

## 📦 Requirements

### 1. Install Dependencies
Buka terminal PowerShell (di dalam virtual environment project) dan jalankan:

```powershell
pip install opencv-python numpy scipy dlib
pip install tensorflow
pip install "numpy<2"
```

> ⚠️ **Urutan penting:** install `tensorflow` dulu (membawa Keras 3
> otomatis), **baru** install ulang `numpy<2` setelahnya. TensorFlow versi
> baru akan menarik NumPy 2.x sebagai dependency, tapi **dlib butuh
> NumPy < 2.0** — kalau tidak, akan muncul error runtime
> `"Unsupported image type, must be 8bit gray or RGB image"`.

**Jika ada error dengan dlib, coba:**
```powershell
pip install cmake
pip install dlib
```

### 2. File yang Diperlukan

File `shape_predictor_68_face_landmarks.dat` sudah ada ✅

Model eye dan mouth (format `.keras`) di folder `models/final/` sudah ada ✅
- `best_eye_model_final.keras`
- `best_mouth_model_final.keras`

## 🚀 Cara Menjalankan

### Metode 1: Langsung dari Terminal
```powershell
cd "C:\Users\Davina Gizkatri\Downloads\Program_Kelompok_Drowsiness Detection EfficientNet-B0"
python test/realtime_detection.py
```

### Metode 2: Dari VS Code
1. Buka file `realtime_detection.py`
2. Klik kanan → "Run Python File in Terminal"
3. Atau tekan `F5` untuk debug mode

## 🎮 Kontrol Program

Saat program berjalan:
- **`q`** - Keluar/Quit
- **`l`** - Toggle Landmarks (titik wajah)
- **`p`** - Toggle Panel info
- **`h`** - Toggle Head Pose (arah kepala)
- **`m`** - Toggle Model Info
- **`r`** - Reset counter
- **`s`** - Screenshot

## 📊 Apa yang Dideteksi?

1. **Mata Tertutup** (Eye Closure)
   - Menggunakan EAR (Eye Aspect Ratio)
   - Model CNN EfficientNetB0 (224x224) dengan akurasi **99.54%**

2. **Menguap** (Yawning)
   - Menggunakan MAR (Mouth Aspect Ratio)
   - Model CNN EfficientNetB0 (224x224) dengan akurasi **89.77%**

3. **Posisi Kepala** (Head Pose)
   - Deteksi kepala menunduk/menoleh

4. **PERCLOS** - Persentase mata tertutup
5. **Blink Rate** - Kecepatan kedipan mata

## 🎯 Status yang Ditampilkan

- **NORMAL** 🟢 - Tidak ada tanda kantuk
- **DROWSY** 🟡 - Mengantuk (menguap, kepala menunduk)
- **WARNING** 🟠 - Peringatan (mata tertutup > 1 detik)
- **CRITICAL** 🔴 - Bahaya! (mata tertutup > 2 detik)
- **NO FACE** 🔵 - Wajah tidak terdeteksi

## 📝 Log File

Program akan membuat log di:
```
C:\Users\Davina Gizkatri\Downloads\Program_Kelompok_Drowsiness Detection EfficientNet-B0\logs\realtime\
```

## ⚠️ Troubleshooting

### Camera tidak terbuka
```python
# Edit di realtime_detection.py class Config
CAMERA_INDEX = 0  # Coba 0, 1, atau 2
```

### FPS terlalu rendah
- Kurangi resolusi kamera
- Matikan beberapa fitur visualisasi (landmarks, head pose)
- Tekan `l`, `p`, `h` untuk toggle
- Naikkan `SKIP_MODEL_FRAMES` di `Config`

### Model tidak load / "Model file not found"
Pastikan file ada di **`models/final/`**:
- ✅ `best_eye_model_final.keras`
- ✅ `best_mouth_model_final.keras`

### Error saat load model: dump config Keras yang sangat panjang
Ini tanda **mismatch versi Keras** — model `.keras` disimpan dari
environment Keras 3, tapi TensorFlow lokal masih versi lama (Keras 2,
TF < 2.16). **Solusi:**
```powershell
pip install --upgrade tensorflow
pip install "numpy<2"
```

### Error dlib: `RuntimeError: Unsupported image type, must be 8bit gray or RGB image`
Disebabkan NumPy versi 2.x yang ikut ter-install otomatis bareng
TensorFlow. **Solusi:**
```powershell
pip install "numpy<2"
```

## 🔧 Konfigurasi

Edit nilai threshold di `realtime_detection.py` class `Config`:
- `EAR_THRESHOLD = 0.23` - Ambang mata tertutup
- `MAR_THRESHOLD = 0.55` - Ambang menguap
- `PERCLOS_THRESHOLD = 15.0` - Ambang PERCLOS
- `EYE_CLOSED_THRESHOLD = 0.50` - Ambang probabilitas model mata tertutup
- `YAWN_THRESHOLD = 0.55` / `YAWN_HIGH_CONFIDENCE = 0.65` - Ambang probabilitas model menguap

## 📸 Screenshot

Tekan `s` untuk menyimpan screenshot dengan format:
```
drowsy_YYYYMMDD_HHMMSS.png
```

## 💡 Tips

1. Pastikan pencahayaan cukup
2. Posisi wajah menghadap kamera
3. Jarak ideal: 50-70 cm dari kamera
4. Hindari background yang ramai

## 📚 Ringkasan Spesifikasi

- Model Accuracy: Eye **99.54%**, Mouth **89.77%**
- Input Size: **224x224x3**
- Preprocessing: `preprocess_input` khusus EfficientNet (bukan `/255.0`)
- Architecture: EfficientNet-B0 (custom head)
- Format Model: `.keras`
- Framework: TensorFlow ≥ 2.18 / Keras 3.x
- Face Detection: dlib (68 landmarks)