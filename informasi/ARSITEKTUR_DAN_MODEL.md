# 📐 ARSITEKTUR APLIKASI DAN MODEL

## 📑 Daftar Isi

1. [Overview Sistem](#overview-sistem)
2. [Arsitektur Aplikasi](#arsitektur-aplikasi)
3. [Model EfficientNet-B0](#model-efficientnet-b0)
4. [Detail Model yang Sudah Dilatih](#detail-model-yang-sudah-dilatih)
5. [Pipeline Deteksi](#pipeline-deteksi)
6. [Teknologi yang Digunakan](#teknologi-yang-digunakan)

---

## 🎯 Overview Sistem

Sistem deteksi kantuk berbasis **Computer Vision** dan **Deep Learning** yang menggunakan:
- **EfficientNet-B0** (custom, 224x224) untuk klasifikasi mata dan mulut
- **Dlib** untuk deteksi wajah dan 68 facial landmarks
- **OpenCV** untuk video processing
- **Flask** untuk web interface

### Tujuan Sistem
Mendeteksi tanda-tanda kantuk secara real-time melalui:
- ✅ Eye Aspect Ratio (EAR) - Deteksi mata tertutup
- ✅ Mouth Aspect Ratio (MAR) - Deteksi menguap
- ✅ PERCLOS - Persentase penutupan mata
- ✅ Blink Rate - Frekuensi kedipan
- ✅ Head Pose - Posisi kepala

---

## 🏗️ Arsitektur Aplikasi

### 1. Struktur Modular

```
┌─────────────────────────────────────────────────────────────┐
│                    APLIKASI UTAMA                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   app.py     │    │ realtime_    │    │   utils.py   │  │
│  │   (Flask)    │◄───┤ detection.py │◄───┤  (Helpers)   │  │
│  │              │    │  (Core)      │    │              │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         │                   │                    │          │
│         │                   │                    │          │
│         ▼                   ▼                    ▼          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Templates   │    │   Models     │    │  Config      │  │
│  │  (HTML/CSS)  │    │ (Eye/Mouth)  │    │  (Settings)  │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 2. Komponen Utama

#### **a) app.py - Flask Web Application**
```python
# Fungsi Utama:
- Flask server untuk web interface
- Video streaming via HTTP
- REST API untuk statistik real-time
- Threading untuk non-blocking processing
```

**Fitur:**
- 🌐 Web-based interface (port 5000)
- 📹 Real-time video streaming
- 📊 Live statistics dashboard
- 🔄 Reset functionality

**Endpoints:**
- `/` - Halaman utama
- `/video_feed` - Video stream endpoint
- `/stats` - API statistik (JSON)
- `/reset` - Reset detector (POST)

#### **b) realtime_detection.py - Core Detection Engine**
```python
# Kelas Utama:
- OptimizedDetector: Main detection class
- Config: Configuration management
- Model loading (via tf.keras.models.load_model) & inference
```

**Komponen:**
1. **Model Management**
   - Load model `.keras` utuh (arsitektur + bobot) via `load_model()`
   - Caching predictions
   - Adaptive frame skipping

2. **Detection Pipeline**
   - Face detection (dlib)
   - Feature extraction (landmarks)
   - Model inference (eye/mouth)
   - Metric calculation

3. **Optimization**
   - Adaptive frame skipping (2-5 frames)
   - Threading untuk predictions
   - Smoothing dengan deque
   - Target FPS: 25

#### **c) utils.py - Helper Functions**
```python
# Fungsi Utama:
- get_facial_landmarks(): Deteksi 68 landmarks
- get_ear(): Hitung Eye Aspect Ratio
- get_mar(): Hitung Mouth Aspect Ratio
- get_head_pose(): Estimasi posisi kepala
- Preprocessing untuk model input (EfficientNet preprocess_input, 224x224)
```

**Classes:**
- `BlinkDetector` - Deteksi dan hitung kedipan
- `PERCLOSCalculator` - Hitung PERCLOS
- `YawnTracker` - Track menguap
- `EyeClosureTracker` - Track durasi mata tertutup

#### **d) config.py - Configuration**
```python
# Path management
- Model directories (models/final/*.keras)
- Dataset paths
- Log directories
```

---

## 🧠 Model EfficientNet-B0

### Arsitektur EfficientNet-B0

EfficientNet-B0 adalah arsitektur CNN modern yang **efisien dan ringan**:

```
┌─────────────────────────────────────────────────────────────┐
│              EFFICIENTNET-B0 ARCHITECTURE                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  INPUT: 224x224x3 RGB Image                                 │
│         │                                                    │
│         ▼                                                    │
│  ┌──────────────────────────────────────────────┐          │
│  │   EfficientNet-B0 Base (Pretrained ImageNet) │          │
│  │   - MBConv Blocks (Mobile Inverted Bottleneck)│          │
│  │   - Compound Scaling (depth/width/resolution) │          │
│  │   - Swish Activation                          │          │
│  │   - Squeeze-and-Excitation                    │          │
│  └──────────────────────────────────────────────┘          │
│         │                                                    │
│         ▼                                                    │
│  ┌──────────────────────────────────────────────┐          │
│  │   Custom Classification Head                  │          │
│  │   - GlobalAveragePooling2D                    │          │
│  │   - BatchNormalization                        │          │
│  │   - Dropout(0.4)                              │          │
│  │   - Dense(128, activation='relu')             │          │
│  │   - Dropout(0.3)                              │          │
│  │   - Dense(1, activation='sigmoid')            │          │
│  └──────────────────────────────────────────────┘          │
│         │                                                    │
│         ▼                                                    │
│  OUTPUT: Probability [0.0 - 1.0]                           │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Keunggulan EfficientNet-B0

#### **1. Compound Scaling**
EfficientNet menggunakan **compound scaling** yang menyeimbangkan:
- 📏 **Depth** (jumlah layers)
- 📐 **Width** (jumlah channels)
- 🖼️ **Resolution** (ukuran input)

Formula scaling:
```
depth:      d = α^φ
width:      w = β^φ  
resolution: r = γ^φ

dimana: α·β²·γ² ≈ 2
        α ≥ 1, β ≥ 1, γ ≥ 1
```

#### **2. MBConv Blocks (Mobile Inverted Bottleneck)**
```
┌──────────────────────────────────────────┐
│        MBConv Block Structure            │
├──────────────────────────────────────────┤
│                                          │
│  Input                                   │
│    │                                     │
│    ▼                                     │
│  [1x1 Conv] ← Expansion                 │
│    │                                     │
│    ▼                                     │
│  [Depthwise Conv 3x3] ← Spatial         │
│    │                                     │
│    ▼                                     │
│  [Squeeze-Excitation] ← Attention       │
│    │                                     │
│    ▼                                     │
│  [1x1 Conv] ← Projection                │
│    │                                     │
│    ▼                                     │
│  Output (+residual)                     │
│                                          │
└──────────────────────────────────────────┘
```

#### **3. Squeeze-and-Excitation (SE)**
Mekanisme attention untuk recalibrate feature maps:

```python
# SE Block
GlobalAvgPooling → Dense(reduce) → ReLU → Dense(expand) → Sigmoid → Multiply
```

**Efek:** Model fokus pada fitur yang penting (mis: mata, mulut)

### Input Processing

> ⚠️ Preprocessing model **bukan** normalisasi sederhana `/255.0`, melainkan
> `preprocess_input` khusus EfficientNet (scaling & centering sesuai bobot
> ImageNet yang dipakai saat training).

```python
from tensorflow.keras.applications.efficientnet import preprocess_input

def preprocess_image(image):
    """
    Preprocessing untuk EfficientNet-B0 (custom, 224x224)
    """
    # 1. Resize ke 224x224
    image = cv2.resize(image, (224, 224))

    # 2. Pastikan tipe float32
    image = image.astype('float32')

    # 3. Preprocessing khusus EfficientNet (bukan /255.0)
    image = preprocess_input(image)

    # 4. Expand dimensions untuk batch
    image = np.expand_dims(image, axis=0)

    return image
```

---

## 📊 Detail Model yang Sudah Dilatih

### Model 1: Eye Model (Deteksi Mata Terbuka/Tertutup)

#### **Spesifikasi Model**
```json
{
  "model_name": "best_eye_model_final",
  "architecture": "EfficientNetB0 (custom head)",
  "framework": "TensorFlow/Keras 3",
  "input_shape": [224, 224, 3],
  "output_classes": 2,
  "class_names": ["Closed", "Open"],
  "file_format": ".keras"
}
```

#### **Performance Metrics**

| Metric | Score |
|--------|-------|
| **Test/Val Accuracy** | **99.54%** ✅ |

> Model ini adalah hasil training ulang (bukan model bawaan project awal),
> dengan akurasi jauh lebih tinggi dibanding model lama (72.48%).

### Model 2: Mouth Model (Deteksi Menguap)

#### **Spesifikasi Model**
```json
{
  "model_name": "best_mouth_model_final",
  "architecture": "EfficientNetB0 (custom head)",
  "framework": "TensorFlow/Keras 3",
  "input_shape": [224, 224, 3],
  "output_classes": 2,
  "class_names": ["No Yawn", "Yawn"],
  "file_format": ".keras"
}
```

#### **Performance Metrics**

| Metric | Score |
|--------|-------|
| **Test/Val Accuracy** | **89.77%** ✅ |

> Model ini juga hasil training ulang, jauh lebih baik dibanding model lama
> (58.26%), sehingga threshold deteksi menguap bisa diturunkan sedikit
> karena tingkat kepercayaan model sudah tinggi.

### Perbandingan Model

| Aspek | Eye Model | Mouth Model |
|-------|-----------|-------------|
| Accuracy | 99.54% ✅ | 89.77% ✅ |
| Input Size | 224x224 | 224x224 |
| File | `best_eye_model_final.keras` | `best_mouth_model_final.keras` |
| Reliability | Sangat Baik | Baik |
| EAR Threshold | 0.23 | - |
| MAR Threshold | - | 0.55 |
| Eye Closed Prob. Threshold | 0.50 | - |
| Yawn Prob. Threshold (confirmed / high-conf) | - | 0.55 / 0.65 |

---

## 🔄 Pipeline Deteksi

### Flow Diagram Lengkap

```
┌─────────────────────────────────────────────────────────────┐
│                  DETECTION PIPELINE                          │
└─────────────────────────────────────────────────────────────┘

INPUT: Video Frame (800x600)
         │
         ▼
┌────────────────────┐
│  1. Face Detection │  ← Dlib Frontal Face Detector
└────────────────────┘
         │
         ▼
┌────────────────────┐
│ 2. Get 68 Landmarks│  ← Dlib Shape Predictor
└────────────────────┘
         │
         ├─────────────────┬─────────────────┬──────────────┐
         ▼                 ▼                 ▼              ▼
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│Extract Eyes │   │Extract Mouth│   │Calculate EAR│   │Calculate MAR│
│  (36-47)    │   │   (48-67)   │   │   Formula   │   │   Formula   │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
         │                 │                 │                 │
         ▼                 ▼                 ▼                 ▼
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│ Preprocess  │   │ Preprocess  │   │Blink Detector│   │Yawn Tracker │
│ 224x224 RGB │   │ 224x224 RGB │   │             │   │            │
│(EffNet prep)│   │(EffNet prep)│   │             │   │            │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
         │                 │                 │                 │
         ▼                 ▼                 ▼                 ▼
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│  Eye Model  │   │ Mouth Model │   │  PERCLOS    │   │   Head Pose │
│ (Closed/    │   │ (Yawn/      │   │ Calculator  │   │  Estimation │
│  Open)      │   │  No Yawn)   │   │             │   │             │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
         │                 │                 │                 │
         └─────────────────┴─────────────────┴─────────────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │  Decision Logic │
                  │  - Thresholds   │
                  │  - Confidence   │
                  │  - Smoothing    │
                  └─────────────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Status Detection│
                  │ ✅ NORMAL       │
                  │ ⚠️  DROWSY      │
                  │ 🟠 WARNING      │
                  │ 🚨 CRITICAL     │
                  └─────────────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Visualization   │
                  │ - Landmarks     │
                  │ - Metrics       │
                  │ - Alerts        │
                  └─────────────────┘
                           │
                           ▼
                    OUTPUT: Annotated Frame
```

### Detail Setiap Tahap

#### **Tahap 1: Face Detection**
```python
# Menggunakan Dlib HOG-based detector
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
gray = np.ascontiguousarray(gray, dtype=np.uint8)
faces = detector(gray, 0)

# Pilih wajah terbesar jika ada multiple faces
face = max(faces, key=lambda rect: rect.width() * rect.height())
```

**Output:** Bounding box koordinat wajah

#### **Tahap 2: Facial Landmarks**
```python
# 68 facial landmarks dari Dlib
shape = predictor(gray, face)
landmarks = np.array([[p.x, p.y] for p in shape.parts()])
```

**Landmark Groups:**
- **Eyes:** 36-47 (left: 36-41, right: 42-47)
- **Mouth:** 48-67 (outer: 48-59, inner: 60-67)
- **Nose:** 27-35
- **Eyebrows:** 17-26
- **Jaw:** 0-16

#### **Tahap 3: Feature Extraction**

**EAR Calculation:**
```python
def eye_aspect_ratio(eye):
    A = ||p2 - p6||
    B = ||p3 - p5||
    C = ||p1 - p4||
    EAR = (A + B) / (2.0 * C)
    return EAR

EAR = (left_EAR + right_EAR) / 2.0
```

**MAR Calculation:**
```python
def mouth_aspect_ratio(mouth):
    A = ||p62 - p68||
    B = ||p63 - p67||
    C = ||p64 - p66||
    D = ||p61 - p65||
    MAR = (A + B + C) / (3.0 * D)
    return MAR
```

#### **Tahap 4: ROI Extraction & Preprocessing**

**Eye ROI:**
```python
from tensorflow.keras.applications.efficientnet import preprocess_input

x_min = min(eye[:, 0]) - padding
x_max = max(eye[:, 0]) + padding
y_min = min(eye[:, 1]) - padding
y_max = max(eye[:, 1]) + padding

eye_roi = frame[y_min:y_max, x_min:x_max]
eye_roi = cv2.resize(eye_roi, (224, 224))
eye_roi = eye_roi.astype('float32')
eye_roi = preprocess_input(eye_roi)   # bukan /255.0
```

**Mouth ROI:** proses sama seperti eye ROI, hanya area cropping berbeda.

#### **Tahap 5: Model Inference**

```python
eye_prob = eye_model.predict(
    np.expand_dims(eye_roi, 0),
    verbose=0
)[0][0]

yawn_prob = mouth_model.predict(
    np.expand_dims(mouth_roi, 0),
    verbose=0
)[0][0]
```

**Output:**
- `eye_prob`: 0.0-1.0 (0=closed, 1=open — perhatikan arah interpretasi bisa
  berbeda sesuai urutan class saat training; sesuaikan dengan logic aktual
  di kode)
- `yawn_prob`: 0.0-1.0 (0=no yawn, 1=yawn)

#### **Tahap 6: Smoothing & Filtering**

```python
self.eye_predictions.append(eye_prob)
smoothed_eye = np.mean(self.eye_predictions)

self.mouth_predictions.append(yawn_prob)
smoothed_yawn = np.mean(self.mouth_predictions)
```

#### **Tahap 7: Metric Tracking**

```python
blink_detector.update(EAR)
perclos_calc.update(EAR)
yawn_tracker.update(MAR)
eye_closure_tracker.update(EAR)

blink_rate = blink_detector.get_blink_rate(window=60)
perclos = perclos_calc.get_perclos()
closure_duration = eye_closure_tracker.get_current_duration()
```

#### **Tahap 8: Decision Logic (ringkas, sesuai `realtime_detection.py`)**

```python
# Prioritas: eye closure duration > model prob > EAR fallback
if eye_closure_duration >= 2.0:
    status = "CRITICAL"
elif eye_closure_duration >= 1.0:
    status = "WARNING"
elif eye_closed_prob > 0.50:
    status = "WARNING (model)"
elif avg_ear < 0.23:
    status = "INFO (EAR rendah)"

if current_yawn_duration > 1.5:
    status = "DROWSY" if status == "NORMAL" else status
elif yawn_prob > 0.65:
    status = "INFO (yawn model - high conf)"
elif yawn_prob > 0.55 and avg_mar > 0.55:
    status = "INFO (yawn model + MAR)"

if perclos > 15.0 * 1.5:
    # PERCLOS sangat tinggi → alert danger
    ...
elif perclos > 15.0:
    # PERCLOS tinggi → alert warning
    ...
```

### Optimization Techniques

#### **1. Adaptive Frame Skipping**
```python
if self.model_frame_counter >= self.adaptive_skip:
    self.model_frame_counter = 0
    # Run model inference
    ...
else:
    # Use cached predictions
    ...
```

**Efek:** Skip 2-5 frame → FPS naik signifikan, minimal impact pada akurasi karena smoothing.

#### **2. Threading untuk Model Inference**
```python
# Background thread untuk predictions (lihat start_prediction_thread di realtime_detection.py)
```

**Benefit:** Non-blocking main thread

#### **3. Caching & Reuse**
```python
self.cached_eye_prob = eye_prob
self.cached_yawn_prob = yawn_prob
```

---

## 🛠️ Teknologi yang Digunakan

### Core Technologies

#### **1. Deep Learning Framework**
```python
TensorFlow 2.18+ / Keras 3.x
├── EfficientNet-B0 (pretrained, custom head)
├── Transfer Learning
├── Binary Classification
└── Model disimpan format .keras (arsitektur + bobot)
```

**Version:** TensorFlow ≥ 2.18, Keras 3.x
**Deployment:** CPU inference (CUDA disabled untuk compatibility)

> ⚠️ **Penting:** Model `.keras` yang dipakai project ini disimpan dari
> environment Keras 3. Kalau environment lokal masih pakai TensorFlow
> < 2.16 (Keras 2 legacy), model **tidak akan bisa di-load**
> (`load_model()` akan gagal parsing config). Pastikan TensorFlow versi
> ≥ 2.16 sebelum menjalankan program.

#### **2. Computer Vision**
```python
OpenCV (cv2)
├── Video capture & processing
├── Image preprocessing
├── Drawing utilities
└── ROI extraction
```

#### **3. Face Detection & Landmarks**
```python
Dlib
├── Frontal Face Detector (HOG-based)
├── 68 Facial Landmarks Predictor
└── Shape Predictor Model
```

**Model Required:** `shape_predictor_68_face_landmarks.dat`

> ⚠️ dlib versi lama kadang error `"Unsupported image type"` kalau
> environment sudah pakai **NumPy 2.x** (biasa terjadi setelah upgrade
> TensorFlow). Jika terjadi, downgrade dengan `pip install "numpy<2"`.

#### **4. Web Framework**
```python
Flask
├── Web server
├── Video streaming
├── REST API
└── Template rendering
```

**Port:** 5000 (default)

### Dependencies (versi yang terbukti bekerja di project ini)

```txt
tensorflow==2.18.0     # Keras 3.x otomatis ikut terpasang
opencv-python
dlib
flask
numpy<2.0              # WAJIB <2.0 agar kompatibel dengan dlib
scipy
```

### System Requirements

#### **Minimum:**
- CPU: Intel i3 / AMD Ryzen 3
- RAM: 4GB
- Webcam: 640x480 @ 15fps
- OS: Windows 10, Linux, macOS

#### **Recommended:**
- CPU: Intel i5 / AMD Ryzen 5 atau lebih tinggi
- RAM: 8GB+
- Webcam: 1280x720 @ 30fps
- OS: Windows 11, Ubuntu 20.04+

---

## 🎓 Kesimpulan

### Kelebihan Sistem

✅ **Real-time Performance:** 20-30 FPS
✅ **Multi-metric Detection:** EAR, MAR, PERCLOS, Blink, Head Pose
✅ **Web-based Interface:** Accessible via browser
✅ **Model Akurasi Tinggi:** Eye 99.54%, Mouth 89.77%
✅ **Comprehensive Logging:** Track semua events

### Limitasi & Future Work

⚠️ **Lighting Sensitivity:** Performance turun di low-light
⚠️ **Single Face:** Hanya detect 1 wajah
⚠️ **CPU-only:** Tidak menggunakan GPU

### Saran Improvement

1. **Ensemble Learning** → Combine multiple models
2. **Real-time Alert System** → Sound/notification
3. **Mobile Deployment** → TensorFlow Lite
4. **Cloud Integration** → Remote monitoring

---

## 📚 Referensi

1. **EfficientNet Paper:**
   Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.

2. **Drowsiness Detection:**
   Soukupova, T., & Cech, J. (2016). Real-Time Eye Blink Detection using Facial Landmarks.

3. **Dlib:**
   King, D. E. (2009). Dlib-ml: A Machine Learning Toolkit.

4. **PERCLOS:**
   Wierwille, W. W., et al. (1994). Research on Vehicle-Based Driver Status/Performance Monitoring.

---