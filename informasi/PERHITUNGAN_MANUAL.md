# 📐 PERHITUNGAN MANUAL - Sistem Deteksi Kantuk

## 📋 Daftar Isi
1. [EAR (Eye Aspect Ratio)](#1-ear-eye-aspect-ratio)
2. [MAR (Mouth Aspect Ratio)](#2-mar-mouth-aspect-ratio)
3. [PERCLOS (Percentage of Eye Closure)](#3-perclos-percentage-of-eye-closure)
4. [Blink Detection](#4-blink-detection)
5. [Yawn Detection](#5-yawn-detection)
6. [Head Pose Estimation](#6-head-pose-estimation)
7. [CNN Model (EfficientNet-B0)](#7-cnn-model-efficientnet-b0)

---

## 1. EAR (Eye Aspect Ratio)

### 📖 Definisi
EAR mengukur rasio keterbukaan mata dengan membandingkan jarak vertikal dan horizontal landmark mata.

### 🔢 Formula

```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 × ||p1 - p4||)
```

Dimana:
- `p1-p6` = 6 landmark mata (36-41 untuk mata kiri, 42-47 untuk mata kanan)
- `||a - b||` = Jarak Euclidean antara dua titik

### 📊 Landmark Mata (68-point facial landmarks)

```
Mata Kiri:  36, 37, 38, 39, 40, 41
Mata Kanan: 42, 43, 44, 45, 46, 47

Struktur:
    p2 (37)     p3 (38)
p1 (36) •----------• p4 (39)
    p6 (41)     p5 (40)
```

### 💻 Perhitungan Manual

**Contoh koordinat mata kiri:**
```
p1 (36) = (100, 150)  # Pojok kiri
p2 (37) = (110, 145)  # Atas kiri
p3 (38) = (120, 145)  # Atas kanan
p4 (39) = (130, 150)  # Pojok kanan
p5 (40) = (120, 155)  # Bawah kanan
p6 (41) = (110, 155)  # Bawah kiri
```

**Langkah 1: Hitung jarak vertikal**
```python
# Jarak vertikal 1: p2 ke p6
v1 = sqrt((110-110)² + (145-155)²)
   = sqrt(0 + 100)
   = sqrt(100)
   = 10.0

# Jarak vertikal 2: p3 ke p5
v2 = sqrt((120-120)² + (145-155)²)
   = sqrt(0 + 100)
   = sqrt(100)
   = 10.0
```

**Langkah 2: Hitung jarak horizontal**
```python
# Jarak horizontal: p1 ke p4
h = sqrt((100-130)² + (150-150)²)
  = sqrt(900 + 0)
  = sqrt(900)
  = 30.0
```

**Langkah 3: Hitung EAR**
```python
EAR = (v1 + v2) / (2 × h)
    = (10.0 + 10.0) / (2 × 30.0)
    = 20.0 / 60.0
    = 0.333
```

### 📏 Interpretasi Nilai EAR

| EAR Value | Status | Deskripsi |
|-----------|--------|-----------|
| > 0.25 | 👁️ Mata Terbuka | Normal |
| 0.20 - 0.25 | 👀 Setengah Tertutup | Mengantuk |
| < 0.20 | 😴 Mata Tertutup | Berkedip/Tidur |
| **Threshold: 0.23** | - | **Batas deteksi** |

### 🎯 Kode Implementasi (dari utils.py)

```python
def get_ear(landmarks):
    left_eye = landmarks[36:42]   # 6 points
    right_eye = landmarks[42:48]  # 6 points

    def eye_aspect_ratio(eye):
        # Jarak vertikal
        A = distance.euclidean(eye[1], eye[5])  # p2-p6
        B = distance.euclidean(eye[2], eye[4])  # p3-p5

        # Jarak horizontal
        C = distance.euclidean(eye[0], eye[3])  # p1-p4

        # Formula EAR
        ear = (A + B) / (2.0 * C)
        return ear

    # Rata-rata kedua mata
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    avg_ear = (left_ear + right_ear) / 2.0

    return avg_ear
```

---

## 2. MAR (Mouth Aspect Ratio)

### 📖 Definisi
MAR mengukur tingkat keterbukaan mulut dengan membandingkan jarak vertikal dan horizontal landmark mulut.

### 🔢 Formula

```
MAR = (||p62 - p68|| + ||p63 - p67|| + ||p64 - p66||) / (3 × ||p61 - p65||)
```

Dimana:
- Landmark mulut outer: 48-67 (20 points)
- Landmark mulut inner: 60-67 (8 points)

### 📊 Landmark Mulut (68-point facial landmarks)

```
Mulut Outer: 48-59 (12 points)
Mulut Inner: 60-67 (8 points)

      p62 (62)
         |
p61 ----•---- p65 (64)
         |
      p68 (66)
```

### 💻 Perhitungan Manual

**Contoh koordinat mulut:**
```
p61 (60) = (150, 200)  # Kiri
p62 (61) = (165, 195)  # Atas 1
p63 (62) = (180, 194)  # Atas 2
p64 (63) = (195, 195)  # Atas 3
p65 (64) = (210, 200)  # Kanan
p66 (65) = (195, 210)  # Bawah 1
p67 (66) = (180, 211)  # Bawah 2
p68 (67) = (165, 210)  # Bawah 3
```

**Langkah 1: Hitung 3 jarak vertikal**
```python
# Vertikal 1: p62 ke p68 (61 ke 67)
A = sqrt((165-165)² + (195-210)²)
  = sqrt(0 + 225)
  = 15.0

# Vertikal 2: p63 ke p67 (62 ke 66)
B = sqrt((180-180)² + (194-211)²)
  = sqrt(0 + 289)
  = 17.0

# Vertikal 3: p64 ke p66 (63 ke 65)
C = sqrt((195-195)² + (195-210)²)
  = sqrt(0 + 225)
  = 15.0
```

**Langkah 2: Hitung jarak horizontal**
```python
# Horizontal: p61 ke p65 (60 ke 64)
D = sqrt((150-210)² + (200-200)²)
  = sqrt(3600 + 0)
  = 60.0
```

**Langkah 3: Hitung MAR**
```python
MAR = (A + B + C) / (3 × D)
    = (15.0 + 17.0 + 15.0) / (3 × 60.0)
    = 47.0 / 180.0
    = 0.261
```

### 📏 Interpretasi Nilai MAR

| MAR Value | Status | Deskripsi |
|-----------|--------|-----------|
| < 0.4 | 😐 Mulut Tertutup | Normal |
| 0.4 - 0.55 | 😮 Mulut Terbuka | Berbicara |
| > 0.55 | 🥱 Mulut Sangat Terbuka | Menguap |
| **Threshold: 0.55** | - | **Batas deteksi menguap** |

### 🎯 Kode Implementasi

```python
def get_mar(landmarks):
    mouth = landmarks[48:68]  # 20 points outer mouth

    # 3 jarak vertikal
    A = distance.euclidean(mouth[13], mouth[19])  # 61-67
    B = distance.euclidean(mouth[14], mouth[18])  # 62-66
    C = distance.euclidean(mouth[15], mouth[17])  # 63-65

    # 1 jarak horizontal
    D = distance.euclidean(mouth[12], mouth[16])  # 60-64

    # Formula MAR
    mar = (A + B + C) / (3.0 * D)
    return mar
```

---

## 3. PERCLOS (Percentage of Eye Closure)

### 📖 Definisi
PERCLOS mengukur persentase waktu mata tertutup dalam periode tertentu (biasanya 60 detik).

### 🔢 Formula

```
PERCLOS = (Jumlah frame mata tertutup / Total frame) × 100%
```

### 💻 Perhitungan Manual

**Contoh:**
```
Window: 60 detik
FPS: 30 frame/detik
Total frames: 60 × 30 = 1800 frames

Frame dengan EAR < threshold (0.23): 270 frames
```

**Hitung PERCLOS:**
```python
PERCLOS = (270 / 1800) × 100%
        = 0.15 × 100%
        = 15%
```

### 📏 Interpretasi PERCLOS

| PERCLOS | Status | Deskripsi |
|---------|--------|-----------|
| < 12% | ✅ Normal | Terjaga baik |
| 12-15% | ⚠️ Mengantuk | Mulai lelah |
| 15-20% | 🚨 Sangat Mengantuk | Bahaya |
| > 20% | 💀 Kritis | Segera istirahat! |
| **Threshold: 15%** | - | **Batas deteksi** |

### 🎯 Kode Implementasi

```python
class PERCLOSCalculator:
    def __init__(self, window_seconds=60, ear_threshold=0.23):
        self.window_seconds = window_seconds
        self.ear_threshold = ear_threshold
        self.ear_history = deque(maxlen=1800)  # 30fps × 60s

    def update(self, ear):
        self.ear_history.append((time.time(), ear))

    def get_perclos(self):
        current_time = time.time()
        # Filter data dalam window
        recent = [(t, e) for t, e in self.ear_history
                  if current_time - t <= self.window_seconds]

        if len(recent) == 0:
            return 0.0

        # Hitung persentase mata tertutup
        closed_count = sum(1 for _, e in recent
                          if e < self.ear_threshold)
        perclos = (closed_count / len(recent)) * 100

        return perclos
```

---

## 4. Blink Detection

### 📖 Definisi
Deteksi kedipan mata dengan menghitung berapa kali EAR turun di bawah threshold kemudian naik kembali.

### 🔢 Algoritma

```
1. Jika EAR < threshold (0.23):
   - Counter++

2. Jika EAR >= threshold:
   - Jika counter >= min_frames (3):
     - Blink detected!
     - Total_blinks++
   - Reset counter = 0
```

### 💻 Perhitungan Manual

**Contoh sequence EAR:**
```
Frame  EAR    Status        Counter  Blinks
1      0.30   Open          0        0
2      0.28   Open          0        0
3      0.20   Closed        1        0
4      0.18   Closed        2        0
5      0.19   Closed        3        0  <- Min frames reached
6      0.25   Open          0        1  <- Blink detected!
7      0.29   Open          0        1
```

### 📊 Blink Rate Calculation

```python
Blinks per minute = (Total blinks / Time span) × 60

Contoh:
- Total blinks dalam 120 detik: 30 blinks
- Blink rate = (30 / 120) × 60 = 15 blinks/min
```

### 📏 Interpretasi Blink Rate

| Blink Rate | Status | Deskripsi |
|------------|--------|-----------|
| < 8/min | 😴 Terlalu Lambat | Mengantuk |
| 8-35/min | ✅ Normal | Sehat |
| > 35/min | 😰 Terlalu Cepat | Stress/Lelah |

### 🎯 Kode Implementasi

```python
class BlinkDetector:
    def __init__(self, ear_threshold=0.23, consec_frames=3):
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.counter = 0
        self.total_blinks = 0
        self.blink_times = deque(maxlen=100)

    def update(self, ear):
        if ear < self.ear_threshold:
            self.counter += 1
        else:
            if self.counter >= self.consec_frames:
                self.total_blinks += 1
                self.blink_times.append(time.time())
            self.counter = 0

    def get_blink_rate(self, window_seconds=60):
        current_time = time.time()
        recent_blinks = [t for t in self.blink_times
                        if current_time - t <= window_seconds]

        if len(recent_blinks) < 2:
            return 0.0

        time_span = current_time - recent_blinks[0]
        if time_span == 0:
            return 0.0

        blinks_per_minute = (len(recent_blinks) / time_span) * 60

        return blinks_per_minute
```

---

## 5. Yawn Detection

### 📖 Definisi
Deteksi menguap dengan menghitung durasi mulut terbuka lebar (MAR > threshold).

### 🔢 Algoritma

```
1. Jika MAR > threshold (0.55):
   - Mulai timer
   - Counter++

2. Jika MAR <= threshold:
   - Jika counter >= min_frames (8):
     - Jika duration > 1.5 detik:
       - Yawn detected!
       - Total_yawns++
   - Reset timer dan counter
```

### 💻 Perhitungan Manual

**Contoh sequence MAR:**
```
Frame  Time   MAR    Status          Duration  Yawns
1      0.0s   0.30   Normal          -         0
2      0.1s   0.35   Normal          -         0
3      0.2s   0.60   Yawning start   0.0s      0
4      0.3s   0.65   Yawning         0.1s      0
5      0.4s   0.70   Yawning         0.2s      0
...    ...    ...    ...             ...       ...
20     1.9s   0.68   Yawning         1.7s      0
21     2.0s   0.30   Normal          -         1  <- Yawn detected!
```

### 📏 Interpretasi Yawn

| Duration | Status | Deskripsi |
|----------|--------|-----------|
| < 1.5s | 😮 Bukan Menguap | Berbicara/Terkejut |
| 1.5-3s | 🥱 Menguap Normal | Lelah ringan |
| > 3s | 😴 Menguap Lama | Sangat mengantuk |
| **Threshold: 1.5s** | - | **Durasi minimum** |

### 🎯 Kode Implementasi

```python
class YawnTracker:
    def __init__(self, mar_threshold=0.55, min_duration_frames=8):
        self.mar_threshold = mar_threshold
        self.min_duration_frames = min_duration_frames
        self.yawn_counter = 0
        self.total_yawns = 0
        self.yawn_start_time = None
        self.yawn_durations = deque(maxlen=50)

    def update(self, mar):
        yawn_detected = False

        if mar > self.mar_threshold:
            if self.yawn_start_time is None:
                self.yawn_start_time = time.time()
            self.yawn_counter += 1
            current_duration = time.time() - self.yawn_start_time
        else:
            if self.yawn_counter >= self.min_duration_frames:
                duration = time.time() - self.yawn_start_time
                self.total_yawns += 1
                self.yawn_durations.append(duration)
                yawn_detected = True

            self.yawn_counter = 0
            self.yawn_start_time = None

        return yawn_detected
```

> Catatan: penanda "menguap terkonfirmasi" untuk keperluan alert di
> `realtime_detection.py` memakai ambang durasi terpisah
> (`MIN_YAWN_DURATION = 1.5` detik) yang dicek dari
> `current_yawn_duration`, bukan hanya dari `yawn_detected` di atas.

---

## 6. Head Pose Estimation

### 📖 Definisi
Estimasi orientasi kepala (pitch, yaw, roll) menggunakan solvePnP dari OpenCV.

### 🔢 Formula (Perspective-n-Point)

```
Mencocokkan 6 titik 3D model dengan 6 titik 2D dari gambar
untuk mendapatkan rotasi dan translasi kepala
```

### 📊 3D Model Points (Generic Face)

```python
model_points = [
    (0.0, 0.0, 0.0),           # Nose tip (30)
    (0.0, -330.0, -65.0),      # Chin (8)
    (-225.0, 170.0, -135.0),   # Left eye (36)
    (225.0, 170.0, -135.0),    # Right eye (45)
    (-150.0, -150.0, -125.0),  # Left mouth (48)
    (150.0, -150.0, -125.0)    # Right mouth (54)
]
```

### 💻 Perhitungan Manual (Simplified)

**Input: 2D image points dari landmarks**
```python
image_points = [
    (320, 240),  # Nose tip
    (320, 400),  # Chin
    (250, 220),  # Left eye
    (390, 220),  # Right eye
    (280, 380),  # Left mouth
    (360, 380)   # Right mouth
]
```

**Camera Matrix (640x480 image):**
```python
focal_length = 640
center = (320, 240)

camera_matrix = [
    [640,   0, 320],
    [  0, 640, 240],
    [  0,   0,   1]
]
```

**Solve PnP:** (OpenCV internal calculation)
```python
success, rotation_vec, translation_vec = cv2.solvePnP(
    model_points,
    image_points,
    camera_matrix,
    dist_coeffs=np.zeros((4,1))
)

# Konversi rotation vector ke rotation matrix
rotation_matrix, _ = cv2.Rodrigues(rotation_vec)

# Ekstrak Euler angles
pitch, yaw, roll = rotation_matrix_to_euler_angles(rotation_matrix)
```

### 📏 Interpretasi Head Pose

| Angle | Range | Deskripsi |
|-------|-------|-----------|
| **Pitch** | < -15° | 👇 Kepala menunduk (mengantuk) |
| | -15° to +15° | ✅ Normal |
| | > +15° | 👆 Kepala mendongak |
| **Yaw** | < -25° | 👈 Menoleh kiri |
| | -25° to +25° | ✅ Normal |
| | > +25° | 👉 Menoleh kanan |
| **Roll** | -15° to +15° | ✅ Normal |

### 🎯 Kode Implementasi

```python
def get_head_pose(landmarks, frame_shape):
    # 3D model points
    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)
    ], dtype=np.float64)

    # 2D image points
    image_points = np.array([
        landmarks[30],  # Nose
        landmarks[8],   # Chin
        landmarks[36],  # Left eye
        landmarks[45],  # Right eye
        landmarks[48],  # Left mouth
        landmarks[54]   # Right mouth
    ], dtype=np.float64)

    # Camera matrix
    size = frame_shape
    focal_length = size[1]
    center = (size[1]/2, size[0]/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4,1))

    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    # Get rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Decompose to get Euler angles
    pose_mat = cv2.hconcat((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]

    return {'pitch': pitch, 'yaw': yaw, 'roll': roll}
```

---

## 7. CNN Model (EfficientNet-B0)

### 📖 Arsitektur Model

```
Input: 224x224x3 RGB Image
    ↓
EfficientNet-B0 (pretrained ImageNet)
    ↓ (Global Average Pooling)
Feature Vector (1280 dimensions)
    ↓
Batch Normalization
    ↓
Dropout (0.4)
    ↓
Dense (128 neuron, relu)
    ↓
Dropout (0.3)
    ↓
Dense (1 neuron, sigmoid)
    ↓
Output: Probability [0, 1]
```

### 🔢 Forward Pass (Simplified)

**Input Image Preprocessing:**
```python
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. Extract eye/mouth region
eye_img = frame[y_min:y_max, x_min:x_max]

# 2. Resize to 224x224
eye_img = cv2.resize(eye_img, (224, 224))

# 3. Preprocessing khusus EfficientNet (BUKAN /255.0)
eye_img = eye_img.astype('float32')
eye_img = preprocess_input(eye_img)

# Shape: (224, 224, 3)
```

> ⚠️ Model ini **tidak** memakai normalisasi manual `/255.0` seperti versi
> lama. `preprocess_input` dari `tensorflow.keras.applications.efficientnet`
> melakukan scaling & centering yang sesuai dengan bobot pretrained
> ImageNet yang dipakai — memakai `/255.0` biasa akan membuat prediksi
> model menjadi tidak akurat / meleset jauh dari hasil training.

**Model Prediction:**
```python
# Add batch dimension
input_batch = np.expand_dims(eye_img, 0)  # Shape: (1, 224, 224, 3)

# Forward pass melalui EfficientNet-B0 + custom head
features = efficientnet_b0(input_batch)          # Shape: (1, 1280)
features = batch_norm(features)
features = dropout(features, rate=0.4)
features = dense_128_relu(features)               # Shape: (1, 128)
features = dropout(features, rate=0.3)
logits = dense_1_sigmoid(features)                 # Shape: (1, 1)

# Output
probability = logits[0][0]  # Float [0, 1]
```

### 💻 Sigmoid Function

```python
def sigmoid(x):
    return 1 / (1 + exp(-x))

# Contoh:
# x = 2.0  →  sigmoid(2.0) = 0.880
# x = 0.0  →  sigmoid(0.0) = 0.500
# x = -2.0 →  sigmoid(-2.0) = 0.119
```

### 📊 Interpretasi Output

**Eye Model** (sesuai `EYE_CLOSED_THRESHOLD` di `realtime_detection.py`):
```
Probability <= 0.50:  Mata terbuka ✅
Probability >  0.50:  Mata tertutup 😴
```

**Mouth Model** (sesuai `YAWN_THRESHOLD` / `YAWN_HIGH_CONFIDENCE`):
```
Probability <= 0.55:                      Tidak menguap ✅
Probability >  0.55 (+ MAR > 0.55):       Kemungkinan menguap 🥱
Probability >  0.65:                      Menguap (confidence tinggi) 🥱
```

### 🎯 Model Accuracy

```
Eye Model:   99.54% accuracy
Mouth Model: 89.77% accuracy
```

> Kedua model ini adalah hasil training ulang dengan arsitektur EfficientNet-B0
> custom (224x224, head GAP→BatchNorm→Dropout→Dense128→Dropout→Dense1),
> menggantikan model bawaan project sebelumnya yang akurasinya jauh lebih
> rendah (Eye 72.48%, Mouth 58.26%).

### 📈 Smoothing Predictions

```python
# Gunakan moving average untuk stabilitas
predictions = deque(maxlen=3)  # Last 3 predictions

predictions.append(0.45)
predictions.append(0.52)
predictions.append(0.60)

# Average
smoothed = mean(predictions)  # = 0.523

# Decision (contoh untuk eye model)
if smoothed > 0.50:
    status = "CLOSED"
else:
    status = "OPEN"
```

---

## 📊 Kombinasi Semua Metrik

### Decision Tree Logic

```
┌─────────────────────────────┐
│   Frame Input               │
└──────────┬──────────────────┘
           │
           ├─→ Extract Landmarks (dlib)
           │   ↓
           ├─→ Calculate EAR
           │   ├─→ Update Blink Detector
           │   ├─→ Update PERCLOS
           │   └─→ Update Eye Closure Tracker
           │
           ├─→ Calculate MAR
           │   └─→ Update Yawn Tracker
           │
           ├─→ Calculate Head Pose
           │   ├─→ Check Pitch (head down?)
           │   └─→ Check Yaw (head turned?)
           │
           ├─→ CNN Prediction (Eye, 224x224)
           │   └─→ Smooth with moving average
           │
           ├─→ CNN Prediction (Mouth, 224x224)
           │   └─→ Smooth with moving average
           │
           └─→ Combine All Metrics
               ↓
           ┌───────────────────────┐
           │  DROWSINESS STATUS    │
           │  • NORMAL             │
           │  • DROWSY             │
           │  • WARNING            │
           │  • CRITICAL           │
           └───────────────────────┘
```

### Status Decision Logic (sesuai `realtime_detection.py`)

```python
status = "NORMAL"

# Eye closure duration (prioritas tertinggi)
if eye_closure_duration >= 2.0:
    status = "CRITICAL"
elif eye_closure_duration >= 1.0:
    status = "WARNING"
elif eye_closed_prob is not None and eye_closed_prob > 0.50:
    status = "WARNING (model)"
elif avg_ear is not None and avg_ear < 0.23:
    status = "INFO (EAR rendah)"

# Yawn
if current_yawn_duration > 1.5:
    if status == "NORMAL":
        status = "DROWSY"

# Head pose
if head_pose and head_pose['pitch'] < -15:
    if status == "NORMAL":
        status = "DROWSY"

# PERCLOS (alert tambahan, tidak override status utama)
if perclos > 15.0 * 1.5:
    # alert 'danger'
    ...
elif perclos > 15.0:
    # alert 'warning'
    ...
```

---

## 📝 Contoh Lengkap Frame-by-Frame

**Scenario: Pengemudi mulai mengantuk**

```
Frame 1-100: Normal
- EAR: 0.28-0.32 (Normal)
- MAR: 0.25-0.35 (Normal)
- Pitch: 0° to 5° (Normal)
- Eye probability: 0.10-0.30 (Open, confidence tinggi)
- Blink rate: 15/min (Normal)
→ STATUS: NORMAL ✅

Frame 101-200: Mulai mengantuk
- EAR: 0.24-0.28 (Turun)
- MAR: 0.30-0.40 (Normal)
- Pitch: -5° to 0° (Mulai menunduk)
- Eye probability: 0.30-0.50 (Borderline)
- Blink rate: 10/min (Turun)
→ STATUS: NORMAL ⚠️

Frame 201-300: Mengantuk
- EAR: 0.20-0.24 (Rendah)
- MAR: 0.60-0.70 (Menguap!)
- Pitch: -10° to -5° (Menunduk)
- Eye probability: 0.50-0.65 (Closed)
- Blink rate: 8/min (Lambat)
- Yawn detected: 1 (2.5 detik)
→ STATUS: DROWSY 😴

Frame 301-400: Bahaya!
- EAR: 0.15-0.20 (Sangat rendah)
- MAR: 0.30-0.40 (Normal)
- Pitch: -18° to -10° (Sangat menunduk)
- Eye probability: 0.70-0.90 (Very closed, confidence tinggi)
- Eye closure: 2.5 detik!
- PERCLOS: 18%
→ STATUS: CRITICAL 🚨
```

---

## 🔬 Validasi dan Akurasi

### Testing Scenarios

1. **Normal Driving:**
   - EAR: 0.25-0.32
   - Blink rate: 12-20/min
   - Expected: NORMAL

2. **Speaking/Singing:**
   - MAR: 0.40-0.60 (High but not yawning)
   - Duration: < 1 second bursts
   - Expected: Should NOT trigger yawn

3. **Looking Around:**
   - Yaw: ±30° (turning head)
   - EAR: Normal
   - Expected: INFO alert only

4. **Actual Drowsiness:**
   - Multiple indicators together
   - Sustained over time
   - Expected: DROWSY/CRITICAL

---

## 💡 Tips Optimasi

1. **Tuning Thresholds:**
   ```python
   # Adjust per individual
   EAR_THRESHOLD = 0.23  # Lower jika mata lebih kecil
   MAR_THRESHOLD = 0.55  # Adjust per wajah
   ```

2. **Smoothing:**
   ```python
   # Gunakan moving average
   predictions = deque(maxlen=3-5)
   ```

3. **Multi-modal:**
   ```python
   # Kombinasi beberapa metrik
   if (ear < threshold) and (eye_prob > threshold):
       confidence = "HIGH"
   ```

4. **Adaptive Thresholds:**
   ```python
   # Kalibrasi di awal
   baseline_ear = mean(first_100_frames)
   threshold = baseline_ear * 0.85
   ```

---

## 📚 Referensi

1. **EAR Paper:**
   - Soukupová, T., & Čech, J. (2016). Real-time eye blink detection using facial landmarks.

2. **PERCLOS:**
   - Dinges, D. F., & Grace, R. (1998). PERCLOS: A valid psychophysiological measure of alertness.

3. **EfficientNet:**
   - Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks.

4. **Head Pose:**
   - Murphy-Chutorian, E., & Trivedi, M. M. (2009). Head pose estimation in computer vision.

---

**File ini menjelaskan semua perhitungan manual yang digunakan dalam sistem deteksi kantuk!** 📐✨