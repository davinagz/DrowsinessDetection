# 🌐 Cara Menjalankan Web UI (Flask)

## 📦 Requirements

`app.py` memakai `eye_model` dan `mouth_model` yang di-load dari
`realtime_detection.py`, jadi pastikan dependency dan model sudah beres
mengikuti panduan di `CARA_MENJALANKAN.md` terlebih dulu (TensorFlow ≥ 2.18,
`numpy<2`, model `.keras` di `models/final/`).

```powershell
pip install flask
```

## 🚀 Menjalankan Web Application

### 1. Dari Terminal
```powershell
cd "C:\Users\Davina Gizkatri\Downloads\Program_Kelompok_Drowsiness Detection EfficientNet-B0"
python test/app.py
```

### 2. Buka Browser
Setelah server berjalan, buka browser dan akses:
```
http://localhost:5000
```

Atau dari perangkat lain di jaringan yang sama:
```
http://<IP-komputer-anda>:5000
```

## 📱 Fitur Web UI

### Tampilan Utama
- **Video Stream Real-time** - Deteksi langsung dari webcam
- **Status Badge** - Menampilkan status (NORMAL/DROWSY/WARNING/CRITICAL)
- **Metrics Panel** - EAR, MAR, PERCLOS, Blink Rate, FPS
- **Statistics** - Total kedipan dan menguap
- **Reset Button** - Reset counter statistik

### Status Colors
- 🟢 **NORMAL** - Hijau (tidak ada kantuk)
- 🟡 **DROWSY** - Kuning (mengantuk)
- 🟠 **WARNING** - Oranye (peringatan, mata tertutup > 1 detik)
- 🔴 **CRITICAL** - Merah (bahaya!, mata tertutup > 2 detik)
- ⚪ **NO FACE** - Abu-abu (wajah tidak terdeteksi)

## ⚙️ Konfigurasi

### Mengubah Port
Edit di `app.py` (bagian bawah file):
```python
app.run(host='0.0.0.0', port=5000, debug=False)
# Ubah port=5000 ke port lain jika diperlukan
```

### Mengubah Kamera
Edit `CAMERA_INDEX` di class `Config` pada `realtime_detection.py`
(dipakai bersama oleh `app.py`):
```python
CAMERA_INDEX = 0  # Ubah ke 1, 2, dst
```

## 🔧 Troubleshooting

### Port sudah digunakan
```
Error: Address already in use
```
**Solusi:** Ubah port atau matikan aplikasi yang menggunakan port 5000

### Server gagal start / error saat import model
Karena `app.py` melakukan `from realtime_detection import ... eye_model, mouth_model`,
error loading model (misalnya path salah atau versi Keras tidak cocok) akan
langsung muncul saat `app.py` dijalankan juga. Cek dulu apakah
`python test/realtime_detection.py` bisa jalan normal sebelum menjalankan
`app.py` — lihat troubleshooting lengkap di `CARA_MENJALANKAN.md`.

### Video tidak muncul
**Solusi:**
1. Cek koneksi kamera
2. Refresh browser (F5)
3. Cek console browser (F12) untuk error

### FPS rendah
**Solusi:**
- Kurangi resolusi kamera di `config.py`
- Tingkatkan `SKIP_MODEL_FRAMES` di `Config`
- Gunakan browser modern (Chrome/Edge)

### Tidak bisa diakses dari perangkat lain
**Solusi:**
1. Cek firewall Windows
2. Pastikan `host='0.0.0.0'` di `app.run()`
3. Pastikan di jaringan yang sama

## 🛑 Menghentikan Server

Tekan `Ctrl+C` di terminal

## 📊 API Endpoints

### GET /
Halaman utama

### GET /video_feed
Stream video (MJPEG)

### GET /stats
JSON dengan statistik real-time:
```json
{
  "status": "NORMAL",
  "ear": "0.250",
  "mar": "0.180",
  "perclos": "5.2%",
  "blink_rate": "15.5/min",
  "total_blinks": 23,
  "total_yawns": 2,
  "fps": 28
}
```

### POST /reset
Reset statistik

## 💡 Tips

1. **Gunakan Chrome/Edge** - Performa lebih baik
2. **Full Screen** - Tekan F11 untuk fullscreen
3. **Multiple Devices** - Bisa diakses dari HP/tablet di jaringan yang sama
4. **Monitoring** - Cocok untuk monitoring dari jarak jauh

## 🔒 Keamanan (Opsional)

Untuk produksi, tambahkan autentikasi:

```python
from flask_httpauth import HTTPBasicAuth

auth = HTTPBasicAuth()

users = {
    "admin": "password123"
}

@auth.verify_password
def verify_password(username, password):
    if username in users and users[username] == password:
        return username

@app.route('/')
@auth.login_required
def index():
    return render_template('index.html')
```

Install: `pip install Flask-HTTPAuth`

## 📱 Akses dari HP/Tablet

1. Pastikan HP dan komputer di WiFi yang sama
2. Cari IP komputer:
   ```powershell
   ipconfig
   ```
   Cari "IPv4 Address" (contoh: 192.168.1.100)
3. Buka browser di HP: `http://192.168.1.100:5000`

## ✅ Selesai!

Web UI siap digunakan untuk monitoring deteksi kantuk secara real-time! 🎉