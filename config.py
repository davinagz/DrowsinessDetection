import os

# Get project root directory
TESTING_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.dirname(TESTING_DIR)

# Directory paths
MODELS_DIR = os.path.join(MAIN_DIR, 'models')
FINAL_MODEL_DIR = os.path.join(MODELS_DIR, 'final')
DATASET_DIR = os.path.join(MAIN_DIR, 'dataset')
LOGS_DIR = os.path.join(MAIN_DIR, 'logs')

# Create directories if not exist
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ============================================================
# ✅ PATCHED: Model paths -> pakai file .keras hasil training
# EfficientNetB0 (bukan .h5 weights-only lagi).
# Taruh best_eye_model_final.keras & best_mouth_model_final.keras
# di folder models/final/ (atau sesuaikan path di bawah kalau
# kamu taruh di lokasi lain).
# ============================================================
EYE_MODEL_WEIGHTS = os.path.join(FINAL_MODEL_DIR, 'best_eye_model_final.keras')
MOUTH_MODEL_WEIGHTS = os.path.join(FINAL_MODEL_DIR, 'best_mouth_model_final.keras')

# ============================================================
# ✅ PATCHED: Akurasi model diperbarui sesuai hasil training kamu
# yang sebenarnya (bukan 72.48% / 58.26% dari model lama proyek ini)
# ============================================================
EYE_MODEL_ACCURACY = 99.54
MOUTH_MODEL_ACCURACY = 89.77

print(f"✅ Config loaded")
print(f"   Models dir: {FINAL_MODEL_DIR}")
print(f"   Eye model accuracy: {EYE_MODEL_ACCURACY:.2f}%")
print(f"   Mouth model accuracy: {MOUTH_MODEL_ACCURACY:.2f}%")