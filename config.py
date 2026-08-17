import os

# Folder project otomatis mengikuti lokasi file config.py.
# Jadi project tetap jalan walaupun folder dipindahkan ke lokasi lain.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory paths
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
FINAL_MODEL_DIR = os.path.join(MODELS_DIR, "final")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")

# Buat folder jika belum ada
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Path file model .keras
EYE_MODEL_WEIGHTS = os.path.join(
    FINAL_MODEL_DIR, "best_eye_model_final.keras"
)
MOUTH_MODEL_WEIGHTS = os.path.join(
    FINAL_MODEL_DIR, "best_mouth_model_final.keras"
)

# Akurasi model hasil training/evaluasi kamu
EYE_MODEL_ACCURACY = 99.54
MOUTH_MODEL_ACCURACY = 89.77

print("✅ Config loaded")
print(f"   Project dir: {PROJECT_DIR}")
print(f"   Models dir:  {FINAL_MODEL_DIR}")
print(f"   Eye model:   {EYE_MODEL_WEIGHTS}")
print(f"   Mouth model: {MOUTH_MODEL_WEIGHTS}")
print(f"   Eye accuracy:   {EYE_MODEL_ACCURACY:.2f}%")
print(f"   Mouth accuracy: {MOUTH_MODEL_ACCURACY:.2f}%")