"""
Real-time Drowsiness Detection System - OPTIMIZED VERSION
Fixed architecture + Adjusted thresholds + Better confidence handling

✅ PATCHED: Sekarang pakai model EfficientNetB0 custom (224x224, head
GAP->BatchNorm->Dropout->Dense128->Dropout->Dense1) hasil training
sendiri, di-load langsung via tf.keras.models.load_model() dari file
.keras (bukan load_weights ke arsitektur manual 64x64 yang lama).
"""

import sys
import os

# Setup paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import time
from collections import deque
from datetime import datetime
import threading
from queue import Queue
import logging

# TensorFlow
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

# Import utils
print("📦 Loading optimized utilities...")
from utils import (
    get_facial_landmarks,
    get_ear,
    get_mar,
    get_head_pose,
    BlinkDetector,
    PERCLOSCalculator,
    YawnTracker,
    EyeClosureTracker,
    draw_enhanced_landmarks,
    draw_head_pose_arrow,
    draw_status_bar,
    draw_side_panel,
    draw_persistent_alerts,
    preprocess_eye_image,
    preprocess_mouth_image
)
import config

print("✅ Optimized utilities loaded!\n")

# ============================================================================
# SETUP LOGGING
# ============================================================================

LOG_DIR = os.path.join(config.LOGS_DIR, 'realtime')
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            os.path.join(LOG_DIR, f'detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# ============================================================================
# OPTIMIZED CONFIGURATION
# ============================================================================

class Config:
    """Optimized configuration with adjusted thresholds"""
    
    # Model paths
    EYE_MODEL = config.EYE_MODEL_WEIGHTS
    MOUTH_MODEL = config.MOUTH_MODEL_WEIGHTS
    
    # Model accuracies (from training)
    EYE_MODEL_ACC = config.EYE_MODEL_ACCURACY
    MOUTH_MODEL_ACC = config.MOUTH_MODEL_ACCURACY
    
    # ✅ Eye thresholds (model sekarang 99.5% akurat, bukan 72% lagi)
    EAR_THRESHOLD = 0.23
    EAR_CONSEC_FRAMES = 3
    
    # ✅ Mouth thresholds (model sekarang 89.8% akurat, bukan 58% lagi)
    MAR_THRESHOLD = 0.55
    MIN_YAWN_DURATION = 1.5
    YAWN_THRESHOLD = 0.55        # bisa diturunin dikit karena model lebih akurat
    YAWN_HIGH_CONFIDENCE = 0.65  # bisa diturunin dikit karena model lebih akurat
    
    # PERCLOS
    PERCLOS_THRESHOLD = 15.0
    PERCLOS_WINDOW = 60
    
    # Blink rate
    BLINK_RATE_LOW = 8
    BLINK_RATE_HIGH = 35
    BLINK_RATE_WINDOW = 60
    
    # Head pose
    HEAD_PITCH_THRESHOLD = 15
    HEAD_YAW_THRESHOLD = 25
    
    # ✅ Eye closure thresholds (bisa lebih longgar karena model lebih akurat)
    EYE_CLOSED_THRESHOLD = 0.50
    EYE_CLOSURE_WARNING = 1.0
    EYE_CLOSURE_DANGER = 2.0
    
    # Camera
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 800
    CAMERA_HEIGHT = 600
    CAMERA_FPS = 30
    
    # Performance
    SKIP_MODEL_FRAMES = 3
    USE_THREADING = True
    TARGET_FPS = 25
    MIN_SKIP_FRAMES = 2
    MAX_SKIP_FRAMES = 5
    
    # Display
    SHOW_LANDMARKS = True
    SHOW_SIDE_PANEL = True
    SHOW_FPS = True
    SHOW_HEAD_POSE = True
    SHOW_MODEL_INFO = True

# ============================================================================
# ✅ PATCHED: LOAD MODEL - langsung load_model(), nggak rebuild arsitektur
# manual lagi. Fungsi build_efficientnet_model() yang lama DIHAPUS karena
# udah nggak relevan (arsitektur & input size beda dari model kamu).
# ============================================================================

def load_full_model(model_path, model_name):
    """Load the complete .keras model (architecture + weights)."""
    print(f"\n📦 Loading {model_name}...")
    print(f"   Path: {model_path}")

    if not os.path.isfile(model_path):
        print(f"❌ {model_name} file NOT FOUND!")
        print(f"   Expected: {model_path}")
        logger.error(f"Model file not found: {model_path}")
        return None

    file_size = os.path.getsize(model_path) / (1024 * 1024)
    logger.info(f"Loading {model_name} ({file_size:.2f} MB)...")

    try:
        # compile=False karena model hanya dipakai untuk inference/realtime.
        # Ini juga menghindari masalah saat optimizer/loss dari training
        # tidak cocok dengan versi TensorFlow/Keras di environment sekarang.
        model = tf.keras.models.load_model(model_path, compile=False)

        print(f"✅ {model_name} loaded successfully!")
        print(f"   Input shape : {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        logger.info(f"{model_name} loaded successfully!")
        return model

    except Exception as e:
        print(f"❌ ERROR loading {model_name}!")
        print(f"   {type(e).__name__}: {e}")
        logger.exception(f"Error loading {model_name}")
        return None

print("=" * 70)
print("OPTIMIZED DROWSINESS DETECTION SYSTEM")
print("=" * 70)

eye_model = load_full_model(Config.EYE_MODEL, "Eye Model")
mouth_model = load_full_model(Config.MOUTH_MODEL, "Mouth Model")

if eye_model is None or mouth_model is None:
    print("❌ Failed to load models.  Exiting...")
    print("   Pastikan best_eye_model_final.keras dan")
    print("   best_mouth_model_final.keras ada di path yang benar")
    print("   (cek config.py -> FINAL_MODEL_DIR)")
    sys.exit(1)

print("=" * 70)

# ============================================================================
# OPTIMIZED DETECTOR
# ============================================================================

class OptimizedDetector:
    """
    Optimized detector with: 
    - Model EfficientNetB0 custom (224x224) hasil training sendiri
    - Adjusted thresholds
    - Better confidence handling
    - Adaptive performance
    """
    
    def __init__(self, eye_model, mouth_model, cfg):
        self.eye_model = eye_model
        self.mouth_model = mouth_model
        self.cfg = cfg
        
        # Trackers
        self.blink_detector = BlinkDetector(
            ear_threshold=cfg.EAR_THRESHOLD,
            consec_frames=cfg.EAR_CONSEC_FRAMES
        )
        self.perclos_calc = PERCLOSCalculator(
            window_seconds=cfg.PERCLOS_WINDOW,
            ear_threshold=cfg.EAR_THRESHOLD
        )
        self.yawn_tracker = YawnTracker(
            mar_threshold=cfg.MAR_THRESHOLD,
            min_duration_frames=8
        )
        self.eye_closure_tracker = EyeClosureTracker(
            ear_threshold=cfg.EAR_THRESHOLD
        )
        
        # Smoothing
        self.eye_predictions = deque(maxlen=3)
        self.mouth_predictions = deque(maxlen=3)
        self.ear_history = deque(maxlen=5)
        self.mar_history = deque(maxlen=5)
        
        # Cached predictions
        self.cached_eye_prob = None
        self.cached_yawn_prob = None
        self.model_frame_counter = 0
        
        # Adaptive performance
        self.adaptive_skip = cfg.SKIP_MODEL_FRAMES
        self.fps_history = deque(maxlen=30)
        
        # Statistics
        self.frame_count = 0
        self.drowsy_count = 0
        self.danger_count = 0
        self.start_time = time.time()
        
        # Persistent alerts
        self.active_alerts = {}
        
        # Threading
        self.prediction_queue = Queue(maxsize=2) if cfg.USE_THREADING else None
        self.prediction_thread = None
        if cfg.USE_THREADING: 
            self.start_prediction_thread()
        
        logger.info("Detector initialized with optimized configuration")
    
    def start_prediction_thread(self):
        """Start background thread for predictions"""
        def worker():
            while True:
                item = self.prediction_queue.get()
                if item is None: 
                    break
                
                eye_img, mouth_img = item
                
                eye_prob = None
                yawn_prob = None
                
                if eye_img is not None:
                    try:
                        eye_prob = self.eye_model.predict(
                            np.expand_dims(eye_img, 0),
                            verbose=0
                        )[0][0]
                    except Exception as e:
                        logger.error(f"Eye prediction error: {e}")
                
                if mouth_img is not None:
                    try:
                        yawn_prob = self.mouth_model.predict(
                            np.expand_dims(mouth_img, 0),
                            verbose=0
                        )[0][0]
                    except Exception as e:
                        logger.error(f"Mouth prediction error: {e}")
                
                if eye_prob is not None: 
                    self.eye_predictions.append(eye_prob)
                    self.cached_eye_prob = np.mean(self.eye_predictions)
                
                if yawn_prob is not None:
                    self.mouth_predictions.append(yawn_prob)
                    self.cached_yawn_prob = np.mean(self.mouth_predictions)
                
                self.prediction_queue.task_done()
        
        self.prediction_thread = threading.Thread(target=worker, daemon=True)
        self.prediction_thread.start()
        logger.info("Prediction thread started")
    
    def detect(self, frame):
        """Optimized detection with better logic"""
        self.frame_count += 1
        self.model_frame_counter += 1
        
        result = {
            'status': 'NORMAL',
            'status_color': (0, 255, 0),
            'metrics': {},
            'head_pose': None,
            'eye_closed': False,
            'mouth_open': False
        }
        
        # Get landmarks
        landmarks = get_facial_landmarks(frame)
        
        if landmarks is None:
            result['status'] = 'NO FACE'
            result['status_color'] = (0, 255, 255)
            self.active_alerts.clear()
            return result, frame
        
        # ====================================================================
        # CALCULATE METRICS
        # ====================================================================
        
        ear = get_ear(landmarks)
        if ear is not None:
            self.ear_history.append(ear)
            self.blink_detector.update(ear)
            self.perclos_calc.update(ear)
            eye_closure_duration = self.eye_closure_tracker.update(ear)
        else:
            eye_closure_duration = 0.0
        
        avg_ear = np.mean(self.ear_history) if self.ear_history else None
        
        mar = get_mar(landmarks)
        if mar is not None: 
            self.mar_history.append(mar)
            yawn_detected = self.yawn_tracker.update(mar)
        else:
            yawn_detected = False
        
        avg_mar = np.mean(self.mar_history) if self.mar_history else None
        
        blink_rate = self.blink_detector.get_blink_rate(self.cfg.BLINK_RATE_WINDOW)
        perclos = self.perclos_calc.get_perclos()
        head_pose = get_head_pose(landmarks, frame.shape)
        result['head_pose'] = head_pose
        
        current_yawn_duration = self.yawn_tracker. get_current_yawn_duration()
        
        # ====================================================================
        # ADAPTIVE FRAME SKIPPING
        # ====================================================================
        
        if len(self.fps_history) >= 10:
            avg_fps = np.mean(self.fps_history)
            
            if avg_fps < self.cfg.TARGET_FPS - 5:  # Too slow
                self.adaptive_skip = min(self.adaptive_skip + 1, self.cfg.MAX_SKIP_FRAMES)
            elif avg_fps > self.cfg.TARGET_FPS + 5:  # Can do more work
                self.adaptive_skip = max(self.adaptive_skip - 1, self.cfg.MIN_SKIP_FRAMES)
        
        # ====================================================================
        # MODEL PREDICTIONS
        # ====================================================================
        
        if self.model_frame_counter >= self.adaptive_skip:
            self.model_frame_counter = 0
            
            eye_img = preprocess_eye_image(frame, landmarks)
            mouth_img = preprocess_mouth_image(frame, landmarks)
            
            if self.cfg.USE_THREADING and self.prediction_queue is not None:
                if not self.prediction_queue.full():
                    try:
                        self.prediction_queue.put_nowait((eye_img, mouth_img))
                    except: 
                        pass
            else:
                if eye_img is not None:
                    pred = self.eye_model.predict(np.expand_dims(eye_img, 0), verbose=0)[0][0]
                    self.eye_predictions.append(pred)
                    self.cached_eye_prob = np.mean(self.eye_predictions)
                
                if mouth_img is not None:
                    pred = self.mouth_model.predict(np.expand_dims(mouth_img, 0), verbose=0)[0][0]
                    self.mouth_predictions.append(pred)
                    self.cached_yawn_prob = np.mean(self.mouth_predictions)
        
        eye_closed_prob = self.cached_eye_prob
        yawn_prob = self.cached_yawn_prob
        
        # ====================================================================
        # PERSISTENT ALERTS - OPTIMIZED LOGIC
        # ====================================================================
        
        new_active_alerts = {}
        
        # ✅ Eye closure
        if eye_closure_duration >= self.cfg.EYE_CLOSURE_DANGER:
            alert_id = 'eye_closure_danger'
            message = f"!!  BAHAYA!  MATA TERTUTUP {eye_closure_duration:.1f}s ! !"
            new_active_alerts[alert_id] = (message, 'danger')
            result['status'] = 'CRITICAL'
            result['status_color'] = (0, 0, 255)
            result['eye_closed'] = True
            self.danger_count += 1
            logger.warning(f"CRITICAL: Eye closure {eye_closure_duration:.1f}s")
            
        elif eye_closure_duration >= self.cfg.EYE_CLOSURE_WARNING:
            alert_id = 'eye_closure_warning'
            message = f"!  PERINGATAN!  Mata Tertutup {eye_closure_duration:.1f}s"
            new_active_alerts[alert_id] = (message, 'warning')
            result['status'] = 'WARNING'
            result['status_color'] = (0, 255, 255)
            result['eye_closed'] = True
            self.drowsy_count += 1
            
        elif eye_closed_prob is not None and eye_closed_prob > self.cfg.EYE_CLOSED_THRESHOLD:
            confidence = "High" if eye_closed_prob > 0.7 else "Medium"
            alert_id = 'eye_model_closed'
            message = f"!  Mata Tertutup ({eye_closed_prob*100:.0f}% - {confidence})"
            new_active_alerts[alert_id] = (message, 'warning')
            result['eye_closed'] = True
            
        elif avg_ear is not None and avg_ear < self.cfg.EAR_THRESHOLD:
            alert_id = 'ear_low'
            message = f"!  EAR Rendah:  {avg_ear:.3f}"
            new_active_alerts[alert_id] = (message, 'info')
            result['eye_closed'] = True
        
        # ✅ Yawn
        if current_yawn_duration > self.cfg.MIN_YAWN_DURATION: 
            alert_id = 'yawn_prolonged'
            message = f"! MENGUAP LAMA {current_yawn_duration:.1f}s !"
            new_active_alerts[alert_id] = (message, 'warning')
            result['mouth_open'] = True
            logger.info(f"Prolonged yawn:  {current_yawn_duration:.1f}s")
            
            if result['status'] == 'NORMAL':
                result['status'] = 'DROWSY'
                result['status_color'] = (0, 200, 255)
            
        elif current_yawn_duration > 0.5:
            alert_id = 'yawn_active'
            message = f"Sedang Menguap {current_yawn_duration:.1f}s"
            new_active_alerts[alert_id] = (message, 'info')
            result['mouth_open'] = True
            
        elif yawn_prob is not None: 
            if yawn_prob > self.cfg.YAWN_HIGH_CONFIDENCE:
                alert_id = 'yawn_model_high'
                message = f"Menguap Terdeteksi ({yawn_prob*100:.0f}% - High Conf)"
                new_active_alerts[alert_id] = (message, 'info')
                result['mouth_open'] = True
            elif yawn_prob > self.cfg.YAWN_THRESHOLD and avg_mar is not None and avg_mar > self.cfg.MAR_THRESHOLD:
                alert_id = 'yawn_model_confirmed'
                message = f"Menguap Mungkin ({yawn_prob*100:.0f}% + MAR)"
                new_active_alerts[alert_id] = (message, 'info')
                result['mouth_open'] = True
        
        # Head pose
        if head_pose: 
            if head_pose['pitch'] < -self.cfg.HEAD_PITCH_THRESHOLD: 
                alert_id = 'head_down'
                message = f"!  KEPALA MENUNDUK ({head_pose['pitch']:.1f} deg)"
                new_active_alerts[alert_id] = (message, 'warning')
                
                if result['status'] == 'NORMAL':
                    result['status'] = 'DROWSY'
                    result['status_color'] = (0, 200, 255)
            
            if abs(head_pose['yaw']) > self.cfg.HEAD_YAW_THRESHOLD: 
                direction = "Kiri" if head_pose['yaw'] < 0 else "Kanan"
                alert_id = f'head_{direction. lower()}'
                message = f"Kepala Menoleh {direction} ({abs(head_pose['yaw']):.1f} deg)"
                new_active_alerts[alert_id] = (message, 'info')
        
        # PERCLOS
        if perclos > self.cfg.PERCLOS_THRESHOLD * 1.5:
            alert_id = 'perclos_high'
            message = f"!!  PERCLOS Sangat Tinggi {perclos:.1f}% ! !"
            new_active_alerts[alert_id] = (message, 'danger')
        elif perclos > self.cfg.PERCLOS_THRESHOLD:
            alert_id = 'perclos_warning'
            message = f"!  PERCLOS Tinggi {perclos:.1f}%"
            new_active_alerts[alert_id] = (message, 'warning')
        
        # Blink rate
        if blink_rate < self.cfg.BLINK_RATE_LOW and self.blink_detector.total_blinks > 5:
            alert_id = 'blink_low'
            message = f"Kedipan Lambat ({blink_rate:.1f}/min)"
            new_active_alerts[alert_id] = (message, 'info')
        elif blink_rate > self.cfg.BLINK_RATE_HIGH: 
            alert_id = 'blink_high'
            message = f"Kedipan Cepat ({blink_rate:.1f}/min)"
            new_active_alerts[alert_id] = (message, 'info')
        
        self.active_alerts = new_active_alerts
        
        # ====================================================================
        # METRICS
        # ====================================================================
        
        result['metrics'] = {
            'Status': result['status'],
            'EAR': f"{avg_ear:.3f}" if avg_ear else "N/A",
            'MAR': f"{avg_mar:.3f}" if avg_mar else "N/A",
            'Eye':  f"{eye_closure_duration:.1f}s" if eye_closure_duration > 0 else "Open",
            'Yawn': f"{current_yawn_duration:.1f}s" if current_yawn_duration > 0 else "None",
            'Blink': f"{blink_rate:.1f}/min",
            'PERCLOS': f"{perclos:.1f}%",
            'Blinks': f"{self.blink_detector.total_blinks}",
            'Yawns': f"{self.yawn_tracker.total_yawns}",
            'Alerts': f"{len(self.active_alerts)}"
        }
        
        if head_pose:
            result['metrics']['Pitch'] = f"{head_pose['pitch']:.1f}°"
            result['metrics']['Yaw'] = f"{head_pose['yaw']:.1f}°"
        
        # ====================================================================
        # VISUALIZATION
        # ====================================================================
        
        frame_display = frame.copy()
        
        draw_status_bar(frame_display, result['status'], result['status_color'])
        
        if self.cfg.SHOW_LANDMARKS:
            draw_enhanced_landmarks(
                frame_display,
                landmarks,
                eye_closed=result['eye_closed'],
                mouth_open=result['mouth_open']
            )
        
        if self.cfg.SHOW_HEAD_POSE and head_pose:
            draw_head_pose_arrow(frame_display, landmarks, head_pose)
        
        if self.cfg.SHOW_SIDE_PANEL:
            draw_side_panel(frame_display, result['metrics'], position='right')
        
        if self.cfg.SHOW_MODEL_INFO:
            self.draw_model_info(frame_display)
        
        if self.active_alerts:
            alerts_list = list(self.active_alerts.values())
            draw_persistent_alerts(frame_display, alerts_list)
        
        return result, frame_display
    
    def draw_model_info(self, frame):
        """Display model accuracy info"""
        y_start = frame.shape[0] - 80
        x = 20
        
        # Background
        cv2.rectangle(frame, (x-5, y_start-25), (x+180, y_start+35), (0, 0, 0), -1)
        
        cv2.putText(frame, "Model Accuracy:", (x, y_start),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Eye model
        color_eye = (0, 255, 0) if self.cfg.EYE_MODEL_ACC > 70 else (0, 255, 255)
        cv2.putText(frame, f"Eye:  {self.cfg.EYE_MODEL_ACC:.1f}%", (x, y_start + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_eye, 1)
        
        # Mouth model
        color_mouth = (0, 255, 0) if self.cfg.MOUTH_MODEL_ACC > 70 else (0, 0, 255)
        cv2.putText(frame, f"Mouth: {self.cfg.MOUTH_MODEL_ACC:.1f}%", (x, y_start + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_mouth, 1)
        
        if self.cfg.MOUTH_MODEL_ACC < 60:
            cv2.putText(frame, "(Low confidence)", (x, y_start + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 165, 255), 1)
    
    def cleanup(self):
        """Cleanup resources"""
        if self.cfg.USE_THREADING and self.prediction_queue is not None:
            try:
                while not self.prediction_queue.empty():
                    self.prediction_queue.get_nowait()
                    self.prediction_queue.task_done()
                self.prediction_queue.put_nowait(None)
            except Exception:
                pass
            if self.prediction_thread is not None:
                self.prediction_thread.join(timeout=2)
        logger.info("Detector cleanup complete")
    
    def get_stats(self):
        """Get statistics"""
        runtime = time.time() - self.start_time
        
        if self.frame_count == 0:
            return {}
        
        return {
            'runtime': runtime,
            'total_frames': self.frame_count,
            'drowsy_frames': self.drowsy_count,
            'danger_frames': self.danger_count,
            'drowsy_percentage': (self.drowsy_count / self.frame_count) * 100,
            'danger_percentage': (self.danger_count / self.frame_count) * 100,
            'total_blinks': self.blink_detector.total_blinks,
            'total_yawns': self.yawn_tracker.total_yawns,
            'avg_blink_rate': self.blink_detector.get_blink_rate(),
            'avg_yawn_duration': self.yawn_tracker.get_avg_yawn_duration(),
            'avg_closure_duration': self.eye_closure_tracker.get_avg_closure_duration(),
            'avg_fps': self.frame_count / runtime if runtime > 0 else 0
        }

# ============================================================================
# MAIN LOOP
# ============================================================================

def main():
    """Main loop"""
    
    cfg = Config()
    
    print("\n" + "=" * 70)
    print("OPTIMIZED DROWSINESS DETECTION SYSTEM")
    print("=" * 70)
    print("Optimizations:")
    print("  ✓ Model EfficientNetB0 custom (224x224) hasil training sendiri")
    print("  ✓ Adjusted thresholds for model accuracy")
    print("  ✓ Better confidence handling for mouth model")
    print("  ✓ Adaptive frame skipping for performance")
    print("  ✓ Logging for important events")
    print(f"  ✓ Eye model:   {cfg.EYE_MODEL_ACC:.1f}% accurate")
    print(f"  ✓ Mouth model:  {cfg.MOUTH_MODEL_ACC:.1f}% accurate")
    print("=" * 70)
    
    # Initialize detector
    detector = OptimizedDetector(eye_model, mouth_model, cfg)
    
    # Open camera
    print(f"\n📹 Opening camera...")
    cap = cv2.VideoCapture(cfg.CAMERA_INDEX, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
    
    if not cap.isOpened():
        logger.error("Camera failed to open")
        return
    
    # Optimize camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, cfg.CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    logger.info("Camera opened successfully")
    
    print("\n" + "=" * 70)
    print("CONTROLS:  'q'-Quit | 'l'-Landmarks | 'p'-Panel | 'h'-HeadPose")
    print("          'r'-Reset | 's'-Screenshot | 'm'-ModelInfo")
    print("=" * 70)
    print("\n🚀 Starting optimized detection.. .\n")
    
    # FPS counter
    fps_start = time.time()
    fps_counter = 0
    fps = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # Detect
            result, frame_display = detector.detect(frame)
            
            # FPS
            if cfg.SHOW_FPS: 
                fps_counter += 1
                if time.time() - fps_start >= 1.0:
                    fps = fps_counter
                    detector.fps_history.append(fps)
                    fps_counter = 0
                    fps_start = time.time()
                
                # FPS display
                fps_color = (0, 255, 0) if fps >= cfg.TARGET_FPS else (0, 255, 255)
                cv2.putText(frame_display, f"FPS: {fps} (Skip: {detector.adaptive_skip})",
                           (frame_display.shape[1] - 200, frame_display.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)
            
            # Show
            cv2.imshow('Optimized Drowsiness Detection', frame_display)
            
            # Keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                logger.info("User requested quit")
                break
            elif key == ord('l'):
                cfg.SHOW_LANDMARKS = not cfg.SHOW_LANDMARKS
            elif key == ord('p'):
                cfg.SHOW_SIDE_PANEL = not cfg.SHOW_SIDE_PANEL
            elif key == ord('h'):
                cfg.SHOW_HEAD_POSE = not cfg.SHOW_HEAD_POSE
            elif key == ord('m'):
                cfg.SHOW_MODEL_INFO = not cfg.SHOW_MODEL_INFO
            elif key == ord('r'):
                detector.blink_detector.reset()
                detector.perclos_calc.reset()
                detector.yawn_tracker.reset()
                detector.eye_closure_tracker.reset()
                detector.active_alerts.clear()
                logger.info("Detector reset")
            elif key == ord('s'):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"drowsy_{timestamp}.png"
                cv2.imwrite(filename, frame_display)
                logger.info(f"Screenshot saved:  {filename}")
                print(f"📸 Screenshot saved: {filename}")
    
    except KeyboardInterrupt: 
        logger.info("Interrupted by user")
    
    finally:
        # Cleanup
        detector.cleanup()
        
        print("\n" + "=" * 70)
        print("SESSION STATISTICS")
        print("=" * 70)
        
        stats = detector.get_stats()
        print(f"Runtime:                {stats.get('runtime', 0):.2f}s")
        print(f"Total Frames:         {stats.get('total_frames', 0):,}")
        print(f"Drowsy Frames:        {stats.get('drowsy_frames', 0):,} ({stats.get('drowsy_percentage', 0):.2f}%)")
        print(f"Danger Frames:        {stats.get('danger_frames', 0):,} ({stats.get('danger_percentage', 0):.2f}%)")
        print(f"Total Blinks:         {stats.get('total_blinks', 0)}")
        print(f"Total Yawns:          {stats.get('total_yawns', 0)}")
        print(f"Avg Blink Rate:       {stats.get('avg_blink_rate', 0):.1f}/min")
        print(f"Avg Yawn Duration:    {stats.get('avg_yawn_duration', 0):.2f}s")
        print(f"Avg Closure:           {stats.get('avg_closure_duration', 0):.2f}s")
        print(f"Avg FPS:               {stats.get('avg_fps', 0):.2f}")
        
        logger.info("Session ended")
        logger.info(f"Statistics:  {stats}")
        
        print("\n✅ System shutdown complete")
        print("=" * 70)
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()