import cv2
import numpy as np
import dlib
import os 
from collections import deque
from scipy.spatial import distance
import time

# ============================================================
# ✅ PATCHED: import preprocess_input khusus EfficientNet,
# dipakai buat ganti normalisasi /255.0 yang lama
# ============================================================
from tensorflow.keras.applications.efficientnet import preprocess_input

# ============================================================================
# DLIB FACE DETECTOR & PREDICTOR
# ============================================================================

print("📦 Loading dlib models...")
try:
    detector = dlib.get_frontal_face_detector()
    # ✅ PATCHED: path absolut relatif ke lokasi utils.py, bukan relatif
    # ke folder tempat kamu jalanin command python (biar nggak error
    # kalau dijalanin dari folder induk kayak `python test/realtime_detection.py`)
    _UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
    predictor_path = os.path.join(_UTILS_DIR, "shape_predictor_68_face_landmarks.dat")
    predictor = dlib.shape_predictor(predictor_path)
    print("✅ Dlib models loaded")
except Exception as e:
    print(f"❌ Error loading dlib:  {e}")
    print("   Download from:  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    raise

# ============================================================================
# FACIAL LANDMARKS
# ============================================================================

def get_facial_landmarks(frame):
    """
    Get 68 facial landmarks from frame
    Returns: numpy array of shape (68, 2) or None
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)   # ⬅️ TAMBAHKAN INI
    faces = detector(gray, 0)
    
    if len(faces) == 0:
        return None
    
    # Get largest face
    face = max(faces, key=lambda rect: rect.width() * rect.height())
    shape = predictor(gray, face)
    
    landmarks = np.array([[p.x, p.y] for p in shape.parts()])
    return landmarks

# ============================================================================
# EYE ASPECT RATIO (EAR)
# ============================================================================

def get_ear(landmarks):
    """
    Calculate Eye Aspect Ratio
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    if landmarks is None:
        return None
    
    # Left eye:   36-41
    # Right eye: 42-47
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    
    def eye_aspect_ratio(eye):
        # Vertical distances
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        # Horizontal distance
        C = distance.euclidean(eye[0], eye[3])
        
        ear = (A + B) / (2.0 * C)
        return ear
    
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    
    # Average of both eyes
    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear

# ============================================================================
# MOUTH ASPECT RATIO (MAR)
# ============================================================================

def get_mar(landmarks):
    """
    Calculate Mouth Aspect Ratio
    MAR = (||p62-p68|| + ||p63-p67|| + ||p64-p66||) / (2 * ||p61-p65||)
    """
    if landmarks is None: 
        return None
    
    # Mouth landmarks: 60-67 (inner mouth)
    # But we use outer mouth:  48-67
    mouth = landmarks[48:68]
    
    # Vertical distances (3 measurements)
    A = distance.euclidean(mouth[13], mouth[19])  # 61-67
    B = distance. euclidean(mouth[14], mouth[18])  # 62-66
    C = distance.euclidean(mouth[15], mouth[17])  # 63-65
    
    # Horizontal distance
    D = distance.euclidean(mouth[12], mouth[16])  # 60-64
    
    mar = (A + B + C) / (3.0 * D)
    return mar

# ============================================================================
# HEAD POSE ESTIMATION
# ============================================================================

def get_head_pose(landmarks, frame_shape):
    """
    Estimate head pose (pitch, yaw, roll)
    Returns: dict with pitch, yaw, roll in degrees
    """
    if landmarks is None:
        return None
    
    # 3D model points (generic face model)
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip (30)
        (0.0, -330.0, -65.0),        # Chin (8)
        (-225.0, 170.0, -135.0),     # Left eye left corner (36)
        (225.0, 170.0, -135.0),      # Right eye right corner (45)
        (-150.0, -150.0, -125.0),    # Left mouth corner (48)
        (150.0, -150.0, -125.0)      # Right mouth corner (54)
    ], dtype=np.float64)
    
    # 2D image points from landmarks
    image_points = np. array([
        landmarks[30],  # Nose tip
        landmarks[8],   # Chin
        landmarks[36],  # Left eye left corner
        landmarks[45],  # Right eye right corner
        landmarks[48],  # Left mouth corner
        landmarks[54]   # Right mouth corner
    ], dtype=np.float64)
    
    # Camera internals
    size = frame_shape
    focal_length = size[1]
    center = (size[1] / 2, size[0] / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    
    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
    
    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success:
        return None
    
    # Convert rotation vector to rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Get angles
    pose_mat = cv2.hconcat((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    
    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]
    
    return {
        'pitch': pitch,
        'yaw': yaw,
        'roll': roll,
        'rotation_vector': rotation_vector,
        'translation_vector': translation_vector
    }

# ============================================================================
# BLINK DETECTOR
# ============================================================================

class BlinkDetector:
    """Detects and counts blinks"""
    
    def __init__(self, ear_threshold=0.23, consec_frames=3):
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        
        self.counter = 0
        self.total_blinks = 0
        self. blink_times = deque(maxlen=100)
    
    def update(self, ear):
        """Update with new EAR value"""
        if ear < self.ear_threshold:
            self.counter += 1
        else:
            if self.counter >= self.consec_frames:
                self.total_blinks += 1
                self.blink_times.append(time. time())
            self.counter = 0
    
    def get_blink_rate(self, window_seconds=60):
        """Get blinks per minute"""
        if len(self. blink_times) < 2:
            return 0.0
        
        current_time = time.time()
        recent_blinks = [t for t in self.blink_times if current_time - t <= window_seconds]
        
        if len(recent_blinks) < 2:
            return 0.0
        
        time_span = current_time - recent_blinks[0]
        if time_span == 0:
            return 0.0
        
        blinks_per_minute = (len(recent_blinks) / time_span) * 60
        return blinks_per_minute
    
    def reset(self):
        """Reset counters"""
        self.counter = 0
        self.total_blinks = 0
        self.blink_times.clear()

# ============================================================================
# PERCLOS CALCULATOR
# ============================================================================

class PERCLOSCalculator: 
    """Calculate PERCLOS (Percentage of Eye Closure)"""
    
    def __init__(self, window_seconds=60, ear_threshold=0.23):
        self.window_seconds = window_seconds
        self.ear_threshold = ear_threshold
        
        self.ear_history = deque(maxlen=1800)  # 30fps * 60s
    
    def update(self, ear):
        """Update with new EAR value"""
        self.ear_history.append((time.time(), ear))
    
    def get_perclos(self):
        """Calculate PERCLOS percentage"""
        if len(self. ear_history) < 10:
            return 0.0
        
        current_time = time.time()
        recent = [(t, e) for t, e in self.ear_history 
                  if current_time - t <= self.window_seconds]
        
        if len(recent) == 0:
            return 0.0
        
        closed_count = sum(1 for _, e in recent if e < self.ear_threshold)
        perclos = (closed_count / len(recent)) * 100
        
        return perclos
    
    def reset(self):
        """Reset history"""
        self.ear_history. clear()

# ============================================================================
# YAWN TRACKER
# ============================================================================

class YawnTracker:
    """Track yawns and durations"""
    
    def __init__(self, mar_threshold=0.55, min_duration_frames=8):
        self.mar_threshold = mar_threshold
        self. min_duration_frames = min_duration_frames
        
        self.yawn_counter = 0
        self.total_yawns = 0
        self.yawn_start_time = None
        self. yawn_durations = deque(maxlen=50)
        self.current_yawn_duration = 0.0
    
    def update(self, mar):
        """Update with new MAR value"""
        yawn_detected = False
        
        if mar > self.mar_threshold:
            if self.yawn_start_time is None:
                self.yawn_start_time = time. time()
            
            self.yawn_counter += 1
            self.current_yawn_duration = time.time() - self.yawn_start_time
        else:
            if self.yawn_counter >= self.min_duration_frames:
                self.total_yawns += 1
                if self.yawn_start_time: 
                    duration = time.time() - self.yawn_start_time
                    self.yawn_durations.append(duration)
                yawn_detected = True
            
            self.yawn_counter = 0
            self.yawn_start_time = None
            self.current_yawn_duration = 0.0
        
        return yawn_detected
    
    def get_current_yawn_duration(self):
        """Get current yawn duration"""
        return self.current_yawn_duration
    
    def get_avg_yawn_duration(self):
        """Get average yawn duration"""
        if len(self. yawn_durations) == 0:
            return 0.0
        return np.mean(self.yawn_durations)
    
    def reset(self):
        """Reset counters"""
        self.yawn_counter = 0
        self.total_yawns = 0
        self.yawn_start_time = None
        self. yawn_durations.clear()
        self.current_yawn_duration = 0.0

# ============================================================================
# EYE CLOSURE TRACKER
# ============================================================================

class EyeClosureTracker: 
    """Track eye closure durations"""
    
    def __init__(self, ear_threshold=0.23):
        self.ear_threshold = ear_threshold
        
        self. closure_start_time = None
        self. current_closure_duration = 0.0
        self.closure_durations = deque(maxlen=50)
    
    def update(self, ear):
        """Update with new EAR value"""
        if ear < self.ear_threshold:
            if self.closure_start_time is None:
                self.closure_start_time = time.time()
            
            self.current_closure_duration = time.time() - self.closure_start_time
        else:
            if self.closure_start_time is not None:
                duration = time.time() - self.closure_start_time
                if duration > 0.3:  # Only record closures > 0.3s
                    self.closure_durations.append(duration)
            
            self.closure_start_time = None
            self.current_closure_duration = 0.0
        
        return self. current_closure_duration
    
    def get_avg_closure_duration(self):
        """Get average closure duration"""
        if len(self.closure_durations) == 0:
            return 0.0
        return np.mean(self.closure_durations)
    
    def reset(self):
        """Reset tracker"""
        self.closure_start_time = None
        self. current_closure_duration = 0.0
        self.closure_durations.clear()

# ============================================================================
# IMAGE PREPROCESSING
# ✅ PATCHED: target_size diganti 224x224 (sesuai input EfficientNetB0
# kamu), dan normalisasi diganti pakai preprocess_input khusus
# EfficientNet (bukan /255.0 sederhana lagi)
# ============================================================================

def preprocess_eye_image(frame, landmarks, target_size=(224, 224)):
    """Extract and preprocess eye region"""
    if landmarks is None:
        return None
    
    try:
        # Get eye landmarks
        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]
        
        # Combine both eyes
        eye_points = np.concatenate([left_eye, right_eye])
        
        # Get bounding box with padding
        x_min = int(np.min(eye_points[:, 0]))
        x_max = int(np.max(eye_points[:, 0]))
        y_min = int(np.min(eye_points[:, 1]))
        y_max = int(np.max(eye_points[:, 1]))
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_min = max(0, y_min - padding)
        y_max = min(frame.shape[0], y_max + padding)
        
        # Crop and resize
        eye_img = frame[y_min:y_max, x_min:x_max]
        eye_img = cv2.resize(eye_img, target_size)

        # ✅ PATCHED: pakai preprocess_input EfficientNet, bukan /255.0
        eye_img = eye_img.astype('float32')
        eye_img = preprocess_input(eye_img)
        
        return eye_img
    except: 
        return None

def preprocess_mouth_image(frame, landmarks, target_size=(224, 224)):
    """Extract and preprocess mouth region"""
    if landmarks is None:
        return None
    
    try:
        # Get mouth landmarks (48-67)
        mouth_points = landmarks[48:68]
        
        # Get bounding box with padding
        x_min = int(np.min(mouth_points[:, 0]))
        x_max = int(np.max(mouth_points[:, 0]))
        y_min = int(np.min(mouth_points[:, 1]))
        y_max = int(np.max(mouth_points[:, 1]))
        
        # Add padding
        padding = 15
        x_min = max(0, x_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_min = max(0, y_min - padding)
        y_max = min(frame.shape[0], y_max + padding)
        
        # Crop and resize
        mouth_img = frame[y_min:y_max, x_min:x_max]
        mouth_img = cv2.resize(mouth_img, target_size)

        # ✅ PATCHED: pakai preprocess_input EfficientNet, bukan /255.0
        mouth_img = mouth_img.astype('float32')
        mouth_img = preprocess_input(mouth_img)
        
        return mouth_img
    except:
        return None

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def draw_enhanced_landmarks(frame, landmarks, eye_closed=False, mouth_open=False):
    """Draw enhanced facial landmarks"""
    if landmarks is None:
        return
    
    # Eyes (36-47)
    eye_color = (0, 0, 255) if eye_closed else (0, 255, 0)
    for i in range(36, 48):
        cv2.circle(frame, tuple(landmarks[i]), 2, eye_color, -1)
    
    # Mouth (48-67)
    mouth_color = (0, 165, 255) if mouth_open else (255, 255, 0)
    for i in range(48, 68):
        cv2.circle(frame, tuple(landmarks[i]), 2, mouth_color, -1)
    
    # Nose (27-35) - white
    for i in range(27, 36):
        cv2.circle(frame, tuple(landmarks[i]), 1, (255, 255, 255), -1)

def draw_head_pose_arrow(frame, landmarks, head_pose):
    """Draw head pose direction arrow"""
    if landmarks is None or head_pose is None:
        return
    
    # Get nose tip
    nose_tip = tuple(landmarks[30])
    
    # Draw rotation vector as arrow
    rotation_vector = head_pose['rotation_vector']
    
    # Convert to direction
    arrow_length = 100
    endpoint = (
        int(nose_tip[0] + arrow_length * np.sin(rotation_vector[1])),
        int(nose_tip[1] - arrow_length * np.sin(rotation_vector[0]))
    )
    
    # Draw arrow
    cv2.arrowedLine(frame, nose_tip, endpoint, (255, 0, 255), 2, tipLength=0.3)

def draw_status_bar(frame, status, color):
    """Draw status bar at top"""
    h, w = frame.shape[:2]
    
    # Background
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
    
    # Status text
    cv2.putText(frame, f"STATUS: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

def draw_side_panel(frame, metrics, position='right'):
    """Draw side panel with metrics"""
    h, w = frame.shape[:2]
    panel_width = 220
    
    if position == 'right':
        x_start = w - panel_width
    else:
        x_start = 0
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start, 60), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Draw metrics
    y = 90
    for key, value in metrics.items():
        text = f"{key}: {value}"
        cv2.putText(frame, text, (x_start + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25

def draw_persistent_alerts(frame, alerts):
    """Draw persistent alert messages"""
    if not alerts:
        return
    
    h, w = frame.shape[:2]
    y_start = 80
    
    for message, severity in alerts[: 5]:  # Max 5 alerts
        if severity == 'danger':
            color = (0, 0, 255)
            bg_color = (0, 0, 128)
        elif severity == 'warning':
            color = (0, 255, 255)
            bg_color = (0, 128, 128)
        else:  # info
            color = (255, 255, 255)
            bg_color = (64, 64, 64)
        
        # Background
        (text_w, text_h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (10, y_start - 20), (20 + text_w, y_start + 5), bg_color, -1)
        
        # Text
        cv2.putText(frame, message, (15, y_start),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        y_start += 35

print("✅ Utils loaded successfully")