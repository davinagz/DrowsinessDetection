"""
Flask Web App - Real-time Drowsiness Detection
Menampilkan video stream dengan deteksi kantuk di browser
"""

from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import time
from datetime import datetime
import threading
import os
import sys

# Setup paths
TESTING_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTING_DIR)

import warnings
warnings.filterwarnings('ignore')

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import detector
from realtime_detection import OptimizedDetector, Config, eye_model, mouth_model

app = Flask(__name__)

# Global variables
detector = None
camera = None
current_stats = {
    'status': 'NORMAL',
    'ear': 0.0,
    'mar': 0.0,
    'perclos': 0.0,
    'blink_rate': 0.0,
    'total_blinks': 0,
    'total_yawns': 0,
    'fps': 0
}
is_running = False
lock = threading.Lock()

def initialize_system():
    """Initialize detector and camera"""
    global detector, camera, is_running
    
    cfg = Config()
    detector = OptimizedDetector(eye_model, mouth_model, cfg)
    
    # Open camera
    camera = cv2.VideoCapture(cfg.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(cfg.CAMERA_INDEX)
    
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, cfg.CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    is_running = True
    print("✅ System initialized")

def generate_frames():
    """Generator function untuk video streaming"""
    global current_stats, is_running
    
    fps_start = time.time()
    fps_counter = 0
    fps = 0
    
    while is_running:
        success, frame = camera.read()
        if not success:
            break
        
        # Detect
        result, frame_display = detector.detect(frame)
        
        # Update stats
        with lock:
            current_stats['status'] = result['status']
            metrics = result['metrics']
            current_stats['ear'] = metrics.get('EAR', 'N/A')
            current_stats['mar'] = metrics.get('MAR', 'N/A')
            current_stats['perclos'] = metrics.get('PERCLOS', '0%')
            current_stats['blink_rate'] = metrics.get('Blink', '0/min')
            current_stats['total_blinks'] = detector.blink_detector.total_blinks
            current_stats['total_yawns'] = detector.yawn_tracker.total_yawns
            current_stats['fps'] = fps
        
        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_start >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()
        
        # Add FPS to frame
        cv2.putText(frame_display, f"FPS: {fps}", 
                   (frame_display.shape[1] - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame_display)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    """Halaman utama"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Route untuk video streaming"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    """API endpoint untuk statistik real-time"""
    with lock:
        return jsonify(current_stats)

@app.route('/reset', methods=['POST'])
def reset():
    """Reset detector statistics"""
    detector.blink_detector.reset()
    detector.perclos_calc.reset()
    detector.yawn_tracker.reset()
    detector.eye_closure_tracker.reset()
    detector.active_alerts.clear()
    return jsonify({'status': 'success', 'message': 'Statistics reset'})

def cleanup():
    """Cleanup resources"""
    global is_running, camera
    is_running = False
    if camera is not None:
        camera.release()
    if detector is not None:
        detector.cleanup()
    print("✅ Cleanup complete")

if __name__ == '__main__':
    try:
        print("\n" + "="*70)
        print("🌐 DROWSINESS DETECTION - WEB APPLICATION")
        print("="*70)
        print("📦 Loading models...")
        
        initialize_system()
        
        print("\n" + "="*70)
        print("🚀 Server starting...")
        print("📱 Open browser: http://localhost:5000")
        print("⌨️  Press Ctrl+C to stop")
        print("="*70 + "\n")
        
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    
    except KeyboardInterrupt:
        print("\n\n⏸️  Stopping server...")
    
    finally:
        cleanup()
