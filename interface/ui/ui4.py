import cv2
import sys
import os
import numpy as np
import time
from datetime import datetime
from collections import deque
import threading
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from model.model import ViolenceModel
import pygame
import simpleaudio as sa
import winsound
from queue import Queue
from PyQt6.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QTextEdit, 
    QHBoxLayout, QMainWindow, QDialog
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt
from twilio.rest import Client

# Initialize pygame mixer
pygame.mixer.init()

# Configuration
TWILIO_ACCOUNT_SID = "Your Twilio SID"
TWILIO_AUTH_TOKEN = "Your Twilio Auth Token"
TWILIO_PHONE_NUMBER = "Your Twilio Phone Number"
EMERGENCY_NUMBERS = ["Your Emergency Number"]
STYLESHEET_PATH = r"C:\Users\basil\OneDrive\Desktop\basil\real-time-violence-detection\interface\ui\style.qss"

class VideoCapture:
    def __init__(self, target_fps=30):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Error opening webcam")
        self.target_fps = target_fps
        self.frame_interval = max(1, int(30 / target_fps))  # Ensure at least 1
        self.buffer = deque(maxlen=64)
        self.buffer_cv = threading.Condition()
        self.stop_flag = threading.Event()
        self.capture_thread = None
        self.frame_counter = 0

    def isOpened(self):
        return self.cap.isOpened()

    def capture(self):
        while not self.stop_flag.is_set() and self.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.frame_counter += 1
                if self.frame_counter % self.frame_interval == 0:
                    with self.buffer_cv:
                        self.buffer.append(frame)
                        self.buffer_cv.notify_all()
            else:
                break
        self.cap.release()

    def read_clip(self, clip_size):
        clip = []
        with self.buffer_cv:
            while len(self.buffer) < clip_size and not self.stop_flag.is_set():
                self.buffer_cv.wait(timeout=0.1)
            clip.extend(list(self.buffer)[-clip_size:])
        return clip[-clip_size:] if len(clip) >= clip_size else clip

    def start(self):
        self.capture_thread = threading.Thread(target=self.capture, daemon=True)
        self.capture_thread.start()

    def stop(self):
        self.stop_flag.set()
        if self.capture_thread:
            self.capture_thread.join()

class LogWindow(QDialog):
    def __init__(self, logs):
        super().__init__()
        self.setWindowTitle("Detection Logs")
        self.setMinimumSize(600, 400)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlainText("\n".join(logs))
        
        layout = QVBoxLayout()
        layout.addWidget(self.log_text)
        self.setLayout(layout)

class ViolenceDetectionUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.logs = []
        self.last_call_time = 0
        self.audio_alert_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "alert.mp3")
        )
        self._ensure_audio_file()
        
        self.setup_ui()
        self.setup_video_processing()
        self.load_stylesheet(STYLESHEET_PATH)
        
        try:
            self.twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        except:
            self.twilio_client = None
            self.logs.append("Twilio initialization failed")

    def _ensure_audio_file(self):
        """Convert MP3 to WAV if needed"""
        if not os.path.exists(self.audio_alert_path):
            mp3_path = self.audio_alert_path.replace('.wav', '.mp3')
            if os.path.exists(mp3_path):
                try:
                    from pydub import AudioSegment
                    sound = AudioSegment.from_mp3(mp3_path)
                    sound.export(self.audio_alert_path, format="wav")
                except ImportError:
                    print("Install pydub for MP3 support: pip install pydub")
                except Exception as e:
                    print(f"Audio conversion failed: {e}")

    def setup_ui(self):
        self.setWindowTitle("Violence Detection System")
        self.setGeometry(100, 100, 800, 600)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout()
        central_widget.setLayout(layout)
        
        # Video display
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("Press Start to begin detection")
        layout.addWidget(self.video_label)
        
        # Control buttons
        button_layout = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.log_button = QPushButton("Show Logs")
        self.stop_button.setEnabled(False)
        
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.log_button)
        layout.addLayout(button_layout)
        
        # Status bar
        self.status_label = QLabel("Status: Idle")
        layout.addWidget(self.status_label)
        
        # Connect signals
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)
        self.log_button.clicked.connect(self.show_logs)

    def setup_video_processing(self):
        self.video_capture = VideoCapture(target_fps=30)
        self.violence_model = ViolenceModel(clip_size=16, memory=3, threshold=40)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        self.detection_thread = None
        self.detection_result = None
        self.detection_lock = threading.Lock()
        self.save_queue = Queue()
        self.save_thread = threading.Thread(target=self.save_frames_worker, daemon=True)
        self.audio_alert_playing = False

    def load_stylesheet(self, path):
        try:
            with open(path) as f:
                self.setStyleSheet(f.read())
        except Exception as e:
            print(f"Error loading stylesheet: {e}")

    def start_detection(self):
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Starting...")
        
        self.video_capture.start()
        self.save_thread.start()
        self.timer.start(30)  # ~33ms = ~30fps
        
        self.detection_thread = threading.Thread(target=self.detection_worker, daemon=True)
        self.detection_thread.start()

    def stop_detection(self):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Status: Stopped")
        
        self.video_capture.stop()
        self.timer.stop()
        self.save_queue.put((None, None))  # Signal worker to exit

    def detection_worker(self):
        while self.video_capture.isOpened():
            clip = self.video_capture.read_clip(clip_size=16)
            if not clip:
                continue
                
            prediction = self.violence_model.classify(clip)
            
            with self.detection_lock:
                self.detection_result = prediction
            
            if prediction and prediction['label'].lower() == 'violence':
                self.handle_violence_detection(prediction)

    def handle_violence_detection(self, prediction):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"{timestamp}: Violence Detected ({prediction['score']:.2f}%)"
        self.logs.append(log_entry)
        
        # Save frames
        self.save_queue.put((self.video_capture.buffer, timestamp))
        
        # Play alert
        self.play_audio_alert()
        
        # Emergency call (rate limited)
        current_time = time.time()
        if current_time - self.last_call_time > 300 and self.twilio_client:  # 5 min cooldown
            self.last_call_time = current_time
            threading.Thread(target=self.make_emergency_call, daemon=True).start()

    def play_audio_alert(self):
        """Robust audio playback with multiple fallbacks"""
        if not os.path.exists(self.audio_alert_path):
            print(f"Audio file not found: {self.audio_alert_path}")
            return
            
        try:
            # Try simpleaudio first
            wave_obj = sa.WaveObject.from_wave_file(self.audio_alert_path)
            play_obj = wave_obj.play()
            play_obj.wait_done()
        except:
            try:
                # Fallback to pygame
                pygame.mixer.music.load(self.audio_alert_path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
            except:
                try:
                    # Final fallback to winsound
                    winsound.PlaySound(self.audio_alert_path, winsound.SND_FILENAME)
                except Exception as e:
                    print(f"All audio playback methods failed: {e}")

    def make_emergency_call(self):
        try:
            for number in EMERGENCY_NUMBERS:
                call = self.twilio_client.calls.create(
                    url="http://demo.twilio.com/docs/voice.xml",
                    to=number,
                    from_=TWILIO_PHONE_NUMBER
                )
                self.logs.append(f"Emergency call initiated to {number}")
        except Exception as e:
            self.logs.append(f"Emergency call failed: {e}")

    def save_frames_worker(self):
        while True:
            clip, timestamp = self.save_queue.get()
            if clip is None:  # Exit signal
                break
                
            output_dir = "saved_frames"
            os.makedirs(output_dir, exist_ok=True)
            
            for i, frame in enumerate(clip[-16:]):  # Save last 16 frames
                if frame is not None:
                    filename = f"{timestamp}_frame_{i}.jpg"
                    cv2.imwrite(os.path.join(output_dir, filename), frame)

    def show_logs(self):
        log_window = LogWindow(self.logs)
        log_window.exec()

    def update_frame(self):
        if not self.video_capture.isOpened():
            self.stop_detection()
            return
            
        with self.video_capture.buffer_cv:
            if not self.video_capture.buffer:
                return
                
            frame = self.video_capture.buffer[-1].copy()
            
            # Add prediction overlay if available
            with self.detection_lock:
                if self.detection_result:
                    frame = self._annotate_frame(frame, self.detection_result)
            
            # Convert to QImage
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Display
            self.video_label.setPixmap(QPixmap.fromImage(q_img).scaled(
                self.video_label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))

    def _annotate_frame(self, frame, prediction):
        """Add prediction information to the frame"""
        height, width = frame.shape[:2]
        
        if prediction['label'].lower() == 'violence':
            # Red border for violence
            frame = cv2.copyMakeBorder(
                frame, 10, 10, 10, 10, 
                cv2.BORDER_CONSTANT, 
                value=(0, 0, 255) ) # Red border
            
            # Violence warning text
            text = "VIOLENCE DETECTED!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            thickness = 2
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            
            cv2.putText(
                frame, text,
                ((width - text_size[0]) // 2, 30),
                font, font_scale, (0, 0, 255), thickness
            )
        
        # Confidence text
        confidence_text = f"{prediction['label']}: {prediction['score']:.1f}%"
        cv2.putText(
            frame, confidence_text,
            (10, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        
        return frame

    def closeEvent(self, event):
        self.stop_detection()
        super().closeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    window = ViolenceDetectionUI()
    window.show()
    
    sys.exit(app.exec())