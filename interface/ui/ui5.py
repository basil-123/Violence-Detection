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
from data.video_capture import VideoCapture
from data.output_pipe import OutputPipe
from data.utils import write_label
from queue import Queue
from playsound import playsound
from PyQt6.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QTextEdit, QHBoxLayout, QMainWindow, QDialog
)
from PyQt6.QtGui import QImage, QPixmap, QIcon
from PyQt6.QtCore import QTimer, Qt
from twilio.rest import Client
from supabase import create_client

# Configuration - REPLACE WITH YOUR ACTUAL CREDENTIALS
# ====================================================

# Supabase Configuration
SUPABASE_URL = "Your Supabase URL"
SUPABASE_KEY = "Your Supabase Key"
SUPABASE_CLIENT = create_client(SUPABASE_URL, SUPABASE_KEY)

# Twilio Configuration
TWILIO_ACCOUNT_SID = "Your Twilio SID"
TWILIO_AUTH_TOKEN = "Your Twilio Auth Token"
TWILIO_PHONE_NUMBER = "Your Twilio Phone Number"
EMERGENCY_NUMBERS = ["Your Emergency Number"]

# Application Constants
ALERT_SOUND_PATH = r"C:\Users\basil\OneDrive\Desktop\basil\real-time-violence-detection\alert.mp3"
STYLESHEET_PATH = r"C:\Users\basil\OneDrive\Desktop\basil\real-time-violence-detection\interface\ui\style.qss"

# Service Initialization
# =====================

def initialize_supabase():
    try:
        if SUPABASE_URL.startswith("https://") and len(SUPABASE_KEY) > 20:
            return create_client(SUPABASE_URL, SUPABASE_KEY)
        print("Supabase credentials not configured properly")
    except Exception as e:
        print(f"Supabase initialization failed: {e}")
    return None

def initialize_twilio():
    try:
        if (TWILIO_ACCOUNT_SID.startswith("AC") and 
            len(TWILIO_AUTH_TOKEN) > 20 and 
            TWILIO_PHONE_NUMBER.startswith("+")):
            return Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        print("Twilio credentials not configured properly")
    except Exception as e:
        print(f"Twilio initialization failed: {e}")
    return None

# Initialize services
supabase_client = initialize_supabase()
twilio_client = initialize_twilio()

# Helper Functions
# ================

def write_label(frame, prediction):
    """Annotate frame with prediction results"""
    height, width = frame.shape[0], frame.shape[1]
    mid_x = width // 2

    border_color = (69, 209, 14)  # Green for non-violence
    if prediction['label'].lower() == 'violence':
        border_color = (36, 28, 236)  # Red for violence

        frame = cv2.copyMakeBorder(
            frame,
            top=10, bottom=10, left=10, right=10,
            borderType=cv2.BORDER_CONSTANT,
            value=border_color
        )

        text = "🚨 Violence Detected! 🚨"
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, text, 
                   ((width - cv2.getTextSize(text, font, 1.0, 2)[0][0]) // 2, 50),
                   font, 1.0, (0, 0, 255), 2)

    text = f"{prediction['label']} {prediction['score']:.2f}%"
    cv2.putText(frame, text, (mid_x - 90, height),
               cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
    return frame

def save_frames(clip, timestamp, output_dir="saved_frames"):
    """Save frames to directory with timestamp"""
    try:
        os.makedirs(output_dir, exist_ok=True)
        for i, frame in enumerate(clip):
            if frame is not None and frame.size > 0:
                cv2.imwrite(os.path.join(output_dir, f"{timestamp}_frame_{i}.jpg"), frame)
    except Exception as e:
        print(f"Error saving frames: {e}")
        
        
        

# [Keep all your existing class definitions for VideoCapture and LogWindow]

class ViolenceDetectionUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setup_ui()
        self.setup_services()
        self.setup_video_processing()
        
    def setup_ui(self):
        """Initialize all UI components"""
        self.setWindowTitle("Real-Time Violence Detection")
        self.setGeometry(100, 100, 800, 600)
        
        # Create main layout and widgets
        layout = QVBoxLayout()
        self.video_label = QLabel("Press 'Start' to begin violence detection")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Create control buttons
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop", enabled=False)
        self.log_button = QPushButton("Show Logs")
        self.status_label = QLabel("Status: Idle")
        
        # Add widgets to layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.log_button)
        
        main_layout = QVBoxLayout()
        main_layout.addWidget(self.video_label)
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.status_label)
        self.setLayout(main_layout)
        
        # Connect signals
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)
        self.log_button.clicked.connect(self.show_logs)
        
        # Load stylesheet
        try:
            with open(STYLESHEET_PATH) as f:
                self.setStyleSheet(f.read())
        except FileNotFoundError:
            print("Stylesheet not found")

    def setup_services(self):
        """Initialize external services"""
        self.twilio_client = twilio_client
        self.supabase_client = supabase_client
        self.last_call_time = 0
        self.logs = []

    def setup_video_processing(self):
        """Initialize video processing components"""
        self.video_capture = VideoCapture(target_fps=30)
        self.violence_model = ViolenceModel(clip_size=16, memory=3, threshold=20)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        self.detection_thread = None
        self.detection_result = None
        self.detection_lock = threading.Lock()
        self.save_queue = Queue()
        self.save_thread = threading.Thread(target=self.save_frames_thread, daemon=True)
        self.audio_alert_playing = False

    def start_detection(self):
        """Start the violence detection system"""
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Processing...")

        self.video_capture.start_capture_thread()
        self.timer.start(30)
        self.save_thread.start()
        
        self.detection_thread = threading.Thread(target=self.run_detection, daemon=True)
        self.detection_thread.start()

    def stop_detection(self):
        """Stop the violence detection system"""
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Status: Stopped")

        self.video_capture.end_capture_thread()
        self.timer.stop()
        self.video_label.setText("Detection Stopped")

    def run_detection(self):
        """Main detection loop running in separate thread"""
        while self.video_capture.isFlowing():
            clip = self.video_capture.read_clip(clip_size=16)
            prediction = self.violence_model.classify(clip)

            with self.detection_lock:
                self.detection_result = prediction

            if prediction and prediction['label'].lower() == 'violence':
                self.handle_violence_detection(prediction)

    def handle_violence_detection(self, prediction):
        """Process a violence detection event"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        log_entry = f"{timestamp}: Violence Detected! (Confidence: {prediction['score']:.2f}%)"
        
        # Update UI and logs
        self.logs.append(log_entry)
        self.play_audio_alert()
        self.save_queue.put((self.video_capture.buffer[-1], timestamp))
        
        # Upload to Supabase
        if self.supabase_client:
            try:
                self.supabase_client.table("violence").insert({
                    "Violence_time": timestamp,
                    "Confidence": float(prediction['score']),
                    "Camera": 1
                }).execute()
                print("Violence event uploaded to Supabase")
            except Exception as e:
                print(f"Supabase upload error: {e}")
        
        # Make emergency call
        current_time = time.time()
        if current_time - self.last_call_time > 300 and self.twilio_client:
            self.last_call_time = current_time
            threading.Thread(target=self.make_emergency_call, daemon=True).start()

    def make_emergency_call(self):
        """Make emergency phone calls"""
        try:
            for number in EMERGENCY_NUMBERS:
                call = self.twilio_client.calls.create(
                    url="http://demo.twilio.com/docs/voice.xml",
                    to=number,
                    from_=TWILIO_PHONE_NUMBER
                )
                self.logs.append(f"{datetime.now().strftime('%Y-%m-%d %H-%M-%S')}: Call to {number} (SID: {call.sid})")
        except Exception as e:
            self.logs.append(f"{datetime.now().strftime('%Y-%m-%d %H-%M-%S')}: Call failed: {str(e)}")
    def show_logs(self):
        """Display a dialog with system logs"""
        # Create log dialog
        log_dialog = QDialog(self)
        log_dialog.setWindowTitle("System Logs")
        log_dialog.setMinimumSize(600, 400)
        
        # Create text area for logs
        log_text = QTextEdit()
        log_text.setReadOnly(True)
        log_text.setPlainText("\n".join(self.logs))
        
        # Create close button
        close_button = QPushButton("Close")
        close_button.clicked.connect(log_dialog.close)
        
        # Layout
        layout = QVBoxLayout()
        layout.addWidget(log_text)
        layout.addWidget(close_button)
        log_dialog.setLayout(layout)
        
        # Show dialog
        log_dialog.exec()
    def update_frame(self):
        """Update the video display with the latest frame"""
        try:
            # Get the latest frame from video capture
            frame = self.video_capture.read()
            
            if frame is not None:
                # Convert the frame to RGB (OpenCV uses BGR)
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Get the current detection result (if available)
                with self.detection_lock:
                    prediction = self.detection_result if hasattr(self, 'detection_result') else None
                
                # Annotate frame if we have a prediction
                if prediction:
                    frame = write_label(frame, prediction)
                    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convert to QImage and display
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                self.video_label.setPixmap(QPixmap.fromImage(qt_image).scaled(
                    self.video_label.width(), 
                    self.video_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio
                ))
                
        except Exception as e:
            self.logs.append(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Frame update error: {str(e)}")
    
    def save_frames_thread(self):
        """Thread for saving frames to disk"""
        while True:
            try:
                frame, timestamp = self.save_queue.get()
                if frame is None:  # Exit signal
                    break
                    
                output_dir = "saved_frames"
                os.makedirs(output_dir, exist_ok=True)
                filename = os.path.join(output_dir, f"{timestamp}.jpg")
                cv2.imwrite(filename, frame)
                self.logs.append(f"Saved frame: {filename}")
                
            except Exception as e:
                self.logs.append(f"Error saving frame: {str(e)}")
            finally:
                self.save_queue.task_done()                    

    # [Keep all other methods unchanged...]

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ViolenceDetectionUI()
    window.show()
    sys.exit(app.exec())