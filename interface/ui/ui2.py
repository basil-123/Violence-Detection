import sys
import threading
import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from model.model import ViolenceModel

class ViolenceDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        # UI Setup
        self.setWindowTitle("Violence Detection from Video")
        self.setGeometry(100, 100, 800, 600)

        self.video_label = QLabel(self)
        self.video_label.setText("Select a video file to start")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.start_button = QPushButton("Select Video")
        self.stop_button = QPushButton("Stop Detection")
        self.stop_button.setEnabled(False)

        self.status_label = QLabel("Status: Idle")

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.status_label)
        self.setLayout(layout)

        # Connect buttons to functions
        self.start_button.clicked.connect(self.select_video)
        self.stop_button.clicked.connect(self.stop_detection)

        # Video Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # Violence Detection Setup
        self.controller = None
        self.running = False
        self.video_path = None

    def select_video(self):
        """Open file dialog to select a video file."""
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(self, "Select Video File", "", "Videos (*.mp4 *.avi *.mov)")
        
        if file_path:
            self.video_path = file_path
            self.start_detection()

    def start_detection(self):
        """Start violence detection on the selected video."""
        if self.running or not self.video_path:
            return

        self.running = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Processing...")

        self.controller = Controller(self.video_path)
        self.controller.start()

        self.timer.start(30)  # Update frame every 30ms

    def stop_detection(self):
        """Stop video processing."""
        if not self.running:
            return

        self.running = False
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Status: Stopped")

        if self.controller:
            self.controller.end()
            self.controller = None

        self.timer.stop()
        self.video_label.setText("Detection Stopped")

    def update_frame(self):
        """Update video frame and display detection results."""
        if not self.controller:
            return

        frame, label, score = self.controller.get_frame()
        if frame is None:
            self.stop_detection()
            return

        # Convert frame to Qt format
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        q_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        self.video_label.setPixmap(QPixmap.fromImage(q_image))

        # Update status based on prediction
        if label:
            self.status_label.setText(f"Status: 🚨 Violence Detected! 🚨 (Confidence: {score:.2f}%)")
        else:
            self.status_label.setText(f"Status: No Violence Detected (Confidence: {score:.2f}%)")

class Controller:
    """Handles video processing and violence detection."""
    def __init__(self, video_path):
        self.model = ViolenceModel(clip_size=64, memory=3, threshold=70)
        self.video_capture = cv2.VideoCapture(video_path)
        self.processing_thread = None
        self.stop_flag = threading.Event()
        self.frame = None
        self.label = False  # Store last prediction
        self.score = 0.0  # Store last prediction score
        self.clip = []  # Store frames for the clip
        self.lock = threading.Lock()  # Lock for thread-safe frame access

    def start(self):
        """Start processing video frames."""
        self.stop_flag.clear()
        self.processing_thread = threading.Thread(target=self.processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()

    def processing_loop(self):
        """Read frames and classify violence."""
        while self.video_capture.isOpened() and not self.stop_flag.is_set():
            ret, frame = self.video_capture.read()
            if not ret:
                break

            # Accumulate frames into a clip
            with self.lock:
                self.clip.append(frame)
                if len(self.clip) == self.model.clip_size:
                    # Classify the clip
                    prediction = self.model.classify(self.clip)
                    self.label = prediction['label'] == 'Violence'  # Assuming 'Violence' is one of the labels
                    self.score = prediction['score']
                    self.clip.pop(0)  # Remove the oldest frame to make room for the new one

                self.frame = frame  # Store last processed frame

        self.video_capture.release()

    def get_frame(self):
        """Return the latest frame and its violence label."""
        with self.lock:
            return self.frame, self.label, self.score

    def end(self):
        """Stop processing."""
        self.stop_flag.set()
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join()
        self.video_capture.release()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ViolenceDetectionApp()
    window.show()
    sys.exit(app.exec())