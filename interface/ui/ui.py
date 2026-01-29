import sys
import threading
import cv2
import numpy as np 
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor
from PyQt6.QtCore import QTimer, Qt

import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from model.model import ViolenceModel
from data.video_capture import VideoCapture
from data.output_pipe import OutputPipe
from data.utils import PreformanceTimer

class ViolenceDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        # UI Setup
        self.setWindowTitle("Real-Time Violence Detection")
        self.setGeometry(100, 100, 800, 600)

        self.video_label = QLabel(self)
        self.video_label.setText("Press Start to Begin")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.start_button = QPushButton("Start Detection")
        self.stop_button = QPushButton("Stop Detection")
        self.stop_button.setEnabled(False)

        self.status_label = QLabel("Status: Idle")
        self.detection_label = QLabel("Detection: N/A")  # Label to show detection result
        self.detection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.status_label)
        layout.addWidget(self.detection_label)
        self.setLayout(layout)

        # Connect buttons to functions
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)

        # Video Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # Violence Detection Setup
        self.controller = None
        self.running = False
        self.current_label = "N/A"  # Store latest detection result

    def start_detection(self):
        """Start real-time violence detection."""
        if self.running:
            return

        self.running = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Running")

        self.controller = Controller()
        config = StartUpConfig(source=0, modelConfig=ModelConfig(clip_size=64, memory=3, threshold=70))
        self.controller.start(config)

        self.timer.start(30)  # Update frame every 30ms

    def stop_detection(self):
        """Stop violence detection."""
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
        self.detection_label.setText("Detection: N/A")

    def update_frame(self):
        """Update video frame in the GUI."""
        if not self.controller:
            return

        frame = self.controller.video_capture.read_clip(1)[0]  # Get a single frame

        if frame is None:
            return

        # Get the latest detection result
        self.current_label = self.controller.latest_label if self.controller.latest_label else "N/A"
        self.detection_label.setText(f"Detection: {self.current_label}")

        # Convert frame to Qt format
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        q_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        # Draw detection label on frame
        painter = QPainter(pixmap)
        painter.setPen(Qt.GlobalColor.red if self.current_label == "Violence" else Qt.GlobalColor.green)
        painter.setFont(painter.font())
        painter.drawText(10, 30, self.current_label)
        painter.end()

        self.video_label.setPixmap(pixmap)

class Controller:
    """Handles violence detection logic."""
    def __init__(self):
        self.model = ViolenceModel(clip_size=64, memory=3, threshold=70)
        self.output_pipe = None
        self.video_capture = None
        self.processing_thread = None
        self.stop_flag = None
        self.latest_label = "N/A"  # Store latest classification result

    def start(self, config):
        """Start video processing."""
        self.end()
        self.model.update(config.modelConfig)

        self.output_pipe = OutputPipe()
        self.video_capture = VideoCapture(video_src=config.source)
        self.video_capture.start_capture_thread()

        self.stop_flag = threading.Event()
        self.processing_thread = threading.Thread(target=self.processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()

    def processing_loop(self):
        """Process video frames in a loop."""
        while self.video_capture.isFlowing() and not self.stop_flag.is_set():
            clip = self.video_capture.read_clip(self.model.clip_size)
            label = self.model.classify(clip)
            self.latest_label = "Violence" if label == 1 else "No Violence"  # Store classification result
            self.output_pipe.read_output(clip, label)

    def end(self):
        """Stop the detection."""
        if self.stop_flag:
            self.stop_flag.set()
            self.processing_thread.join()

class ModelConfig:
    """Model configuration."""
    def __init__(self, clip_size, memory, threshold):
        self.clip_size = clip_size
        self.memory = memory
        self.threshold = threshold

class StartUpConfig:
    """Startup configuration."""
    def __init__(self, source, modelConfig):
        self.source = source
        self.modelConfig = modelConfig

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ViolenceDetectionApp()
    window.show()
    sys.exit(app.exec())
