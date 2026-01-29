import cv2
import sys
import os
import numpy as np
import time
from collections import deque
import threading
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from model.model import ViolenceModel  # Import your ViolenceModel class
from data.video_capture import VideoCapture
from data.output_pipe import OutputPipe
from data.utils import write_label
import sys
import cv2
import numpy as np
import threading
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt
from collections import deque
from model.model import ViolenceModel  # Import your ViolenceModel class

# Define the write_label function
def write_label(frame, prediction):
    """
    Annotate the frame with the prediction label and score.
    """
    height, width = frame.shape[0], frame.shape[1]
    mid_x = width // 2

    # Define border color based on the prediction label
    border_color = (69, 209, 14)  # Green for non-violence
    if prediction['label'].lower() == 'violence':
        border_color = (36, 28, 236)  # Red for violence

    # Add a bottom border to the frame
    frame = cv2.copyMakeBorder(
        frame,
        top=0,
        bottom=10,
        left=0,
        right=0,
        borderType=cv2.BORDER_CONSTANT,
        value=border_color
    )

    # Draw a polygon at the bottom center of the frame
    vertices = np.array([
        [(mid_x - 120), height],
        [(mid_x - 100), (height - 20)],
        [(mid_x + 100), (height - 20)],
        [(mid_x + 120), height]
    ], np.int32)
    vertices = vertices.reshape((-1, 1, 2))
    frame = cv2.polylines(frame, [vertices], isClosed=True, color=(0, 0, 0), thickness=2)
    cv2.fillPoly(frame, pts=[vertices], color=border_color)

    # Add the prediction label and score to the frame
    text = f"{prediction['label']} {prediction['score']:.2f}%"
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.6
    font_color = (255, 255, 255)  # White text
    line_type = 2
    text_location = (mid_x - 90, height)
    cv2.putText(frame, text, text_location, font, font_scale, font_color, line_type)

    return frame

# VideoCapture class for webcam input
class VideoCapture:
    def __init__(self, target_fps=6):
        self.cap = cv2.VideoCapture(0)  # Use 0 for the default webcam
        if not self.cap.isOpened():
            print("Error opening webcam")
            exit(1)
        self.target_fps = target_fps
        self.frame_interval = int(self.cap.get(cv2.CAP_PROP_FPS) / self.target_fps)
        self.buffer = deque(maxlen=64)  # Fixed-size buffer to avoid memory issues
        self.buffer_cv = threading.Condition()
        self.stop_flag = threading.Event()
        self.capture_thread = threading.Thread(target=self.capture)
        self.frame_counter = 0

    def isPlaying(self):
        return self.cap.isOpened()

    def capture(self):
        while self.isPlaying() and not self.stop_flag.is_set():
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
            while len(self.buffer) < clip_size and self.isPlaying():
                self.buffer_cv.wait(timeout=0.1)
            while len(clip) < clip_size and len(self.buffer):
                clip.append(self.buffer.popleft())
        while len(clip) < clip_size:
            clip.extend(clip[:clip_size - len(clip)])
        return clip

    def start_capture_thread(self):
        self.capture_thread.daemon = True
        self.capture_thread.start()

    def end_capture_thread(self):
        self.stop_flag.set()
        self.capture_thread.join()

    def isFlowing(self):
        return self.isPlaying() or len(self.buffer)

# Main UI class
class ViolenceDetectionUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Violence Detection")
        self.setGeometry(100, 100, 800, 600)

        # Video display area
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("Press 'Start' to begin violence detection")

        # Buttons
        self.start_button = QPushButton("Start", self)
        self.stop_button = QPushButton("Stop", self)
        self.stop_button.setEnabled(False)

        # Status label
        self.status_label = QLabel("Status: Idle", self)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.status_label)
        self.setLayout(layout)

        # Connect buttons to functions
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)

        # Initialize video capture and model
        self.video_capture = VideoCapture(target_fps=30)
        self.violence_model = ViolenceModel(clip_size=16, memory=3, threshold=20)  # Reduced clip size

        # Timer for updating the video feed
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # Thread for violence detection
        self.detection_thread = None
        self.detection_result = None
        self.detection_lock = threading.Lock()

    def start_detection(self):
        """Start violence detection."""
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Processing...")

        self.video_capture.start_capture_thread()
        self.timer.start(30)  # Update frame every 30ms

        # Start violence detection in a separate thread
        self.detection_thread = threading.Thread(target=self.run_detection)
        self.detection_thread.daemon = True
        self.detection_thread.start()

    def stop_detection(self):
        """Stop violence detection."""
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Status: Stopped")

        self.video_capture.end_capture_thread()
        self.timer.stop()
        self.video_label.setText("Detection Stopped")

    def run_detection(self):
        """Run violence detection in a separate thread."""
        while self.video_capture.isFlowing():
            # Read a clip of frames
            clip = self.video_capture.read_clip(clip_size=16)  # Reduced clip size

            # Classify the clip for violence
            prediction = self.violence_model.classify(clip)

            # Store the result
            with self.detection_lock:
                self.detection_result = prediction

    def update_frame(self):
        """Update the video feed with the latest frame."""
        if not self.video_capture.isFlowing():
            self.stop_detection()
            return

        # Get the latest frame from the buffer
        with self.video_capture.buffer_cv:
            if len(self.video_capture.buffer) > 0:
                frame = self.video_capture.buffer[-1]  # Get the latest frame

                # Annotate the frame with the latest detection result
                with self.detection_lock:
                    if self.detection_result:  # Check if detection_result is not None
                        frame = write_label(frame, self.detection_result)

                # Display the frame
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = frame.shape
                bytes_per_line = ch * w
                q_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                self.video_label.setPixmap(QPixmap.fromImage(q_image))

                # Update status label
                with self.detection_lock:
                    if self.detection_result:  # Check if detection_result is not None
                        if self.detection_result['label'].lower() == 'violence':
                            self.status_label.setText(f"Status: 🚨 Violence Detected! 🚨 (Confidence: {self.detection_result['score']:.2f}%)")
                        else:
                            self.status_label.setText(f"Status: No Violence Detected (Confidence: {self.detection_result['score']:.2f}%)")
                    else:
                        self.status_label.setText("Status: Processing...")

# Run the application
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ViolenceDetectionUI()
    window.show()
    sys.exit(app.exec())