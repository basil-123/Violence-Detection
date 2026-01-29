import cv2
import sys
import os
import numpy as np
from datetime import datetime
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
from collections import deque
from model.model import ViolenceModel  # Import your ViolenceModel class
from queue import Queue
from collections import deque
from model.model import ViolenceModel  # Import your ViolenceModel class

from datetime import datetime
from collections import deque
from playsound import playsound  # For playing audio alerts
import numpy as np
from datetime import datetime
from collections import deque
import threading
from PyQt6.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QTextEdit, QHBoxLayout, QMainWindow, QDialog
)
from PyQt6.QtGui import QImage, QPixmap, QIcon
from PyQt6.QtCore import QTimer, Qt
from playsound import playsound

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

        # Add a red border to the frame
        frame = cv2.copyMakeBorder(
            frame,
            top=10,
            bottom=10,
            left=10,
            right=10,
            borderType=cv2.BORDER_CONSTANT,
            value=border_color
        )

        # Add a flashing "Violence Detected!" text
        text = "🚨 Violence Detected! 🚨"
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 1.0
        font_color = (0, 0, 255)  # Red text
        line_type = 2
        text_size = cv2.getTextSize(text, font, font_scale, line_type)[0]
        text_location = ((width - text_size[0]) // 2, 50)
        cv2.putText(frame, text, text_location, font, font_scale, font_color, line_type)

    # Add the prediction label and score to the frame
    text = f"{prediction['label']} {prediction['score']:.2f}%"
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.6
    font_color = (255, 255, 255)  # White text
    line_type = 2
    text_location = (mid_x - 90, height)
    cv2.putText(frame, text, text_location, font, font_scale, font_color, line_type)

    return frame

# Function to save frames
def save_frames(clip, timestamp, output_dir="saved_frames"):
    """Save frames from a clip to the output directory with a timestamp."""
    try:
        output_dir = os.path.abspath(output_dir)  # Get absolute path
        print(f"Saving frames for timestamp: {timestamp} to {output_dir}")  # Debugging
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Save each frame in the clip
        for i, frame in enumerate(clip):
            if frame is not None and frame.size > 0:  # Check if frame is valid
                filename = f"{timestamp}_frame_{i}.jpg"
                filepath = os.path.join(output_dir, filename)
                success = cv2.imwrite(filepath, frame)
                if success:
                    print(f"Saved frame: {filepath}")  # Debugging
                else:
                    print(f"Failed to save frame: {filepath}")  # Debugging
            else:
                print("Invalid frame detected!")  # Debugging
    except Exception as e:
        print(f"Error saving frames: {e}")  # Debugging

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

# Log Window to display violence detection history
class LogWindow(QDialog):
    def __init__(self, logs):
        super().__init__()
        self.setWindowTitle("Violence Detection Logs")
        self.setGeometry(200, 200, 400, 300)

        # Create a text edit widget to display logs
        self.log_text = QTextEdit(self)
        self.log_text.setReadOnly(True)
        self.log_text.setPlainText("\n".join(logs))

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.log_text)
        self.setLayout(layout)

# Main UI class
class ViolenceDetectionUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Violence Detection")
        self.setGeometry(100, 100, 800, 600)

        # Layout setup
        layout = QVBoxLayout()

        # Title label
        # self.label = QLabel("Violence Detection System", self)
        # layout.addWidget(self.label)

        # Video display area
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("Press 'Start' to begin violence detection")

        # Buttons
        self.start_button = QPushButton("Start", self)
        self.stop_button = QPushButton("Stop", self)
        self.log_button = QPushButton("Show Logs", self)
        self.stop_button.setEnabled(False)

        # Status label
        self.status_label = QLabel("Status: Idle", self)

        # Layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.log_button)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.video_label)
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.status_label)
        self.setLayout(main_layout)


        
        # Load stylesheet
        self.load_stylesheet(r"D:\project\project2\real-time-violence-detection\interface\ui\style.qss")

    def load_stylesheet(self, filename):
        """Load and apply a stylesheet from a QSS file."""
        try:
            with open(filename, "r") as file:
                self.setStyleSheet(file.read())
        except FileNotFoundError:
            print("Stylesheet file not found!")






        # Connect buttons to functions
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)
        self.log_button.clicked.connect(self.show_logs)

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

        # Queue for saving frames
        self.save_queue = Queue()
        self.save_thread = threading.Thread(target=self.save_frames_thread)
        self.save_thread.daemon = True

        # Audio alert flag
        self.audio_alert_playing = False

        # Logs for violence detection
        self.logs = []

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

        # Start the frame-saving thread
        self.save_thread.start()
        print("Frame-saving thread started!")  # Debugging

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

            # Save frames and timestamp if violence is detected
            if prediction and prediction['label'].lower() == 'violence':
                timestamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
                log_entry = f"{timestamp}: Violence Detected! (Confidence: {prediction['score']:.2f}%)"
                self.play_audio_alert()
                self.logs.append(log_entry)
                self.save_queue.put((clip, timestamp))  # Add frames to the save queue
                print(f"Added frames to save_queue for timestamp: {timestamp}")  # Debugging

    def play_audio_alert(self):
        """Play an audio alert."""
        playsound("C:/Users/basil/OneDrive/Desktop/basilreal-time-violence-detection/alert.wav")  # Replace with the path to your alert sound file
        self.audio_alert_playing = False

    def save_frames_thread(self):
        """Thread for saving frames to disk."""
        while True:
            if not self.save_queue.empty():
                clip, timestamp = self.save_queue.get()
                print(f"Processing save_queue for timestamp: {timestamp}")  # Debugging
                if len(clip) > 0:
                    save_frames(clip, timestamp)  # Save frames
                else:
                    print("No frames in clip to save!")  # Debugging
        

    def show_logs(self):
        """Show the violence detection logs."""
        log_window = LogWindow(self.logs)
        log_window.exec()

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




    



