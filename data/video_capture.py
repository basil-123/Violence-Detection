import cv2
from collections import deque
import threading

class VideoCapture():
    def __init__(self, target_fps=6):  # Target FPS for processing
        self.cap = self.start_webcam()  # Initialize webcam
        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)  # Get the original FPS of the webcam
        self.target_fps = target_fps
        self.frame_interval = max(1,int(self.original_fps / self.target_fps))     # Calculate frame interval
        self.buffer = deque([])
        self.buffer_cv = threading.Condition()  # Use Condition for better synchronization
        self.stop_flag = threading.Event()
        self.capture_thread = threading.Thread(target=self.capture)
        self.frame_counter = 0  # Counter to track frames

    def isPlaying(self):
        return self.cap.isOpened()

    def capture(self):
        while self.isPlaying() and not self.stop_flag.is_set():
            ret, frame = self.cap.read()
            if ret:
                self.frame_counter += 1
                # Skip frames based on the frame interval
                if self.frame_counter % self.frame_interval == 0:
                    with self.buffer_cv:
                        self.buffer.append(frame)
                        self.buffer_cv.notify_all()  # Notify waiting threads
            else:
                break
        self.cap.release()

    def read_clip(self, clip_size):
        clip = []
        with self.buffer_cv:
            # Wait until the buffer has enough frames or the capture has ended
            while len(self.buffer) < clip_size and self.isPlaying():
                self.buffer_cv.wait(timeout=0.1)  # Wait with a timeout to avoid deadlock

            # Read frames from the buffer
            while len(clip) < clip_size and len(self.buffer):
                clip.append(self.buffer.popleft())

        # Loop clip if not enough frames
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

    @staticmethod
    def start_webcam():
        cap = cv2.VideoCapture(0)  # Use 0 for the default webcam
        if not cap.isOpened():
            print("Error opening webcam")
            exit(1)
        return cap