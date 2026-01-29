import cv2
import numpy as np
import time
from collections import deque
import threading

class OutputPipe():
    def __init__(self, fps=3):  # Set FPS to 3
        self.buffer = deque([])
        self.labels = deque([])
        self.buffer_cv = threading.Condition()  # Use Condition for better synchronization
        self.fps = fps
        self.spf = 1 / fps  # Seconds per frame
        self.stop_flag = threading.Event()
        self.start_flag = threading.Event()
        self.terminate_flag = threading.Event()

    def read_output(self, clip, label):
        with self.buffer_cv:
            self.buffer.extend(clip)
            self.labels.extend([label] * len(clip))
            self.buffer_cv.notify_all()  # Notify waiting threads

    def output_stream(self):
        prev = 0
        current = 0

        # Wait until there are frames to stream
        while not self.start_flag.is_set() and not self.terminate_flag.is_set():
            pass

        # Main output loop
        while (not self.stop_flag.is_set() or len(self.buffer)) and not self.terminate_flag.is_set():
            with self.buffer_cv:
                # Wait until there are frames in the buffer
                while not len(self.buffer) and not self.terminate_flag.is_set():
                    self.buffer_cv.wait(timeout=0.1)  # Wait with a timeout to avoid deadlock

                if len(self.buffer):
                    current = cv2.getTickCount()
                    time_since_last_frame = (current - prev) / cv2.getTickFrequency()
                    if time_since_last_frame >= self.spf:
                        prev = cv2.getTickCount()
                        frame = self.buffer.popleft()
                        label = self.labels.popleft()

                        frame = self.prepare_frame(frame, label)
                        frame = self.encode_frame(frame)
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        # Return black frame when done
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + self.encode_frame(np.zeros((720, 1280))) + b'\r\n')

    def prepare_frame(self, frame, label):
        frame = cv2.resize(frame, (1280, 720))
        frame = write_label(frame, label)
        return frame

    def encode_frame(self, frame):
        ret, buf = cv2.imencode('.jpg', frame)
        frame = buf.tobytes()
        return frame

    def start(self):
        self.start_flag.set()

    def end(self):
        self.stop_flag.set()

    def terminate(self):
        self.terminate_flag.set()

    def start_after_delay(self, delay):
        def delayed_start(delay, self):
            time.sleep(delay)
            self.start()

        delay_thread = threading.Thread(target=delayed_start, args=(delay, self))
        delay_thread.daemon = True
        delay_thread.start()