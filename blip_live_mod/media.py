"""Causal frame access for aligned constant-frame-rate video streams."""
import math
from pathlib import Path


class TimestampReader:
    """Decode floor(t*source_fps); never clamp beyond an endpoint or read ahead."""
    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.cap.isOpened() or self.fps <= 0 or self.count < 1:
            self.close()
            raise ValueError(f'cannot open video: {path}')

    def read(self, timestamp):
        from PIL import Image
        index = math.floor(timestamp * self.fps + 1e-7)
        if timestamp < 0 or index >= self.count:
            raise ValueError(f'observation outside source video: {self.path} at {timestamp}s')
        if not self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f'cannot seek source frame {index}: {self.path}')
        ok, frame = self.cap.read()
        if not ok:
            raise ValueError(f'cannot decode source frame {index}: {self.path}')
        decoded_time = self.cap.get(self.cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(decoded_time) or decoded_time > timestamp + 1e-6:
            raise ValueError(f'decoder returned a future frame at {decoded_time}s for {timestamp}s')
        return Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))

    def close(self):
        self.cap.release()


def resized(frame, pixels):
    """Same force-resize rule as VideoChat3's existing streaming wrappers."""
    width, height = frame.size
    beta = math.sqrt(width * height / pixels)
    h = max(28, math.floor(height / beta / 28) * 28)
    w = max(28, math.floor(width / beta / 28) * 28)
    return frame.resize((w, h))
