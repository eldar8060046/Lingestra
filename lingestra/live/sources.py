"""Frame sources. Each is an iterable yielding (raw_landmarks (67,3) float32, t_seconds).

All sources run the same landmark pipeline (features.LandmarkExtractor) so what the recognizer
sees live is identical to what training saw. Sources are lazy: nothing heavy is imported or
opened until iteration starts.
"""
import sys
import threading
import time
from pathlib import Path

import numpy as np

from lingestra import features as F


class _CvSource:
    """Shared video->landmarks loop for webcam and video-file sources."""
    last_frame_bgr = None          # most recent BGR frame, for the UI preview
    aspect = None                  # frame width / height (finger readings are 3D and need it)
    _cap = None

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self):
        import cv2
        ex = F.LandmarkExtractor(video_mode=True)
        try:
            for bgr, t, ts_ms in self._frames():
                self.last_frame_bgr = bgr
                self.aspect = bgr.shape[1] / max(bgr.shape[0], 1)
                yield ex.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts_ms), t
        finally:
            ex.close()
            self.close()


class WebcamSource(_CvSource):
    """Live webcam. Timestamps are wall-clock seconds since start.

    Camera backends: we first try cv2.CAP_ANY (works on Linux V4L2, macOS AVFoundation and
    usually Windows). On Windows, if opening or reading is slow/fails (common with MSMF), the
    code retries with cv2.CAP_DSHOW automatically.
    """

    def __init__(self, index=0, width=640, height=480):
        self.index, self.width, self.height = index, width, height

    def _open(self):
        import cv2
        backends = [cv2.CAP_ANY] + ([cv2.CAP_DSHOW] if sys.platform.startswith("win") else [])
        for be in backends:
            cap = cv2.VideoCapture(self.index, be)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    return cap
            cap.release()
        raise RuntimeError(f"cannot open camera {self.index}")

    def _frames(self):
        self._cap = self._open()
        t0 = time.monotonic()
        while self._cap is not None:
            ok, bgr = self._cap.read()
            if not ok:
                break
            t = time.monotonic() - t0
            yield bgr, t, int(t * 1000)


class VideoFileSource(_CvSource):
    """Video file. `speed` scales timestamps: speed=2 plays the sign twice as fast (t halves),
    speed=0.5 twice as slow. No real-time sleeping: frames are produced as fast as processed."""

    def __init__(self, path, speed=1.0):
        self.path, self.speed = str(path), float(speed)

    def _frames(self):
        import cv2
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        i = 0
        while self._cap is not None:
            ok, bgr = self._cap.read()
            if not ok:
                break
            # MediaPipe video mode needs strictly increasing ms timestamps (unscaled)
            yield bgr, i / fps / self.speed, int(i * 1000 / fps)
            i += 1


def _jpeg_dims(data):
    """(width, height) read from a JPEG's SOF marker without decoding it, or None if the bytes are not a plain JPEG.
    Lets us refuse a tiny file that would decode to a gigantic picture."""
    n, i = len(data), 2
    if n < 4 or data[:2] != b"\xff\xd8":
        return None
    while i + 4 <= n:
        if data[i] != 0xFF:
            return None
        m = data[i + 1]
        if m == 0xFF:                       # fill byte
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:   # standalone markers
            i += 2
            continue
        seg = (data[i + 2] << 8) | data[i + 3]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            if i + 9 > n:
                return None
            return (data[i + 7] << 8) | data[i + 8], (data[i + 5] << 8) | data[i + 6]
        if m == 0xDA:                       # start of scan reached without a frame header
            return None
        i += 2 + seg
    return None


class RemoteFrameSource(_CvSource):
    """Frames pushed in from outside (the browser extension, over the localhost WebSocket). It never opens a camera.

    push_jpeg() is called from the GUI thread and keeps ONLY the newest frame (a single-slot mailbox: a slow
    recognizer skips old pictures instead of queueing them); iteration blocks on it, decodes in memory and yields
    (bgr, t, ts_ms) with t = monotonic seconds since the first frame. Non-JPEG, oversized and undecodable pushes are
    dropped silently and only counted. Frames are never stored or logged. close() ends iteration promptly."""
    MAX_BYTES = 256 * 1024
    MAX_PIXELS = 4_000_000                 # the contract is <= 640x480; anything bigger is refused before decoding

    def __init__(self, wait_s=0.1, clock=time.monotonic):
        self._cv = threading.Condition()
        self._slot = None                  # (jpeg bytes, arrival time) of the newest frame
        self._closed = False
        self._wait_s, self._clock = float(wait_s), clock
        self._last_push = None             # clock() of the newest accepted frame
        self.frames_received = 0           # frames accepted (looked like a real JPEG)
        self.frames_rejected = 0           # not a JPEG / too big / would not decode
        self.frames_skipped = 0            # accepted but replaced by a newer one before they were read

    # ---- called from the GUI thread
    def push_jpeg(self, data) -> bool:
        """Offer one JPEG; -> True if it was accepted into the mailbox (replacing any unread older frame)."""
        if (not isinstance(data, (bytes, bytearray, memoryview)) or not 4 <= len(data) <= self.MAX_BYTES
                or bytes(data[:2]) != b"\xff\xd8"):
            self.frames_rejected += 1
            return False
        data = bytes(data)
        dims = _jpeg_dims(data)
        if dims is None or dims[0] < 1 or dims[1] < 1 or dims[0] * dims[1] > self.MAX_PIXELS:
            self.frames_rejected += 1
            return False
        now = self._clock()
        with self._cv:
            if self._closed:
                return False
            if self._slot is not None:
                self.frames_skipped += 1
            self._slot = (data, now)
            self._last_push = now
            self.frames_received += 1
            self._cv.notify()
        return True

    def last_frame_age(self):
        """Seconds since the newest accepted frame, or None if none has arrived yet."""
        t = self._last_push
        return None if t is None else max(0.0, self._clock() - t)

    def close(self):
        with self._cv:
            self._closed = True
            self._slot = None
            self._cv.notify_all()

    # ---- worker thread
    def _frames(self):
        import cv2
        t0, last_ms = None, -1
        while True:
            with self._cv:
                while self._slot is None and not self._closed:
                    self._cv.wait(self._wait_s)          # short timeout: the stop flag is re-checked regularly
                if self._closed:
                    return
                data, arrived = self._slot
                self._slot = None
            try:
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                bgr = None
            if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
                self.frames_rejected += 1
                continue
            t0 = arrived if t0 is None else t0
            t = max(0.0, arrived - t0)
            ms = max(int(t * 1000), last_ms + 1)         # MediaPipe video mode needs strictly increasing timestamps
            last_ms = ms
            yield bgr, t, ms


class LandmarkFileSource:
    """Replays saved raw landmarks (data/landmarks/<id>.npy, frames x 67 x 3).
    Also accepts an ndarray instead of a path (used by tests to build idle/concatenated streams)."""
    last_frame_bgr = None
    aspect = 16 / 9                # the dictionary videos are 640x360

    def __init__(self, npy_path, fps=25, speed=1.0):
        self.data = np.asarray(npy_path) if isinstance(npy_path, np.ndarray) else np.load(Path(npy_path))
        self.fps, self.speed = float(fps), float(speed)

    def close(self):
        pass

    def __iter__(self):
        for i, frame in enumerate(self.data):
            yield frame.astype(np.float32), i / (self.fps * self.speed)
