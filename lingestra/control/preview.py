"""Camera preview for the browser panel (docs/extension_protocol.md, Phase 3). Qt-free.

PreviewEncoder turns a camera frame into one small JPEG (<= 360 px wide, quality ~65, <= 128 KiB, <= 30 frames per
second, mirrored like the app's own preview, no landmarks). PreviewGate holds the two switches that must BOTH be on
before anything is encoded: the user's `allowed` setting (default OFF) and the panel's `requested` flag. Frames are
never stored or logged; this module keeps no reference to a frame after returning."""
from __future__ import annotations

import time

import numpy as np

MAX_WIDTH = 360
JPEG_QUALITY = 65
PREVIEW_MAX_FPS = 30.0                   # the cap; the camera / the caller decides the real rate below it
MAX_FPS = PREVIEW_MAX_FPS
_RATE_SLACK = 0.85                       # a frame is due after 85% of the interval: camera timing jitter must not alias a
                                         # 30 fps camera down to 15 fps (the effective ceiling is 1/(0.85 interval) ~ 35 fps)
MAX_BYTES = 128 * 1024
_FALLBACK_QUALITIES = (45, 30, 15)       # only tried if the first encoding is somehow over MAX_BYTES


class PreviewEncoder:
    def __init__(self, max_width: int = MAX_WIDTH, quality: int = JPEG_QUALITY, max_fps: float = PREVIEW_MAX_FPS,
                 max_bytes: int = MAX_BYTES, clock=time.monotonic):
        self.max_width, self.quality, self.max_bytes = int(max_width), int(quality), int(max_bytes)
        self.min_interval = _RATE_SLACK / float(max_fps)
        self._clock = clock
        self._last: float | None = None

    def reset(self) -> None:
        """Forget the last frame time (the next encode is not rate limited)."""
        self._last = None

    def due(self) -> bool:
        return self._last is None or self._clock() - self._last >= self.min_interval

    def encode(self, frame, mirror: bool = False) -> bytes | None:
        """JPEG bytes for a BGR / RGB uint8 HxWx3 frame, or None (rate limited, bad frame, or too big)."""
        if not self.due():
            return None
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
                or frame.shape[0] < 1 or frame.shape[1] < 1):
            return None
        import cv2                                           # already a dependency (requirements.txt)
        img = frame
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, max(1, round(h * self.max_width / w))), interpolation=cv2.INTER_AREA)
        if mirror:
            img = img[:, ::-1]                               # exactly the app's own preview: frame_bgr[:, ::-1]
        img = np.ascontiguousarray(img)
        for q in (self.quality, *_FALLBACK_QUALITIES):
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok and len(buf) <= self.max_bytes:
                self._last = self._clock()
                return bytes(buf)
        return None


class PreviewGate:
    """allowed (the user's switch) AND requested (the panel asked) AND connected -> frames may be produced."""

    def __init__(self, encoder: PreviewEncoder | None = None):
        self.encoder = encoder or PreviewEncoder()
        self.allowed = False
        self.requested = False

    def set_allowed(self, on: bool) -> bool:
        """-> True if the value changed. Switching off also drops the panel's request: it must ask again."""
        on = on is True
        changed = on != self.allowed
        self.allowed = on
        if not on:
            self.requested = False
        return changed

    def request(self, on: bool) -> bool:
        """The panel asks to start / stop. A start is ignored while not allowed. -> True if `requested` changed."""
        want = on is True and self.allowed
        changed = want != self.requested
        self.requested = want
        if not want:
            self.encoder.reset()
        return changed

    def reset(self) -> bool:
        """Disconnect / camera stopped / new client: nothing is requested any more. -> True if it was streaming."""
        was = self.requested
        self.requested = False
        self.encoder.reset()
        return was

    def active(self, connected: bool) -> bool:
        return self.allowed and self.requested and connected is True

    def jpeg(self, frame, mirror: bool, connected: bool) -> bytes | None:
        """The JPEG to send for this camera frame, or None (not active, no frame, rate limited)."""
        if frame is None or not self.active(connected):
            return None
        return self.encoder.encode(frame, mirror)
