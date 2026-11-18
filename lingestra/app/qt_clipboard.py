"""Copy text to the desktop's own clipboard through Qt, safely from any thread.

QClipboard may only be touched on the GUI thread. The recognition worker runs in a QThread, so a call from there
is handed to the GUI thread through a queued signal and the caller waits (bounded) for the result. The text is
never logged.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication

_TIMEOUT_S = 2.0


class QtClipboard(QObject):
    """Create on the GUI thread. copy() may be called from any thread; returns True only if the text landed."""

    _request = Signal(object)      # (text, done_event, result_box)

    def __init__(self, parent=None, timeout_s: float = _TIMEOUT_S):
        super().__init__(parent)
        self._timeout_s = timeout_s
        self._request.connect(self._on_request, Qt.QueuedConnection)

    @staticmethod
    def _set_now(text: str) -> bool:
        try:
            cb = QGuiApplication.clipboard()
            if cb is None:
                return False
            cb.setText(text)
            return cb.text() == text
        except Exception:
            return False

    @Slot(object)
    def _on_request(self, req):
        text, done, box = req
        try:
            box.append(self._set_now(text))
        except Exception:
            box.append(False)
        finally:
            done.set()

    def copy(self, text: str) -> bool:
        try:
            text = str(text)
            if self.thread() is QThread.currentThread():
                return self._set_now(text)
            done, box = threading.Event(), []
            self._request.emit((text, done, box))
            if not done.wait(self._timeout_s):
                return False
            return bool(box and box[0])
        except Exception:
            return False

