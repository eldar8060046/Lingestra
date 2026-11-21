"""Delivery backend that hands a finished message to the browser extension, safely from the worker thread.

The ControlServer lives on the GUI thread. send() is called from the recognition worker: it hands the text to the GUI
thread through a queued signal (same pattern as QtClipboard) and waits - bounded - for the extension's ack. True only
if the ack says ok. Not connected, ok:false and a timeout all return False so DeliveryRouter falls back to the
clipboard. The text is never logged."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QCoreApplication, QObject, QThread, Qt, Signal, Slot

from ..output.chat_sender import SendResult

ACK_TIMEOUT_S = 2.5
SUBMIT_EXTRA_S = 2.0            # pressing Send (key events, a wait, a click fallback) takes longer than typing


class ExtensionBackend(QObject):
    """Create on the GUI thread (needs the ControlServer, which lives there)."""

    supports_submit = True          # the router may pass submit=True (only to this backend)

    _request = Signal(object)       # (text, box, done_event, submit)
    _cancel = Signal(object)        # box of a request that timed out

    def __init__(self, server, parent=None, timeout_s: float = ACK_TIMEOUT_S):
        super().__init__(parent)
        self.server, self.timeout_s = server, timeout_s
        self._waiters: dict[int, tuple] = {}            # insert id -> (box, done)
        self._submitted: dict[int, bool] = {}           # insert id -> did the page really send it
        self._request.connect(self._on_request, Qt.QueuedConnection)
        self._cancel.connect(self._on_cancel, Qt.QueuedConnection)
        server.insert_submitted.connect(self._on_submitted)
        server.insert_result.connect(self._on_result)

    # ---- GUI thread
    @Slot(object)
    def _on_request(self, req):
        text, box, done, submit = req
        try:
            if box.get("cancelled"):                       # the caller already gave up: do not insert late
                return
            if not self.server.is_connected():
                box.update(ok=False, detail="browser not connected")
                done.set()
                return
            id_ = self.server.request_insert(text, True) if submit else self.server.request_insert(text)
            box["id"] = id_
            self._waiters[id_] = (box, done)
        except Exception:
            box.update(ok=False, detail="browser error")
            done.set()

    @Slot(int, bool)
    def _on_submitted(self, id_, submitted):
        if id_ in self._waiters:
            self._submitted[id_] = bool(submitted)

    @Slot(int, bool, str)
    def _on_result(self, id_, ok, error):
        submitted = self._submitted.pop(id_, None)
        w = self._waiters.pop(id_, None)
        if w is not None:
            box, done = w
            box.update(ok=bool(ok), detail="" if ok else (error or "browser refused"), submitted=submitted)
            done.set()

    @Slot(object)
    def _on_cancel(self, box):
        id_ = box.get("id")
        if id_ is not None:
            self._waiters.pop(id_, None)
            self._submitted.pop(id_, None)
            self.server.cancel_insert(id_)

    # ---- any thread
    def _run(self, text: str, submit: bool = False):
        box, done = {"ok": False, "detail": "timed out", "id": None, "submitted": None}, threading.Event()
        self._request.emit((str(text), box, done, submit is True))
        timeout = self.timeout_s + (SUBMIT_EXTRA_S if submit is True else 0.0)
        if self.thread() is QThread.currentThread():          # GUI thread: keep the event loop alive while waiting
            end = time.monotonic() + timeout
            while not done.is_set() and time.monotonic() < end:
                QCoreApplication.processEvents()
                time.sleep(0.005)
        else:
            done.wait(timeout)
        if not done.is_set():
            box["cancelled"] = True
            self._cancel.emit(box)
            return False, "no answer from the browser", None
        return bool(box["ok"]), box["detail"], box.get("submitted")

    def send(self, text: str) -> bool:
        try:
            return self._run(text)[0]
        except Exception:
            return False

    def deliver(self, text: str, submit: bool = False) -> SendResult:
        """`submit` (opt-in) also asks the page to send the message; the result stays ok when only the typing worked."""
        try:
            ok, detail, submitted = self._run(text, submit)
        except Exception:
            ok, detail, submitted = False, "browser error", None
        if not ok:
            return SendResult(False, "extension", detail)
        if submit is True and submitted is True:
            return SendResult(True, "extension", "inserted in the browser and sent")
        if submit is True:
            return SendResult(True, "extension", "inserted in the browser (press Send yourself)")
        return SendResult(True, "extension", "inserted in the browser")
