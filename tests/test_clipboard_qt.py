import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from lingestra.output import FallbackClipboard


class Rec:
    def __init__(self, result=True, exc=False):
        self.result, self.exc, self.calls = result, exc, []

    def copy(self, text):
        self.calls.append(text)
        if self.exc:
            raise RuntimeError("boom")
        return self.result


def test_fallback_order_and_first_success_stops():
    a, b, c = Rec(True), Rec(True), Rec(True)
    assert FallbackClipboard(a, b, c).copy("x") is True
    assert a.calls == ["x"] and b.calls == [] and c.calls == []


def test_fallback_falls_through_on_false_and_exception():
    a, b, c = Rec(False), Rec(exc=True), Rec(True)
    assert FallbackClipboard(a, b, c).copy("x") is True
    assert (a.calls, b.calls, c.calls) == (["x"], ["x"], ["x"])


def test_fallback_all_fail():
    assert FallbackClipboard(Rec(False), Rec(exc=True)).copy("x") is False
    assert FallbackClipboard().copy("x") is False


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_qt_clipboard_main_thread(app):
    from lingestra.app.qt_clipboard import QtClipboard
    qc = QtClipboard()
    assert qc.copy("hello main") is True
    assert QApplication.clipboard().text() == "hello main"


def test_qt_clipboard_from_worker_thread_with_pumped_loop(app):
    from lingestra.app.qt_clipboard import QtClipboard
    qc = QtClipboard()
    out = []
    t = threading.Thread(target=lambda: out.append(qc.copy("hello thread")))
    t.start()
    deadline = time.monotonic() + 5
    while t.is_alive() and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.005)
    t.join(1)
    assert not t.is_alive()
    assert out == [True]
    assert QApplication.clipboard().text() == "hello thread"


def test_qt_clipboard_from_thread_without_event_loop_times_out(app):
    from lingestra.app.qt_clipboard import QtClipboard
    qc = QtClipboard()
    QApplication.clipboard().setText("before")
    out = []
    t0 = time.monotonic()
    t = threading.Thread(target=lambda: out.append(qc.copy("never delivered")))
    t.start()
    t.join(4)          # the event loop is never pumped here
    elapsed = time.monotonic() - t0
    assert not t.is_alive()
    assert out == [False]
    assert elapsed < 2.5
    assert QApplication.clipboard().text() == "before"
    QCoreApplication.processEvents()      # drain the stale queued request so it cannot leak into later tests
