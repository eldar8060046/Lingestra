"""Glue between the ControlServer and the main window (GUI thread). Kept minimal: the window still owns delivery,
meta_mode and send_policy and the worker calls; this class only translates the extension's `cmd` / `set` messages
into the window's existing methods and pushes a `state` message whenever something visible changed.

`host` is the main window (or a stand-in in tests) and must offer: delivery, meta_mode, send_policy,
set_delivery / set_meta_mode / set_send_policy / set_submit_after_typing (and the attribute submit_after_typing), undo_word, clear_sentence, send_now, pick_word, skip_question,
retry_question and control_view() -> {'partial', 'suggestions', 'status'}. Optional: `allow_preview` (the Settings switch,
default False) for the camera preview, which this class gates (allowed AND requested AND connected) in feed_preview().
Browser camera (Phase 3b), all optional on a stand-in: `allow_browser_camera` (bool, default False), `camera_source`
('local' | 'browser'), set_camera_source(value) -> bool (refuses 'browser' when not allowed / no client),
push_browser_frame(jpeg bytes) and browser_camera_streaming() -> bool.
Mirror: `mirror` (bool, default True) and set_mirror(on) (the app's 'Mirror my camera' setting; `set mirror` calls it)."""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal

from . import protocol as P
from .preview import PreviewGate

PUSH_DELAY_MS = 40                      # coalesce bursts of changes into one state message


class SessionController(QObject):
    target_changed = Signal(dict)

    def __init__(self, host, server, parent=None):
        super().__init__(parent)
        self.host, self.server = host, server
        self.target = {"origin": "", "kind": "none", "site_enabled": False}
        self._last = None
        self._force = False
        self.gate = PreviewGate()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.push_now)
        server.command.connect(self.on_command)
        server.setting.connect(self.on_setting)
        server.target.connect(self.on_target)
        server.connected_changed.connect(self._on_connected)
        server.preview_requested.connect(self.on_preview_request)
        server.camera_source_requested.connect(self.on_camera_source_request)
        server.camera_frame.connect(self.on_camera_frame)
        server.camera_gate = self.browser_mode_active     # the server drops camera frames unless this is True

    # ---- extension -> app
    def on_command(self, name: str, label: str = "") -> None:
        h = self.host
        action = {"undo_last_word": h.undo_word, "clear": h.clear_sentence, "send_now": h.send_now,
                  "skip": h.skip_question, "retry": h.retry_question}.get(name)
        if name == "pick":
            h.pick_word(label)
        elif action is not None:
            action()
        self.schedule()

    def on_setting(self, key: str, value: str) -> None:
        if key == "preview":
            return                                        # arrives as server.preview_requested
        if key == "camera_source":
            if isinstance(value, str):
                self.on_camera_source_request(value)
            return
        if key == "mirror":                               # same as ticking "Mirror my camera" in Settings (persisted by the host)
            fn = getattr(self.host, "set_mirror", None)
            if isinstance(value, bool) and fn is not None:
                fn(value)
            self._force = True                            # always answer, so the panel shows what the app really has
            self.schedule()
            return
        if key in P.BOOL_SETTINGS:
            if isinstance(value, bool):
                self.host.set_submit_after_typing(value)
                self.schedule()
            return
        if key not in P.SET_VALUES or value not in P.SET_VALUES[key]:
            return
        {"delivery": self.host.set_delivery, "meta_mode": self.host.set_meta_mode,
         "send_policy": self.host.set_send_policy}[key](value)
        self.schedule()

    def on_target(self, target: dict) -> None:
        self.target = dict(target)
        self.target_changed.emit(self.target)

    def _on_connected(self, up: bool) -> None:
        self.gate.reset()                             # a new / lost client starts with no preview and must ask again
        self._force = bool(up and self._last and (self._last.get("preview") or self._last.get("camera_stream")))   # the cached state may be stale
        self.push_now()
        if not up:
            self.target = {"origin": "", "kind": "none", "site_enabled": False}
            self.target_changed.emit(self.target)

    # ---- browser camera (Phase 3b): the browser owns the camera and streams JPEGs to the app
    def browser_mode(self) -> bool:
        """The app is set to receive the camera from the browser (allowed AND chosen), connected or not."""
        h = self.host
        return getattr(h, "allow_browser_camera", False) is True and getattr(h, "camera_source", "local") == "browser"

    def browser_mode_active(self) -> bool:
        """Browser frames are accepted right now: browser mode AND an authenticated client is connected."""
        return self.browser_mode() and self.server.is_connected()

    def on_camera_source_request(self, value: str) -> None:
        """`set camera_source`: the window decides (it refuses 'browser' unless allowed and connected); we always answer
        with a state, so a refused request is corrected in the panel."""
        fn = getattr(self.host, "set_camera_source", None)
        if fn is not None and value in P.SET_VALUES["camera_source"]:
            fn(value)
        self._force = True
        self.schedule()

    def on_camera_frame(self, jpeg) -> None:
        if self.browser_mode_active():
            fn = getattr(self.host, "push_browser_frame", None)
            if fn is not None:
                fn(jpeg)

    # ---- camera preview (only while allowed AND requested AND connected)
    def _sync_allowed(self) -> bool:
        """Follow the host's `allow_preview` switch; True if it changed (turning it off also ends any request)."""
        changed = self.gate.set_allowed(getattr(self.host, "allow_preview", False) is True)
        if changed:
            self._force = True
            self.schedule()
        return changed

    def on_preview_request(self, on: bool) -> None:
        self._sync_allowed()
        self.gate.request(on is True)
        self._force = True                            # always answer, so a refused request is corrected in the panel
        self.schedule()

    def preview_active(self) -> bool:
        self._sync_allowed()
        return self.gate.active(self.server.is_connected()) and not self.browser_mode()

    def feed_preview(self, frame, mirror: bool) -> bool:
        """Called with every raw (un-mirrored) camera frame on the GUI thread; -> True if a frame was sent.
        Silent in browser-camera mode: the panel shows its own video there."""
        self._sync_allowed()
        if self.browser_mode():
            return False
        jpeg = self.gate.jpeg(frame, mirror is True, self.server.is_connected())
        return jpeg is not None and self.server.send_frame(jpeg)

    def stop_preview(self) -> None:
        """The camera stopped (or the window closes): the panel must ask again."""
        if self.gate.reset():
            self._force = True
            self.schedule()

    # ---- app -> extension
    def build_state(self) -> dict:
        h = self.host
        v = h.control_view() or {}
        self._sync_allowed()
        browser = self.browser_mode()
        streaming = getattr(h, "browser_camera_streaming", None)
        return P.state(h.delivery, h.meta_mode, h.send_policy, v.get("partial", ""),
                       v.get("suggestions", ()), v.get("status", "ready"),
                       submit=getattr(h, "submit_after_typing", False) is True,
                       preview_allowed=self.gate.allowed,
                       preview=self.gate.active(self.server.is_connected()) and not browser,
                       camera_source="browser" if browser else "local",
                       browser_camera_allowed=getattr(h, "allow_browser_camera", False) is True,
                       camera_stream=browser and callable(streaming) and streaming() is True,
                       mirror=getattr(h, "mirror", True) is True)

    def schedule(self) -> None:
        if not self._timer.isActive():
            self._timer.start(PUSH_DELAY_MS)

    def push_now(self) -> None:
        st = self.build_state()
        force, self._force = self._force, False
        if force or st != self._last:
            self._last = st
            self.server.send_state(st)
