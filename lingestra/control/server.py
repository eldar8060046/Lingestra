"""Localhost WebSocket control server for the browser extension (docs/extension_protocol.md).

Runs on the GUI thread. Binds 127.0.0.1 only, off until start() is called, accepts only connections whose Origin is a
browser extension, pairs with a 6-digit code, then talks to one authenticated client at a time. Message text, tokens
and pairing codes are never logged."""
from __future__ import annotations

import logging

from PySide6.QtCore import QByteArray, QObject, QTimer, Signal
from PySide6.QtNetwork import QHostAddress
from PySide6.QtWebSockets import QWebSocket, QWebSocketServer

from . import protocol as P
from .pairing import PairingManager

log = logging.getLogger(__name__)

HELLO_TIMEOUT_MS = 10_000
MAX_PENDING_SOCKETS = 4
MAX_FRAME_BYTES = 128 * 1024             # a preview JPEG (docs/extension_protocol.md, Phase 3)


class ControlServer(QObject):
    connected_changed = Signal(bool)
    command = Signal(str, str)              # (name, label)
    setting = Signal(str, object)           # (key, value): value is a str, or a bool for the 'submit' / 'preview' / 'mirror' settings
    preview_requested = Signal(bool)        # the panel switched the camera preview on / off (`set preview`)
    target = Signal(dict)                   # {'origin', 'kind', 'site_enabled'}
    pairing_changed = Signal()              # code issued / used / expired by hand, token minted or forgotten
    insert_result = Signal(int, bool, str)  # (id, ok, error text) - always delivered asynchronously
    camera_source_requested = Signal(str)   # the panel asked `set camera_source local|browser`
    camera_frame = Signal(object)           # bytes: one camera JPEG from the browser; emitted only while camera_gate() is True
    insert_submitted = Signal(int, bool)    # (id, submitted): emitted just before insert_result of an ok ack that asked for submit

    def __init__(self, pairing: PairingManager | None = None, parent=None):
        super().__init__(parent)
        self.pairing = pairing or PairingManager()
        self._server: QWebSocketServer | None = None
        self._socks: dict = {}              # QWebSocket -> {'authed': bool, 'browser': str, 'timer': QTimer}
        self._client = None                 # the authenticated socket
        self._pending: set[int] = set()     # insert ids waiting for an ack
        self._submit_ids: set[int] = set()  # the pending ids that asked the extension to submit
        self._next_id = 0
        self._last_state: dict | None = None
        self.camera_gate = lambda: False    # set by the SessionController: True only while the app is in browser-camera mode
        self._port = P.DEFAULT_PORT
        self.last_error = ""

    # ---- lifecycle
    def start(self, port: int = P.DEFAULT_PORT) -> bool:
        if self._server is not None:
            return True
        srv = QWebSocketServer("Lingestra", QWebSocketServer.SslMode.NonSecureMode, self)
        srv.setMaxPendingConnections(MAX_PENDING_SOCKETS)
        srv.originAuthenticationRequired.connect(self._on_origin_check)
        srv.newConnection.connect(self._on_new_connection)
        if not srv.listen(QHostAddress.SpecialAddress.LocalHost, int(port)):
            self.last_error = srv.errorString()
            srv.deleteLater()
            return False
        self.last_error = ""
        self._server, self._port = srv, srv.serverPort()
        log.info("browser control listening on 127.0.0.1:%d", self._port)
        return True

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        for sock in list(self._socks):
            self._drop(sock)
        self._server.deleteLater()
        self._server = None
        self._fail_pending("disconnected")
        log.info("browser control stopped")

    def is_listening(self) -> bool:
        return self._server is not None

    @property
    def port(self) -> int:
        return self._port

    def is_connected(self) -> bool:
        return self._client is not None

    def browser(self) -> str:
        return self._socks[self._client]["browser"] if self._client is not None else ""

    def disconnect_client(self) -> None:
        if self._client is not None:
            self._drop(self._client)

    # ---- sending
    def _send(self, sock, msg: dict) -> None:
        try:
            sock.sendTextMessage(P.dumps(msg))
        except RuntimeError:
            pass

    def send_state(self, state: dict) -> None:
        """Cache the newest state (sent once after welcome) and push it to the authenticated client."""
        self._last_state = state
        if self._client is not None:
            self._send(self._client, state)

    def send_frame(self, jpeg: bytes) -> bool:
        """Send one preview JPEG as a binary message to the authenticated client only. Never queues: returns False
        (and sends nothing) without a client, for an empty / oversized / non-JPEG frame, or while the socket still has
        unsent data. Whether the user allowed the preview is decided by the caller (SessionController)."""
        sock = self._client
        if (sock is None or not isinstance(jpeg, (bytes, bytearray)) or not jpeg or len(jpeg) > MAX_FRAME_BYTES
                or bytes(jpeg[:2]) != b"\xff\xd8"):
            return False
        try:
            if sock.bytesToWrite() > 0:
                return False
            return sock.sendBinaryMessage(QByteArray(bytes(jpeg))) > 0
        except RuntimeError:
            return False

    def request_insert(self, text: str, submit: bool = False) -> int:
        """Ask the extension to insert `text`; returns an id. The outcome arrives as insert_result (never inline).
        `submit` (opt-in, default False) asks it to also press Send after a verified insertion; never for empty text."""
        submit = submit is True and bool(str(text).strip())
        self._next_id += 1
        id_ = self._next_id
        if self._client is None:
            QTimer.singleShot(0, lambda: self.insert_result.emit(id_, False, "not_connected"))
            return id_
        self._pending.add(id_)
        if submit:
            self._submit_ids.add(id_)
        self._send(self._client, P.insert(id_, text, submit))
        return id_

    def cancel_insert(self, id_: int) -> None:
        self._pending.discard(id_)
        self._submit_ids.discard(id_)

    def _fail_pending(self, why: str) -> None:
        ids, self._pending = sorted(self._pending), set()
        self._submit_ids.clear()
        for i in ids:
            self.insert_result.emit(i, False, why)

    # ---- connections
    def _on_origin_check(self, auth) -> None:
        try:
            auth.setAllowed(P.origin_allowed(auth.origin()))
        except Exception:
            auth.setAllowed(False)

    def _on_new_connection(self) -> None:
        srv = self._server
        while srv is not None and srv.hasPendingConnections():
            sock = srv.nextPendingConnection()
            if sock is None:
                return
            if not P.origin_allowed(sock.origin()) or len(self._socks) >= MAX_PENDING_SOCKETS:
                sock.abort()                              # no reply at all
                sock.deleteLater()
                continue
            sock.setMaxAllowedIncomingMessageSize(P.MAX_FRAME)
            sock.setMaxAllowedIncomingFrameSize(P.MAX_FRAME)
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda s=sock: self._hello_timeout(s))
            timer.start(HELLO_TIMEOUT_MS)
            self._socks[sock] = {"authed": False, "browser": "", "timer": timer}
            sock.textMessageReceived.connect(lambda text, s=sock: self._on_text(s, text))
            sock.binaryMessageReceived.connect(lambda data, s=sock: self._on_binary(s, data))
            sock.disconnected.connect(lambda s=sock: self._on_disconnected(s))

    def _hello_timeout(self, sock) -> None:
        st = self._socks.get(sock)
        if st is not None and not st["authed"]:
            self._drop(sock)

    def _drop(self, sock) -> None:
        """Close a socket politely and forget it."""
        st = self._socks.get(sock)
        if st is not None:
            st["timer"].stop()
        try:
            sock.close()
        except RuntimeError:
            pass
        self._forget(sock)

    def _forget(self, sock) -> None:
        st = self._socks.pop(sock, None)
        if st is not None:
            st["timer"].stop(); st["timer"].deleteLater()
        if sock is self._client:
            self._client = None
            self._fail_pending("disconnected")
            self.connected_changed.emit(False)
        try:
            sock.deleteLater()
        except RuntimeError:
            pass

    def _on_disconnected(self, sock) -> None:
        if sock in self._socks:
            self._forget(sock)

    def _fail_and_close(self, sock, code: str, message: str) -> None:
        self._send(sock, P.error(code, message))
        self._drop(sock)

    # ---- incoming frames
    def _on_binary(self, sock, data) -> None:
        """Binary messages are camera frames (Phase 3b). Before authentication they are a protocol violation (drop the
        connection, as always); afterwards they are ignored silently unless this is THE client and the app is in browser
        camera mode, and they must look like a JPEG within the size limit."""
        st = self._socks.get(sock)
        if st is None:
            return
        if not st["authed"]:
            self._drop(sock)
            return
        if sock is not self._client:
            return
        try:
            if not self.camera_gate():
                return
        except Exception:
            return
        raw = bytes(data)
        if P.is_camera_jpeg(raw):
            self.camera_frame.emit(raw)

    def _on_text(self, sock, text: str) -> None:
        st = self._socks.get(sock)
        if st is None:
            return
        msg = P.parse_frame(text)
        if msg is None:
            if len(text) > P.MAX_FRAME:
                self._drop(sock)                          # oversized text (the 256 KiB limit is for camera frames only): refused
                return
            self._fail_and_close(sock, "bad_frame", "invalid message")
            return
        if not st["authed"]:
            if msg["type"] != "hello":
                self._fail_and_close(sock, "bad_frame", "hello expected first")
                return
            self._on_hello(sock, st, msg)
            return
        if sock is not self._client:
            return
        kind = msg["type"]
        if kind == "ack":
            ack = P.validate_ack(msg)
            if ack is not None and ack["id"] in self._pending:
                self._pending.discard(ack["id"])
                if ack["id"] in self._submit_ids:
                    self._submit_ids.discard(ack["id"])
                    if ack["ok"]:
                        self.insert_submitted.emit(ack["id"], ack["submitted"])
                self.insert_result.emit(ack["id"], ack["ok"], ack["error"] if not ack["ok"] else "")
        elif kind == "cmd":
            v = P.validate_cmd(msg)
            if v is not None:
                self.command.emit(*v)
        elif kind == "set":
            v = P.validate_set(msg)
            if v is not None:
                if v[0] == "preview":
                    self.preview_requested.emit(bool(v[1]))
                elif v[0] == "camera_source":
                    self.camera_source_requested.emit(str(v[1]))
                else:
                    self.setting.emit(*v)
        elif kind == "target":
            v = P.validate_target(msg)
            if v is not None:
                self.target.emit(v)
        # any other type (including a repeated hello) is ignored

    def _on_hello(self, sock, st, msg) -> None:
        v = P.validate_hello(msg)
        if v is None:
            self._fail_and_close(sock, "bad_frame", "bad hello")
            return
        browser, how, value = v
        pm = self.pairing
        if pm.locked():
            self._fail_and_close(sock, "locked", "too many attempts; wait a minute")
            return
        token = None
        if how == "code":
            if not pm.check_code(value):
                self._fail_and_close(sock, "bad_code", "wrong or expired code")
                self.pairing_changed.emit()
                return
            token = pm.issue_token()
        elif not pm.verify_token(value):
            self._fail_and_close(sock, "bad_token", "unknown token; pair again")
            return
        st["timer"].stop()
        st["authed"], st["browser"] = True, browser
        sock.setMaxAllowedIncomingMessageSize(P.MAX_CAMERA_FRAME)    # only an authenticated client may send camera frames;
        sock.setMaxAllowedIncomingFrameSize(P.MAX_CAMERA_FRAME)      # text above MAX_FRAME is still ignored in _on_text
        old, self._client = self._client, sock
        if old is not None and old is not sock:
            self._fail_pending("replaced")
            self._drop(old)
        if token is not None:
            self._send(sock, P.paired(token))
            self.pairing_changed.emit()
        self._send(sock, P.welcome())
        if self._last_state is not None:
            self._send(sock, self._last_state)
        self.connected_changed.emit(True)                # also when a new browser replaced the old one
