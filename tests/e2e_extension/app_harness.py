"""Standalone app-side harness for the extension end-to-end test (own process, offscreen Qt).

Starts a PairingManager + ControlServer (127.0.0.1, ephemeral port) + ExtensionBackend, prints ONE handshake line
{"port":..,"code":..} and then reads line commands from stdin:

  insert <text>   text with \\n / \\\\ escapes; runs ExtensionBackend.deliver from a worker thread (the path the
                  recognition worker uses) and prints {"event":"insert_result",...}
  insertsubmit <text>  same, but asks the extension to press Send after typing (submit:true)
  state [submit]  push a state message to the extension (`state submit` carries submit:true)
  newcode         issue a fresh pairing code, print {"event":"code","code":..}
  forget          drop every paired token
  stop / start    close / re-open the listening server on the SAME port (pairing state is kept)
  allow_preview <0|1>  set the harness's "allow the browser panel to show my camera" flag (default 0) and push state
                  (`preview_allowed` / `preview` fields); switching it off also ends a running preview
  frame           encode a synthetic 320x180 frame with the app's own PreviewEncoder and send it with
                  ControlServer.send_frame, only if allowed AND the panel asked (`set preview true`) AND connected
                  (the rate limiter is reset first so every `frame` command is deterministic); prints
                  {"event":"frame_sent","ok":bool,"bytes":n} (ok false / bytes 0 when nothing was sent)
  stream <fps> <seconds> [uncapped]  feed a synthetic 640x480 camera frame at <fps> from a precise GUI-thread timer through the same
                  PreviewGate -> PreviewEncoder -> ControlServer.send_frame path the app uses (mirrored, like the real
                  preview); prints {"event":"stream_done","fed":n,"encoded":n,"sent":n,"skipped_bw":n,"enc_ms_avg":x,
                  "enc_ms_max":x,"bytes_avg":n,"cpu_pct":x,"wall_s":x} (the encoder's rate limiter is NOT reset; `uncapped` lifts the
                  cap for the run to measure the transport's own ceiling)
  allow_browser_camera <0|1>  the app's "Let the browser provide the camera" tick (default 0); pushes state
                  (`browser_camera_allowed`); switching it off while in browser mode returns to "local"; prints
                  {"event":"allow_browser_camera","value":bool,"camera_source":"local|browser"}
  camera_source <local|browser>  set the app-side camera source and push state. Like the app: "browser" is refused
                  (source stays "local") unless the allow tick is on AND the extension is connected; prints
                  {"event":"camera_source","value":"local|browser","ok":bool}. A client `set camera_source` goes through the same
                  rule, is reported as {"event":"set","key":"camera_source","value":...} and is always answered with a state
  mirror <0|1>  the app's "Mirror my camera" setting (default 1, like the app); pushes state and prints
                  {"event":"mirror","value":bool}. A client `set mirror <bool>` is reported as {"event":"set","key":"mirror","value":bool},
                  updates the same flag and is answered with a state. `state.mirror` carries it; the `frame` / `stream` commands
                  mirror the synthetic frame by it, the same way PreviewGate/PreviewEncoder is called by the app (local mode only)
  dump_frame <path>  write the most recent browser camera JPEG to <path> and print
                  {"event":"frame_dumped","bytes":n,"width":w,"height":h} (all 0 plus "error":"no_frame" if none arrived yet)
  quit

Browser camera frames (client -> app binary) arrive through the SAME ControlServer path as the app (server.camera_gate is
True only in browser mode with a connected client; everything else is dropped silently). Event
{"event":"browser_frames","count":n} (n = total accepted so far) is printed at most once per second while frames arrive.
`state` carries camera_source / browser_camera_allowed / camera_stream (a frame < 2 s ago). In browser mode no preview
frames are sent to the panel (`frame` / `stream` are silent), exactly like the app.

Events printed as JSON lines: paired, connected, target, cmd, set (incl. key "preview", value bool), stopped, started,
insert_result, mirror, allow_preview, frame_sent, stream_done, allow_browser_camera, camera_source, browser_frames, frame_dumped.
Tokens are never printed; the pairing code is printed only in the handshake / `newcode` reply (test use)."""
from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from lingestra.control import protocol as P  # noqa: E402
from lingestra.control.backend import ExtensionBackend  # noqa: E402
from lingestra.control.pairing import PairingManager  # noqa: E402
from lingestra.control.preview import PreviewGate  # noqa: E402
from lingestra.control.server import ControlServer  # noqa: E402

_out_lock = threading.Lock()


def emit(obj: dict) -> None:
    with _out_lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def unescape(s: str) -> str:
    return re.sub(r"\\(n|\\)", lambda m: "\n" if m.group(1) == "n" else "\\", s)


def synthetic_frame():
    """A small 320x180 BGR test picture (gradient + a bar), the size the real encoder outputs."""
    import numpy as np
    img = np.zeros((180, 320, 3), np.uint8)
    img[..., 0] = np.linspace(0, 255, 320, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(0, 255, 180, dtype=np.uint8)[:, None]
    img[..., 2] = 128
    img[80:100, 40:280] = (255, 255, 255)
    return img


def camera_frame():
    """A 640x480 BGR frame with picture-like detail (gradients, textured blobs, edges, sensor noise): about the JPEG size
    of a real webcam frame at 320 px, so the byte and encode-time numbers are representative."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:480, 0:640]
    img = np.stack([(xx * 255 // 639), (yy * 255 // 479), ((xx + yy) * 255 // 1118)], axis=2).astype(np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, 600)), int(rng.integers(0, 440))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 90)), y + int(rng.integers(8, 70))), c, -1)
        cv2.circle(img, (int(rng.integers(0, 640)), int(rng.integers(0, 480))), int(rng.integers(5, 50)), c, 2)
    tex = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (0, 0), 1.2).astype(np.int16)
    img = np.clip(img.astype(np.int16) + (tex - 128) // 3, 0, 255).astype(np.uint8)
    return img


def main() -> int:
    app = QApplication.instance() or QApplication([])
    pairing = PairingManager()
    server = ControlServer(pairing)
    if not server.start(0):
        emit({"event": "fatal", "error": server.last_error})
        return 2
    port = server.port
    backend = ExtensionBackend(server)
    code = pairing.new_code()

    ntokens = [0]

    def on_pairing():
        n = len(pairing.export_hashes())
        if n > ntokens[0]:
            emit({"event": "paired"})
        ntokens[0] = n

    server.pairing_changed.connect(on_pairing)
    server.connected_changed.connect(lambda up: emit({"event": "connected", "up": bool(up), "browser": server.browser()}))
    server.target.connect(lambda t: emit({"event": "target", **t}))
    server.command.connect(lambda n, l: emit({"event": "cmd", "name": n, "label": l}))
    server.setting.connect(lambda k, v: emit({"event": "set", "key": k, "value": v}))

    gate = PreviewGate()                  # the same allowed AND requested AND connected rule the app uses
    last = {"submit": False, "preview": False, "stream": False}
    mirror = {"on": True}                 # the app's Mirror setting (default True, like the app)
    cam = {"allowed": False, "source": "local", "count": 0, "jpeg": None, "last_t": None, "emit_t": 0.0, "flush": False}

    def browser_mode() -> bool:
        return cam["allowed"] and cam["source"] == "browser"

    def streaming() -> bool:
        return browser_mode() and cam["last_t"] is not None and time.monotonic() - cam["last_t"] < 2.0

    def push_state(submit=None) -> None:
        if submit is not None:
            last["submit"] = submit
        last["preview"] = gate.active(server.is_connected()) and not browser_mode()   # the panel shows its own video there
        last["stream"] = streaming()
        server.send_state(P.state("browser", "off", "off", "hello world", [("hello", 0.9)], "ready",
                                  submit=last["submit"], preview_allowed=gate.allowed, preview=last["preview"],
                                  camera_source="browser" if browser_mode() else "local",
                                  browser_camera_allowed=cam["allowed"], camera_stream=last["stream"], mirror=mirror["on"]))

    # ---- browser owns the camera: frames arrive through the same server/session rule as the app
    server.camera_gate = lambda: browser_mode() and server.is_connected()

    def set_source(value: str) -> bool:
        """The app's rule: 'browser' only if allowed AND a client is connected; no fallback happens by itself."""
        if value == "browser" and not (cam["allowed"] and server.is_connected()):
            return cam["source"] == value
        cam["source"] = value
        if value != "browser":
            cam["last_t"] = None
        return True

    def on_camera_source_requested(value: str) -> None:
        emit({"event": "set", "key": "camera_source", "value": value})
        set_source(value)
        push_state()                       # always answered, even if nothing changed

    def emit_frames() -> None:
        cam["emit_t"], cam["flush"] = time.monotonic(), False
        emit({"event": "browser_frames", "count": cam["count"]})

    def on_camera_frame(data) -> None:
        cam["count"] += 1
        cam["jpeg"], cam["last_t"] = bytes(data), time.monotonic()
        wait = 1.0 - (cam["last_t"] - cam["emit_t"])
        if wait <= 0:
            emit_frames()
        elif not cam["flush"]:
            cam["flush"] = True
            QTimer.singleShot(int(wait * 1000) + 5, emit_frames)    # trailing emit: the final count is never lost

    def on_setting_mirror(key, value) -> None:
        if key == "mirror" and isinstance(value, bool):
            mirror["on"] = value
            push_state()                   # always answered, even if unchanged (like the session)

    server.setting.connect(on_setting_mirror)
    server.camera_source_requested.connect(on_camera_source_requested)
    server.camera_frame.connect(on_camera_frame)

    def stream_watch() -> None:
        if streaming() != last["stream"]:
            push_state()

    watch = QTimer()
    watch.timeout.connect(stream_watch)
    watch.start(250)

    def on_preview_requested(on: bool) -> None:
        emit({"event": "set", "key": "preview", "value": bool(on)})
        gate.request(on)
        push_state()

    def on_connected_gate(up: bool) -> None:
        stale = last["preview"] or last["stream"]
        gate.reset()
        if stale:
            push_state()                  # a new / lost client starts with preview off (the cached state said on)

    server.preview_requested.connect(on_preview_requested)
    server.connected_changed.connect(on_connected_gate)

    emit({"port": port, "code": code})

    cmds: "queue.Queue[str]" = queue.Queue()

    def reader():
        for line in sys.stdin:
            cmds.put(line.rstrip("\n"))
        cmds.put("quit")

    threading.Thread(target=reader, daemon=True).start()

    def do_insert(text: str, submit: bool = False) -> None:
        res = backend.deliver(text, submit=True) if submit else backend.deliver(text)
        emit({"event": "insert_result", "ok": bool(res.ok), "backend": res.method, "detail": res.detail})

    def handle(line: str) -> bool:
        cmd, _, rest = line.partition(" ")
        if cmd == "insert":
            threading.Thread(target=do_insert, args=(unescape(rest),), daemon=True).start()
        elif cmd == "insertsubmit":
            threading.Thread(target=do_insert, args=(unescape(rest), True), daemon=True).start()
        elif cmd == "state":
            push_state(rest.strip() == "submit")
            emit({"event": "state_pushed"})
        elif cmd == "allow_preview":
            gate.set_allowed(rest.strip() == "1")
            push_state()
            emit({"event": "allow_preview", "value": gate.allowed})
        elif cmd == "allow_browser_camera":
            cam["allowed"] = rest.strip() == "1"
            if not cam["allowed"]:
                set_source("local")
            push_state()
            emit({"event": "allow_browser_camera", "value": cam["allowed"], "camera_source": cam["source"]})
        elif cmd == "camera_source":
            want = rest.strip()
            ok = want in ("local", "browser") and set_source(want)
            push_state()
            emit({"event": "camera_source", "value": cam["source"], "ok": bool(ok)})
        elif cmd == "mirror":
            mirror["on"] = rest.strip() == "1"
            push_state()
            emit({"event": "mirror", "value": mirror["on"]})
        elif cmd == "dump_frame":
            data = cam["jpeg"]
            w = h = 0
            if data:
                import cv2
                import numpy as np
                with open(rest.strip(), "wb") as fh:
                    fh.write(data)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    h, w = img.shape[:2]
            emit({"event": "frame_dumped", "bytes": len(data or b""), "width": w, "height": h,
                  **({} if data else {"error": "no_frame"})})
        elif cmd == "frame":
            gate.encoder.reset()
            jpeg = None if browser_mode() else gate.jpeg(synthetic_frame(), mirror["on"], server.is_connected())
            ok = jpeg is not None and server.send_frame(jpeg)
            emit({"event": "frame_sent", "ok": bool(ok), "bytes": len(jpeg) if ok else 0})
        elif cmd == "stream":
            parts = rest.split()
            start_stream(float(parts[0]), float(parts[1]), uncapped=len(parts) > 2 and parts[2] == "uncapped")
        elif cmd == "newcode":
            emit({"event": "code", "code": pairing.new_code()})
        elif cmd == "forget":
            pairing.forget_all()
            ntokens[0] = 0
            emit({"event": "forgotten"})
        elif cmd == "stop":
            server.stop()
            emit({"event": "stopped"})
        elif cmd == "start":
            ok = False
            for _ in range(50):
                ok = server.start(port)
                if ok:
                    break
                app.processEvents()
            emit({"event": "started", "ok": ok, "port": server.port})
        elif cmd == "quit":
            return False
        return True

    stream = {"timer": None}

    def start_stream(fps: float, seconds: float, uncapped: bool = False) -> None:
        import time
        if stream["timer"] is not None:
            return
        frame = camera_frame()
        gate.encoder.encode(frame, mirror["on"])   # warm-up (imports cv2) so it is not counted in the CPU / timing numbers
        gate.encoder.reset()
        saved = gate.encoder.min_interval
        if uncapped:                           # measurement only: lift the encoder cap to find the transport's own ceiling
            gate.encoder.min_interval = 0.0
        st = {"fed": 0, "encoded": 0, "sent": 0, "enc": [], "bytes": 0}
        t0, c0 = time.perf_counter(), time.process_time()
        timer = QTimer()
        timer.setTimerType(Qt.PreciseTimer)

        def tick():
            now = time.perf_counter()
            if now - t0 >= seconds:
                timer.stop()
                stream["timer"] = None
                gate.encoder.min_interval = saved
                wall = now - t0
                enc = st["enc"]
                emit({"event": "stream_done", "fed": st["fed"], "encoded": st["encoded"], "sent": st["sent"],
                      "skipped_bw": st["encoded"] - st["sent"],
                      "enc_ms_avg": round(sum(enc) / len(enc), 2) if enc else 0.0, "enc_ms_max": round(max(enc), 2) if enc else 0.0,
                      "bytes_avg": st["bytes"] // max(1, st["sent"]),
                      "cpu_pct": round(100 * (time.process_time() - c0) / wall, 1), "wall_s": round(wall, 2)})
                return
            st["fed"] += 1
            a = time.perf_counter()
            jpeg = None if browser_mode() else gate.jpeg(frame, mirror["on"], server.is_connected())
            if jpeg is not None:
                st["enc"].append((time.perf_counter() - a) * 1000.0)
                st["encoded"] += 1
                if server.send_frame(jpeg):
                    st["sent"] += 1
                    st["bytes"] += len(jpeg)

        timer.timeout.connect(tick)
        timer.start(max(1, round(1000.0 / fps)))
        stream["timer"] = timer

    state = {"run": True}

    def poll():
        while state["run"]:
            try:
                line = cmds.get_nowait()
            except queue.Empty:
                return
            if not handle(line):
                state["run"] = False
                server.stop()
                app.quit()

    t = QTimer()
    t.timeout.connect(poll)
    t.start(20)
    app.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
