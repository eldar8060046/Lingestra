"""Wire format of the browser-extension protocol (docs/extension_protocol.md). Qt-free, pure functions.
Message text is never logged here."""
from __future__ import annotations

import json

PROTOCOL_VERSION = 1
DEFAULT_PORT = 47615
MAX_FRAME = 65536                       # bytes; bigger text frames are dropped
MAX_CAMERA_FRAME = 256 * 1024           # bytes; one camera JPEG from the browser (Phase 3b, binary messages only)
ORIGIN_PREFIXES = ("chrome-extension://", "moz-extension://")
BROWSERS = ("chrome", "edge", "brave", "firefox", "other")
CMD_NAMES = ("undo_last_word", "clear", "send_now", "pick", "skip", "retry")
ACK_METHODS = ("input-event", "exec-command", "paste-event", "value-setter", "none")
SET_VALUES = {"delivery": ("clipboard", "browser"),
              "meta_mode": ("off", "newline", "inline"),
              "send_policy": ("off", "auto", "manual"),
              "camera_source": ("local", "browser")}   # 'browser': the browser owns the camera (Phase 3b)
BOOL_SETTINGS = ("submit", "preview", "mirror")   # 'Press Send for me after typing' / 'show my camera in the panel' / the app's 'Mirror my camera' (JSON booleans)
TARGET_KINDS = ("input", "textarea", "contenteditable", "password", "none")
STATUSES = ("ready", "listening", "unsure", "sending")
ERROR_CODES = ("bad_code", "bad_token", "locked", "bad_frame")
_MAX_LABEL, _MAX_ORIGIN, _MAX_ERR = 200, 300, 200


def origin_allowed(origin) -> bool:
    """Only a browser extension may connect: no Origin, http(s) pages and anything else are refused."""
    return isinstance(origin, str) and origin.startswith(ORIGIN_PREFIXES)


def parse_frame(data) -> dict | None:
    """A JSON object with a string 'type', or None (too big, not JSON, not an object, no type)."""
    try:
        if isinstance(data, (bytes, bytearray)):
            if len(data) > MAX_FRAME:
                return None
            data = bytes(data).decode("utf-8")
        elif not isinstance(data, str) or len(data) > MAX_FRAME or len(data.encode("utf-8")) > MAX_FRAME:
            return None
        msg = json.loads(data)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        return None
    return msg


def dumps(msg: dict) -> str:
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":"))


# ---- validators (client -> app); each returns a cleaned value or None
def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_hello(msg: dict):
    """-> (browser, 'code'|'token', value) or None."""
    if msg.get("v") != PROTOCOL_VERSION or isinstance(msg.get("v"), bool):
        return None
    code, token = msg.get("code"), msg.get("token")
    if (code is None) == (token is None):
        return None
    browser = msg.get("browser")
    browser = browser if browser in BROWSERS else "other"
    if isinstance(code, str) and 0 < len(code) <= 32:
        return browser, "code", code
    if isinstance(token, str) and 0 < len(token) <= 256:
        return browser, "token", token
    return None


def validate_ack(msg: dict):
    """-> {'id', 'ok', 'method', 'verified', 'submitted', 'error'} or None."""
    if not _is_int(msg.get("id")) or not isinstance(msg.get("ok"), bool):
        return None
    method = msg.get("method", "none")
    verified = msg.get("verified", False)
    err = msg.get("error", "")
    submitted = msg.get("submitted", False)
    if (method not in ACK_METHODS or not isinstance(verified, bool) or not isinstance(err, str)
            or not isinstance(submitted, bool)):
        return None
    return {"id": msg["id"], "ok": msg["ok"], "method": method, "verified": verified,
            "submitted": submitted, "error": err[:_MAX_ERR]}


def validate_cmd(msg: dict):
    """-> (name, label) or None; 'pick' needs a label."""
    name, label = msg.get("name"), msg.get("label", "")
    if name not in CMD_NAMES or not isinstance(label, str) or len(label) > _MAX_LABEL:
        return None
    if name == "pick" and not label.strip():
        return None
    return name, (label if name == "pick" else "")


def validate_set(msg: dict):
    """-> (key, value) or None."""
    key, value = msg.get("key"), msg.get("value")
    if key in BOOL_SETTINGS:
        return (key, value) if isinstance(value, bool) else None
    if key not in SET_VALUES or value not in SET_VALUES[key] or not isinstance(value, str):
        return None
    return key, value


TARGET_VIA = ("pinned", "preset", "focus")
_MAX_PRESET = 40


def validate_target(msg: dict):
    """-> {'origin', 'kind', 'site_enabled'} (+ 'via', 'preset' when sent) or None.
    Optional 'via' not one of TARGET_VIA becomes 'focus'; a non-string or over-long 'preset' is dropped."""
    origin, kind, en = msg.get("origin", ""), msg.get("kind"), msg.get("site_enabled", False)
    if not isinstance(origin, str) or kind not in TARGET_KINDS or not isinstance(en, bool):
        return None
    out = {"origin": origin[:_MAX_ORIGIN], "kind": kind, "site_enabled": en}
    if "via" in msg:
        out["via"] = msg["via"] if msg["via"] in TARGET_VIA else "focus"
    preset = msg.get("preset")
    if isinstance(preset, str) and 0 < len(preset) <= _MAX_PRESET:
        out["preset"] = preset
    return out


# ---- builders (app -> client)
def paired(token: str) -> dict:
    return {"type": "paired", "token": token}


def welcome() -> dict:
    return {"type": "welcome", "v": PROTOCOL_VERSION, "app": "Lingestra"}


def error(code: str, message: str = "") -> dict:
    return {"type": "error", "code": code if code in ERROR_CODES else "bad_frame", "message": message}


def insert(id_: int, text: str, submit: bool = False) -> dict:
    msg = {"type": "insert", "id": int(id_), "text": str(text)}
    if submit is True:                  # only ever sent as true; absent means false
        msg["submit"] = True
    return msg


def state(delivery="clipboard", meta_mode="off", send_policy="auto", partial="", suggestions=(), status="ready",
          submit=False, preview_allowed=False, preview=False, camera_source="local", browser_camera_allowed=False,
          camera_stream=False, mirror=True) -> dict:
    sug = [{"label": str(l), "confidence": round(float(c), 3)} for l, c in suggestions]
    return {"type": "state", "delivery": delivery, "meta_mode": meta_mode, "send_policy": send_policy,
            "submit": submit is True, "partial": str(partial), "suggestions": sug, "status": status if status in STATUSES else "ready",
            "preview_allowed": preview_allowed is True, "preview": preview is True,
            "camera_source": camera_source if camera_source in SET_VALUES["camera_source"] else "local",
            "browser_camera_allowed": browser_camera_allowed is True, "camera_stream": camera_stream is True,
            "mirror": mirror is True}


def is_camera_jpeg(data) -> bool:
    """A binary message from the browser that may be a camera frame: bytes, <= 256 KiB, starts with FF D8."""
    return isinstance(data, (bytes, bytearray)) and 4 <= len(data) <= MAX_CAMERA_FRAME and bytes(data[:2]) == b"\xff\xd8"
