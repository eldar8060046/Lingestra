"""Browser-extension protocol (docs/extension_protocol.md): parsing, validation, builders and pairing. Qt-free."""
import hashlib
import json

from lingestra.control import protocol as P
from lingestra.control.pairing import CODE_TTL_S, LOCKOUT_S, MAX_FAILURES, PairingManager


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---- protocol
def test_constants_follow_the_contract():
    assert P.MAX_FRAME == 65536 and P.DEFAULT_PORT == 47615 and P.PROTOCOL_VERSION == 1
    assert P.ORIGIN_PREFIXES == ("chrome-extension://", "moz-extension://")


def test_origin_allowed_only_for_extensions():
    assert P.origin_allowed("chrome-extension://abcdef")
    assert P.origin_allowed("moz-extension://1234-5678")
    for bad in ("", None, "https://example.com", "http://localhost:3000", "null", "file://", "chrome://x",
                "evil-chrome-extension://a", " chrome-extension://a", 5):
        assert not P.origin_allowed(bad), bad


def test_parse_frame_accepts_objects_with_a_type_only():
    assert P.parse_frame('{"type":"hello","v":1}') == {"type": "hello", "v": 1}
    assert P.parse_frame(b'{"type":"cmd","name":"skip"}')["name"] == "skip"
    for bad in ("", "not json", "[]", "5", '"x"', "{}", '{"type":5}', '{"type":null}', b"\xff\xfe", None, 12):
        assert P.parse_frame(bad) is None, bad


def test_parse_frame_drops_oversized_frames():
    ok = json.dumps({"type": "x", "pad": "a" * (P.MAX_FRAME - 40)})
    assert len(ok) <= P.MAX_FRAME and P.parse_frame(ok) is not None
    assert P.parse_frame(json.dumps({"type": "x", "pad": "a" * P.MAX_FRAME})) is None
    assert P.parse_frame(("{\"type\":\"x\",\"p\":\"" + "é" * (P.MAX_FRAME // 2 + 10) + "\"}")) is None   # bytes, not chars
    assert P.parse_frame(b"{" + b" " * P.MAX_FRAME + b"}") is None


def test_validate_hello():
    assert P.validate_hello({"v": 1, "browser": "chrome", "code": "123456"}) == ("chrome", "code", "123456")
    assert P.validate_hello({"v": 1, "browser": "firefox", "token": "tok"}) == ("firefox", "token", "tok")
    assert P.validate_hello({"v": 1, "browser": "netscape", "token": "tok"})[0] == "other"
    for bad in ({"v": 2, "code": "1"}, {"code": "1"}, {"v": True, "code": "1"}, {"v": 1},
                {"v": 1, "code": "1", "token": "t"}, {"v": 1, "code": 123456}, {"v": 1, "token": ""},
                {"v": 1, "code": "1" * 40}):
        assert P.validate_hello(bad) is None, bad


def test_validate_ack_cmd_set_target():
    assert P.validate_ack({"id": 3, "ok": True, "method": "input-event", "verified": True})["id"] == 3
    assert P.validate_ack({"id": 3, "ok": False, "error": "no_target"})["error"] == "no_target"
    for bad in ({"id": "3", "ok": True}, {"id": True, "ok": True}, {"id": 1, "ok": "yes"},
                {"id": 1, "ok": True, "method": "magic"}, {"ok": True}):
        assert P.validate_ack(bad) is None, bad
    assert P.validate_cmd({"name": "clear"}) == ("clear", "")
    assert P.validate_cmd({"name": "pick", "label": "water"}) == ("pick", "water")
    assert P.validate_cmd({"name": "pick"}) is None and P.validate_cmd({"name": "pick", "label": "  "}) is None
    assert P.validate_cmd({"name": "rm -rf"}) is None and P.validate_cmd({"name": "skip", "label": 5}) is None
    assert P.validate_set({"key": "delivery", "value": "browser"}) == ("delivery", "browser")
    assert P.validate_set({"key": "meta_mode", "value": "inline"}) == ("meta_mode", "inline")
    assert P.validate_set({"key": "send_policy", "value": "manual"}) == ("send_policy", "manual")
    for bad in ({"key": "delivery", "value": "fax"}, {"key": "port", "value": "1"}, {"key": "delivery"},
                {"key": "delivery", "value": ["browser"]}):
        assert P.validate_set(bad) is None, bad
    assert P.validate_target({"origin": "https://a.b", "kind": "input", "site_enabled": True}) == {
        "origin": "https://a.b", "kind": "input", "site_enabled": True}
    assert P.validate_target({"origin": "x", "kind": "video", "site_enabled": True}) is None
    assert len(P.validate_target({"origin": "o" * 5000, "kind": "none", "site_enabled": False})["origin"]) <= 300


def test_builders_match_the_tables():
    assert P.paired("t") == {"type": "paired", "token": "t"}
    assert P.welcome() == {"type": "welcome", "v": 1, "app": "Lingestra"}
    assert P.error("bad_code", "m") == {"type": "error", "code": "bad_code", "message": "m"}
    assert P.error("weird")["code"] == "bad_frame"
    assert P.insert(4, "a\nb") == {"type": "insert", "id": 4, "text": "a\nb"}
    st = P.state("browser", "newline", "auto", "hello wor", [("world", 0.71234)], "unsure")
    assert st == {"type": "state", "delivery": "browser", "meta_mode": "newline", "send_policy": "auto", "submit": False,
                  "partial": "hello wor", "suggestions": [{"label": "world", "confidence": 0.712}], "status": "unsure",
                  "preview_allowed": False, "preview": False,
                  "camera_source": "local", "browser_camera_allowed": False, "camera_stream": False,
                  "mirror": True}
    assert P.state(status="bogus")["status"] == "ready"
    assert json.loads(P.dumps(st)) == st


# ---- pairing
def test_code_is_six_digits_and_expires_after_five_minutes():
    clk = Clock(); pm = PairingManager(clock=clk)
    code = pm.new_code()
    assert len(code) == 6 and code.isdigit() and pm.current_code() == code
    clk.t += CODE_TTL_S - 1
    assert pm.current_code() == code
    clk.t += 2
    assert pm.current_code() is None and not pm.check_code(code)


def test_codes_differ_and_stay_six_digits():
    pm = PairingManager(clock=Clock())
    codes = {pm.new_code() for _ in range(60)}
    assert len(codes) > 30 and all(len(c) == 6 and c.isdigit() for c in codes)


def test_code_is_single_use():
    pm = PairingManager(clock=Clock()); code = pm.new_code()
    assert pm.check_code(code) is True
    assert pm.check_code(code) is False and pm.current_code() is None


def test_wrong_code_is_refused_and_does_not_burn_the_real_one():
    pm = PairingManager(clock=Clock()); code = pm.new_code()
    wrong = "000000" if code != "000000" else "111111"
    assert pm.check_code(wrong) is False and pm.check_code("") is False and pm.check_code(None) is False
    assert pm.check_code(code) is True


def test_five_failures_lock_for_sixty_seconds():
    clk = Clock(); pm = PairingManager(clock=clk); code = pm.new_code()
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(MAX_FAILURES):
        assert not pm.locked()
        assert pm.check_code(wrong) is False
    assert pm.locked()
    assert pm.check_code(code) is False                     # even the right code is refused while locked
    clk.t += LOCKOUT_S - 1
    assert pm.locked()
    clk.t += 2
    assert not pm.locked() and pm.check_code(code) is True


def test_bad_tokens_count_towards_the_lockout_and_success_resets():
    pm = PairingManager(clock=Clock()); tok = pm.issue_token()
    for _ in range(MAX_FAILURES - 1):
        assert pm.verify_token("nope") is False
    assert pm.verify_token(tok) is True                     # a success resets the counter
    for _ in range(MAX_FAILURES - 1):
        pm.verify_token("nope")
    assert not pm.locked()
    pm.verify_token("nope")
    assert pm.locked() and pm.verify_token(tok) is False


def test_token_is_url_safe_32_bytes_and_only_the_hash_is_kept():
    pm = PairingManager(clock=Clock())
    tok = pm.issue_token()
    assert len(tok) == 43 and all(c.isalnum() or c in "-_" for c in tok)          # 32 bytes, base64url, no padding
    exported = pm.export_hashes()
    assert exported == [hashlib.sha256(tok.encode()).hexdigest()]
    assert tok not in json.dumps(exported) and tok not in repr(vars(pm))
    assert pm.verify_token(tok) and not pm.verify_token(tok + "x") and not pm.verify_token("") and not pm.verify_token(None)
    assert pm.issue_token() != tok


def test_forget_all_and_import_export_roundtrip():
    clk = Clock(); a = PairingManager(clock=clk); t1, t2 = a.issue_token(), a.issue_token()
    b = PairingManager(clock=clk, hashes=a.export_hashes())
    assert b.verify_token(t1) and b.verify_token(t2) and b.has_tokens()
    b.forget_all()
    assert not b.verify_token(t1) and not b.has_tokens() and b.export_hashes() == []
    c = PairingManager(clock=clk); c.import_hashes(["nothex", "A" * 64, 5, None, hashlib.sha256(b"x").hexdigest()] * 2)
    assert c.export_hashes() == [hashlib.sha256(b"x").hexdigest()]      # malformed / duplicate entries are dropped


# ---- opt-in submit ("Press Send for me after typing")
def test_insert_carries_submit_only_when_true():
    assert P.insert(4, "hi") == {"type": "insert", "id": 4, "text": "hi"}                       # default: no key
    assert P.insert(4, "hi", False) == {"type": "insert", "id": 4, "text": "hi"}
    assert P.insert(4, "hi", True) == {"type": "insert", "id": 4, "text": "hi", "submit": True}
    assert "submit" not in P.insert(4, "hi", "yes")                                              # only a real True counts


def test_state_carries_submit_default_off():
    assert P.state()["submit"] is False
    assert P.state(submit=True)["submit"] is True and P.state(submit="yes")["submit"] is False


def test_ack_submitted_is_optional_and_boolean():
    assert P.validate_ack({"id": 1, "ok": True, "method": "input-event", "verified": True})["submitted"] is False
    assert P.validate_ack({"id": 1, "ok": True, "method": "input-event", "verified": True, "submitted": True})["submitted"] is True
    assert P.validate_ack({"id": 1, "ok": True, "submitted": "yes"}) is None
    assert P.validate_ack({"id": 1, "ok": True, "submitted": 1}) is None


def test_set_submit_accepts_only_json_booleans():
    assert P.validate_set({"key": "submit", "value": True}) == ("submit", True)
    assert P.validate_set({"key": "submit", "value": False}) == ("submit", False)
    for bad in ({"key": "submit", "value": "true"}, {"key": "submit", "value": 1}, {"key": "submit"},
                {"key": "submit", "value": None}, {"key": "delivery", "value": True}):
        assert P.validate_set(bad) is None, bad


def test_set_mirror_accepts_only_json_booleans():
    assert P.validate_set({"key": "mirror", "value": True}) == ("mirror", True)
    assert P.validate_set({"key": "mirror", "value": False}) == ("mirror", False)
    for bad in ({"key": "mirror", "value": "true"}, {"key": "mirror", "value": 1}, {"key": "mirror", "value": 0},
                {"key": "mirror"}, {"key": "mirror", "value": None}, {"key": "mirror", "value": ["x"]}):
        assert P.validate_set(bad) is None, bad


def test_state_carries_mirror_default_on_and_strict_bool():
    assert P.state()["mirror"] is True                      # the app's Mirror setting defaults to on
    assert P.state(mirror=False)["mirror"] is False and P.state(mirror=True)["mirror"] is True
    assert P.state(mirror="yes")["mirror"] is False and P.state(mirror=1)["mirror"] is False


def test_validate_target_accepts_via_and_preset():
    base = {"origin": "https://meet.google.com", "kind": "textarea", "site_enabled": True}
    assert P.validate_target({**base, "via": "pinned"})["via"] == "pinned"
    assert P.validate_target({**base, "via": "preset", "preset": "Google Meet"}) == {
        **base, "via": "preset", "preset": "Google Meet"}
    assert P.validate_target({**base, "via": "focus"})["via"] == "focus"
    assert P.validate_target({**base, "preset": "x" * 40})["preset"] == "x" * 40      # 40 is still fine


def test_validate_target_invalid_via_becomes_focus_and_never_crashes():
    base = {"origin": "https://a.b", "kind": "input", "site_enabled": True}
    for bad in ("bogus", "", None, 3, ["pinned"], {"v": "preset"}):
        out = P.validate_target({**base, "via": bad})
        assert out is not None and out["via"] == "focus", bad


def test_validate_target_drops_bad_or_long_preset():
    base = {"origin": "https://a.b", "kind": "input", "site_enabled": True}
    for bad in ("x" * 41, 5, None, ["Meet"], {"n": "Meet"}, ""):
        out = P.validate_target({**base, "preset": bad})
        assert out is not None and "preset" not in out, bad
    assert "via" not in P.validate_target({**base, "preset": "x" * 41})   # dropping preset does not invent via


def test_validate_target_missing_new_fields_keeps_the_old_shape():
    out = P.validate_target({"origin": "https://a.b", "kind": "input", "site_enabled": True})
    assert out == {"origin": "https://a.b", "kind": "input", "site_enabled": True}   # no via, no preset
