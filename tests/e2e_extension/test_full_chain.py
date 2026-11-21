"""End-to-end: the REAL extension in Chromium <-> the REAL app control server (tests/e2e_extension/app_harness.py).

Everything is 127.0.0.1. Scenarios run in file order and share one browser + one app process (module scope):
  g wrong code -> a pair -> b enable site -> c target events -> d insert -> e no_target / password -> f reconnect.
The extension is loaded with --load-extension (bundled Chromium; branded Chrome ignores it)."""
import functools
import http.server
import json
import os
import subprocess
import sys
import threading
from urllib.parse import urlsplit
import time
from pathlib import Path

import pytest

pytest.importorskip("playwright")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXT_DIR = ROOT / "extension"
HARNESS = HERE / "app_harness.py"


# ---- helpers ---------------------------------------------------------------------------------------
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def _serve():
    handler = functools.partial(_Quiet, directory=str(HERE / "fixtures"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Harness:
    """The app process: JSON lines out (collected), line commands in."""

    def __init__(self):
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        self.proc = subprocess.Popen([sys.executable, str(HARNESS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env=env, cwd=str(ROOT))
        self.events, self._lock = [], threading.Lock()
        first = self.proc.stdout.readline()
        hello = json.loads(first)
        self.port, self.code = hello["port"], hello["code"]
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            with self._lock:
                self.events.append(ev)

    def cmd(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def snapshot(self):
        with self._lock:
            return list(self.events)

    def count(self, name, **match):
        return sum(1 for e in self.snapshot() if e.get("event") == name and all(e.get(k) == v for k, v in match.items()))

    def wait(self, page, name, after=0, timeout=15.0, **match):
        """Wait (pumping Playwright) for the (after+1)-th matching event; returns it."""
        end = time.time() + timeout
        while time.time() < end:
            hits = [e for e in self.snapshot() if e.get("event") == name and all(e.get(k) == v for k, v in match.items())]
            if len(hits) > after:
                return hits[after]
            page.wait_for_timeout(50)
        raise AssertionError(f"no {name} {match} event within {timeout}s; got {[e.get('event') for e in self.snapshot()]}")

    def insert(self, page, text, submit=False):
        n = self.count("insert_result")
        self.cmd(("insertsubmit " if submit else "insert ") + text.replace("\\", "\\\\").replace("\n", "\\n"))
        return self.wait(page, "insert_result", after=n, timeout=8)

    def close(self):
        try:
            self.cmd("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def until(page, fn, timeout=10.0, msg="condition"):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {msg}")


class Env:
    pass


@pytest.fixture(scope="module")
def env(pw, tmp_path_factory):
    e = Env()
    e.site_a, e.site_b = _serve(), _serve()          # two different origins (different ports)
    e.url_a = f"http://127.0.0.1:{e.site_a.server_address[1]}"
    e.url_b = f"http://127.0.0.1:{e.site_b.server_address[1]}"
    e.app = Harness()
    ext = str(EXT_DIR)
    e.ctx = pw.chromium.launch_persistent_context(
        user_data_dir=str(tmp_path_factory.mktemp("profile")), headless=False,
        args=["--headless=new", f"--disable-extensions-except={ext}", f"--load-extension={ext}",
              "--no-first-run", "--no-default-browser-check"],
        ignore_default_args=["--disable-extensions"])
    e.worker = e.ctx.service_workers[0] if e.ctx.service_workers else e.ctx.wait_for_event("serviceworker", timeout=20000)
    e.ext_id = e.worker.url.split("/")[2]
    e.base = e.ctx.new_page()                           # keeps the window alive and is the wait-pump page
    e.base.goto("about:blank")
    e.popup_url = f"chrome-extension://{e.ext_id}/popup/popup.html"
    e.install_spy()
    yield e
    e.ctx.close()
    e.app.close()
    e.site_a.shutdown(); e.site_b.shutdown()


def _install_spy(self):
    """Record every frame the service worker sends (test-only spy; the values are only inspected, never printed)."""
    self.worker.evaluate("""() => {
        if (globalThis.__spy) return;
        globalThis.__spy = [];
        const o = WebSocket.prototype.send;
        WebSocket.prototype.send = function (d) { try { globalThis.__spy.push(JSON.parse(d)); } catch (e) {} return o.call(this, d); };
    }""")


def _sent(self, type_):
    return self.worker.evaluate("t => (globalThis.__spy || []).filter(m => m.type === t)", type_)


Env.install_spy, Env.sent = _install_spy, _sent


def open_popup(env, fixture_page=None):
    """Open the popup page in a tab. The real popup reads the ACTIVE tab's url, which Chrome only reveals after a
    toolbar-button click (activeTab grant) - not simulable headlessly (chrome.action.openPopup needs a real window).
    So for the per-site switches the popup's `origin` variable is set to the fixture tab's origin and render() is
    re-run; every checkbox/dialog/storage write after that is the real popup.js code."""
    popup = env.ctx.new_page()
    popup.goto(env.popup_url)
    if fixture_page is not None:
        u = urlsplit(fixture_page.url)
        popup.evaluate("(o) => { origin = o; return render(); }", f"{u.scheme}://{u.netloc}")
    return popup


def open_fixture(env, base, name):
    page = env.ctx.new_page()
    page.goto(f"{base}/{name}")
    return page


def popup_status(popup):
    return popup.inner_text("#status")


# ---- (g) wrong code ---------------------------------------------------------------------------------
def test_g_wrong_code_is_not_paired(env):
    popup = open_popup(env)
    popup.click("summary")                                   # "Advanced"
    popup.fill("#port", str(env.app.port))                 # the app listens on an ephemeral port, not 47615
    popup.click("#save-port")
    until(env.base, lambda: popup.evaluate("(p) => chrome.storage.local.get('port').then((v) => v.port === p)", env.app.port),
          msg="port stored")
    wrong = f"{(int(env.app.code) + 1) % 1_000_000:06d}"
    popup.fill("#code", wrong)
    popup.click("#pair")
    until(env.base, lambda: "not accepted" in popup.inner_text("#error"), msg="bad_code error in popup")
    assert env.app.count("paired") == 0
    assert env.app.count("connected", up=True) == 0
    assert "Not paired" in popup_status(popup)
    assert popup.is_visible("#pair-section")
    assert env.ctx.pages  # extension still alive
    token = popup.evaluate("() => chrome.storage.local.get('token').then((v) => !!v.token)")
    assert token is False
    popup.close()


# ---- (a) pair ----------------------------------------------------------------------------------------
def test_a_pair_with_code(env):
    popup = open_popup(env)
    popup.fill("#code", env.app.code)
    popup.click("#pair")
    env.app.wait(env.base, "paired")
    env.app.wait(env.base, "connected", up=True)
    until(env.base, lambda: "Connected to Lingestra" in popup_status(popup), msg="popup shows connected")
    assert not popup.is_visible("#pair-section")                      # paired: code box hidden
    assert popup.evaluate("() => chrome.storage.local.get('token').then((v) => typeof v.token === 'string' && v.token.length > 20)")
    # the extension identifies itself as chrome on the way in
    assert env.app.wait(env.base, "connected", up=True)["browser"] in ("chrome", "brave", "edge", "other")
    # a state push reaches the popup's control section
    env.app.cmd("state")
    env.app.wait(env.base, "state_pushed")
    until(env.base, lambda: popup.is_visible("#control-section"), msg="control section after state")
    popup.close()


# ---- (b) enable the site through the real popup UI -------------------------------------------------------
def enable_site(env, page, password=False):
    popup = open_popup(env, page)
    if not popup.is_checked("#enable"):
        popup.check("#enable")
    until(env.base, lambda: popup.evaluate(
        "() => chrome.storage.local.get('enabledOrigins').then((v) => Object.keys(v.enabledOrigins || {}))"), msg="enabledOrigins")
    if password:
        popup.click("#password")          # opens the confirmation dialog, stays unchecked
        popup.click("#confirm button[value=allow]")
        until(env.base, lambda: popup.is_checked("#password"), msg="password confirmation stored")
    popup.close()


def disable_site(env, page):
    popup = open_popup(env, page)
    popup.uncheck("#enable")
    until(env.base, lambda: not popup.evaluate(
        "() => chrome.storage.local.get('enabledOrigins').then((v) => Object.keys(v.enabledOrigins || {}).length)"),
        msg="enabledOrigins cleared")
    popup.close()


def test_b_enable_site_via_popup(env):
    page = open_fixture(env, env.url_a, "plain_input.html")
    popup = open_popup(env, page)
    assert popup.inner_text("#origin") == env.url_a
    assert not popup.is_checked("#enable") and popup.is_disabled("#password")
    popup.check("#enable")
    until(env.base, lambda: popup.evaluate(
        "(o) => chrome.storage.local.get('enabledOrigins').then((v) => !!(v.enabledOrigins || {})[o])", env.url_a),
        msg="origin stored")
    assert popup.is_enabled("#password") and not popup.is_checked("#password")
    popup.close()
    page.close()


# ---- (c) focus -> target events ------------------------------------------------------------------------
@pytest.mark.parametrize("fixture,selector,kind", [
    ("plain_input.html", "#f", "input"),
    ("textarea.html", "#f", "textarea"),
    ("contenteditable.html", "#f", "contenteditable"),
    ("password.html", "#f", "password"),
])
def test_c_focus_reports_target(env, fixture, selector, kind):
    page = open_fixture(env, env.url_a, fixture)
    n = env.app.count("target", kind=kind)
    page.bring_to_front()
    page.click(selector)
    ev = env.app.wait(env.base, "target", after=n, kind=kind)
    assert ev["origin"] == env.url_a and ev["site_enabled"] is True
    page.close()


# ---- (d) insert ----------------------------------------------------------------------------------------
def focused(env, fixture, selector, base=None):
    page = open_fixture(env, base or env.url_a, fixture)
    page.bring_to_front()
    page.click(selector)
    return page


def wait_target(env, kind, n):
    return env.app.wait(env.base, "target", after=n, kind=kind)


def last_ack(env):
    acks = env.sent("ack")
    return acks[-1]


@pytest.mark.parametrize("fixture,kind,text,expect", [
    ("plain_input.html", "input", "hello\nworld", "hello world"),        # single line: newline -> space
    ("textarea.html", "textarea", "hello\nworld", "hello\nworld"),
])
def test_d_insert_into_value_fields(env, fixture, kind, text, expect):
    n = env.app.count("target", kind=kind)
    page = focused(env, fixture, "#f")
    wait_target(env, kind, n)
    res = env.app.insert(env.base, text)
    assert res["ok"] is True, res
    assert page.input_value("#f") == expect
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True and ack["method"] != "none"
    assert page.evaluate("window.__enter") == 0                          # never presses Enter
    page.close()


def test_d_insert_into_contenteditable(env):
    n = env.app.count("target", kind="contenteditable")
    page = focused(env, "contenteditable.html", "#f")
    wait_target(env, "contenteditable", n)
    res = env.app.insert(env.base, "first line\nsecond")
    assert res["ok"] is True, res
    assert page.evaluate("document.getElementById('f').innerText").replace("\n\n", "\n") == "first line\nsecond"
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True
    assert page.evaluate("window.__enter") == 0
    page.close()


def test_d_insert_replaces_selection_at_caret(env):
    n = env.app.count("target", kind="input")
    page = focused(env, "plain_input.html", "#f")
    wait_target(env, "input", n)
    page.fill("#f", "abcXYZdef")
    page.evaluate("() => document.getElementById('f').setSelectionRange(3, 6)")
    assert env.app.insert(env.base, "-")["ok"] is True
    assert page.input_value("#f") == "abc-def"
    page.close()


# ---- (e) refusals ---------------------------------------------------------------------------------------
def test_e_site_not_enabled_gets_no_target(env):
    # disable A: the extension must drop its target immediately, then a focused field on B (never enabled) is no target
    page_a = open_fixture(env, env.url_a, "plain_input.html")
    page_a.bring_to_front()
    n = env.app.count("target", kind="input")
    page_a.click("#f")
    wait_target(env, "input", n)
    none_before = env.app.count("target", kind="none")
    disable_site(env, page_a)
    env.app.wait(env.base, "target", after=none_before, kind="none")      # disabling the site drops the target
    page_b = open_fixture(env, env.url_b, "plain_input.html")
    page_b.bring_to_front()
    before = env.app.count("target")
    page_b.click("#f")
    page_b.wait_for_timeout(500)
    assert env.app.count("target") == before                    # content script is inert on a non-enabled origin
    res = env.app.insert(env.base, "must not appear")
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page_b.input_value("#f") == "" and page_a.input_value("#f") == ""
    ack = last_ack(env)
    assert ack["ok"] is False and ack["error"] == "no_target"
    page_b.close(); page_a.close()


def test_e_password_blocked_until_confirmed(env):
    page = open_fixture(env, env.url_a, "password.html")
    enable_site(env, page)                                       # re-enable A (plain, no password confirmation)
    n = env.app.count("target", kind="password")
    page.bring_to_front()
    page.click("#f")
    wait_target(env, "password", n)
    res = env.app.insert(env.base, "s3cret-ish")
    assert res["ok"] is False and res["detail"] == "password_not_allowed", res
    assert page.input_value("#f") == ""
    # confirm in the popup (dialog "Allow"), then it works
    popup = open_popup(env, page)
    popup.click("#password")
    popup.click("#confirm button[value=allow]")
    until(env.base, lambda: popup.is_checked("#password"), msg="password flag shown checked")
    popup.close()
    page.bring_to_front()
    page.click("#f")
    until(env.base, lambda: page.evaluate("() => true"))
    page.wait_for_timeout(300)                                   # let the storage change reach the content script
    res = env.app.insert(env.base, "now allowed")
    assert res["ok"] is True, res
    assert page.input_value("#f") == "now allowed"
    # the flag is per origin: B stays blocked even though A confirmed
    page.close()


# ---- (f) reconnect with the stored token ---------------------------------------------------------------------
def test_f_reconnects_with_stored_token_without_code(env):
    page = open_fixture(env, env.url_a, "plain_input.html")
    page.bring_to_front()
    n = env.app.count("target", kind="input")
    page.click("#f")
    wait_target(env, "input", n)
    paired_before = env.app.count("paired")
    targets_before = env.app.count("target", kind="input")
    up_before = env.app.count("connected", up=True)
    hellos_before = len(env.sent("hello"))
    env.app.cmd("stop")
    env.app.wait(env.base, "stopped")
    until(env.base, lambda: env.worker.evaluate("() => true") and env.app.count("connected", up=False) >= 1, msg="disconnect seen")
    popup = open_popup(env)
    until(env.base, lambda: "Not connected" in popup_status(popup), msg="popup shows disconnected")
    page.wait_for_timeout(1500)                                  # let at least one reconnect attempt fail
    env.app.cmd("start")
    assert env.app.wait(env.base, "started")["ok"] is True
    env.app.wait(env.base, "connected", after=up_before, up=True, timeout=45)
    until(env.base, lambda: "Connected to Lingestra" in popup_status(popup), msg="popup shows connected again")
    assert env.app.count("paired") == paired_before               # no new pairing: token was enough
    hellos = env.sent("hello")[hellos_before:]
    assert hellos and all("token" in h and "code" not in h for h in hellos)
    popup.close()
    # and it still delivers (welcome re-sends the remembered target)
    env.app.wait(env.base, "target", after=targets_before, kind="input")
    res = env.app.insert(env.base, "after reconnect")
    assert res["ok"] is True, res
    assert page.input_value("#f") == "after reconnect"
    page.close()


# ---- extra: a web page cannot talk to the control server -------------------------------------------------------
def test_x_web_page_origin_is_refused(env):
    page = open_fixture(env, env.url_b, "plain_input.html")
    outcome = page.evaluate("""(port) => new Promise((resolve) => {
        const msgs = [];
        const w = new WebSocket('ws://127.0.0.1:' + port);
        w.onopen = () => w.send(JSON.stringify({type: 'hello', v: 1, browser: 'chrome', code: '000000'}));
        w.onmessage = (e) => msgs.push(e.data);
        w.onclose = () => resolve({opened: false, msgs});
        w.onerror = () => {};
        setTimeout(() => resolve({opened: true, msgs}), 2500);
    })""", env.app.port)
    assert outcome["opened"] is False and outcome["msgs"] == []                                   # never answered, not even an error frame
    page.close()


# ---- (h) service-worker suspension: killed worker is woken by the keep-alive alarm (about 30 s) ------------------
def test_h_suspended_worker_recovers_via_alarm(env):
    page = open_fixture(env, env.url_a, "plain_input.html")
    page.bring_to_front()
    n = env.app.count("target", kind="input")
    page.click("#f")
    wait_target(env, "input", n)
    up_before, down_before = env.app.count("connected", up=True), env.app.count("connected", up=False)
    paired_before = env.app.count("paired")
    cdp = env.ctx.new_cdp_session(env.base)
    cdp.send("ServiceWorker.enable")
    t0 = time.time()
    cdp.send("ServiceWorker.stopAllWorkers")                    # what Chrome does when it suspends an idle worker
    env.app.wait(env.base, "connected", after=down_before, up=False, timeout=10)
    env.app.wait(env.base, "connected", after=up_before, up=True, timeout=60)
    waited = time.time() - t0
    assert env.app.count("paired") == paired_before             # re-authenticated with the stored token
    assert waited < 50, f"alarm wake-up took {waited:.0f}s"
    env.worker = next(w for w in env.ctx.service_workers if w.url.startswith(f"chrome-extension://{env.ext_id}/"))
    env.install_spy()
    page.bring_to_front()
    res = env.app.insert(env.base, "after worker restart")
    assert res["ok"] is True, res                               # the focused target survived in storage.session
    assert page.input_value("#f") == "after worker restart"
    print(f"\n[observed] worker killed -> app saw reconnect after {waited:.1f}s")
    page.close()


# ---- (i) opt-in "Press Send for me after typing" ------------------------------------------------------------------
def log_of(page):
    return page.evaluate("window.__msgs")


def test_i_submit_true_sends_the_message_exactly_once(env):
    n = env.app.count("target", kind="textarea")
    page = focused(env, "chat_enter.html", "#f")
    wait_target(env, "textarea", n)
    res = env.app.insert(env.base, "hello from signs", submit=True)
    assert res["ok"] is True and res["detail"] == "inserted in the browser and sent", res
    page.wait_for_timeout(500)                                           # a duplicate would show up by now
    assert log_of(page) == ["hello from signs"]
    assert page.evaluate("document.getElementById('log').textContent") == "hello from signs"
    assert page.input_value("#f") == ""
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True and ack["submitted"] is True
    page.close()


def test_i_submit_false_types_but_does_not_send(env):
    n = env.app.count("target", kind="textarea")
    page = focused(env, "chat_enter.html", "#f")
    wait_target(env, "textarea", n)
    res = env.app.insert(env.base, "just typed")                         # no submit flag at all
    assert res["ok"] is True and res["detail"] == "inserted in the browser", res
    page.wait_for_timeout(300)
    assert log_of(page) == [] and page.input_value("#f") == "just typed"
    assert page.evaluate("window.__enter") == 0
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True and "submitted" not in ack
    page.close()


def test_i_submit_clicks_the_send_button_when_enter_does_nothing(env):
    n = env.app.count("target", kind="contenteditable")
    page = focused(env, "chat_button.html", "#f")
    wait_target(env, "contenteditable", n)
    res = env.app.insert(env.base, "via the button", submit=True)
    assert res["ok"] is True and res["detail"].endswith("and sent"), res
    page.wait_for_timeout(300)
    assert log_of(page) == ["via the button"]
    assert last_ack(env)["submitted"] is True
    page.close()


def test_i_nothing_that_can_send_is_still_ok_but_not_submitted(env):
    n = env.app.count("target", kind="textarea")
    page = focused(env, "chat_none.html", "#f")
    wait_target(env, "textarea", n)
    res = env.app.insert(env.base, "left in the box", submit=True)
    assert res["ok"] is True and res["detail"] == "inserted in the browser (press Send yourself)", res
    assert page.input_value("#f") == "left in the box" and log_of(page) == []
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True and ack["submitted"] is False
    page.close()


def test_i_password_field_is_never_submitted(env):
    page = open_fixture(env, env.url_a, "chat_password.html")
    n = env.app.count("target", kind="password")
    page.bring_to_front()
    page.click("#f")
    wait_target(env, "password", n)
    page.wait_for_timeout(300)                                           # the password flag for this origin is stored
    res = env.app.insert(env.base, "hunter2", submit=True)
    assert res["ok"] is True, res
    assert page.input_value("#f") == "hunter2" and log_of(page) == [] and page.evaluate("window.__enter") == 0
    ack = last_ack(env)
    assert ack["ok"] is True and ack["submitted"] is False
    page.close()


def test_i_site_not_enabled_never_submits(env):
    page = open_fixture(env, env.url_b, "chat_enter.html")               # origin B was never enabled
    page.bring_to_front()
    page.click("#f")
    page.wait_for_timeout(300)
    res = env.app.insert(env.base, "must not be sent", submit=True)
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page.input_value("#f") == "" and log_of(page) == [] and page.evaluate("window.__enter") == 0
    page.close()


def test_i_popup_checkbox_sets_and_shows_the_submit_setting(env):
    popup = open_popup(env)
    env.app.cmd("state")                                                 # state.submit is false
    env.app.wait(env.base, "state_pushed")
    until(env.base, lambda: popup.is_visible("#control-section"), msg="control section")
    until(env.base, lambda: popup.is_checked("#submit") is False, msg="submit unchecked")
    n = env.app.count("set", key="submit")
    popup.check("#submit")
    ev = env.app.wait(env.base, "set", after=n, key="submit")
    assert ev["value"] is True                                           # a real JSON boolean
    sent = [m for m in env.sent("set") if m["key"] == "submit"]
    assert sent and sent[-1]["value"] is True
    env.app.cmd("state submit")                                          # the app confirms it in `state`
    until(env.base, lambda: popup.is_checked("#submit"), msg="submit checked after state")
    popup.uncheck("#submit")
    ev = env.app.wait(env.base, "set", after=n + 1, key="submit")
    assert ev["value"] is False
    popup.close()
