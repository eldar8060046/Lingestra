"""End-to-end: the in-page mini dashboard (extension/content/panel.js) in the REAL extension, in Chromium, against the REAL
app control server (app_harness.py). Same loading approach as test_full_chain.py, in its own browser profile + app process.

The panel lives in a CLOSED shadow root, so the tests read it from the content script's own (isolated) JS world over CDP
(window.__lingestraPanel, invisible to the page) and operate it with REAL mouse/keyboard input through Playwright.
Things the harness cannot do yet (arbitrary state, camera frames) are driven through the real background code:
the service worker's open WebSocket gets a message event exactly as if the app had sent it (`inject_state` / `inject_frame`).
Tests that need harness commands `allow_preview` / `frame` are skipped when the harness does not have them."""
import io
import json
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("playwright")

from test_full_chain import (  # noqa: E402  (shared helpers; test functions are NOT imported)
    EXT_DIR, HARNESS, Env, Harness, _serve, disable_site, enable_site, open_fixture, open_popup, until,
)

HARNESS_SRC = Path(HARNESS).read_text()
HAS_PREVIEW_CMDS = "allow_preview" in HARNESS_SRC and '"frame"' in HARNESS_SRC


# ---- fixtures ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def penv(pw, tmp_path_factory):
    e = Env()
    e.site_a, e.site_b = _serve(), _serve()
    e.url_a = f"http://127.0.0.1:{e.site_a.server_address[1]}"
    e.url_b = f"http://127.0.0.1:{e.site_b.server_address[1]}"
    e.app = Harness()
    ext = str(EXT_DIR)
    e.ctx = pw.chromium.launch_persistent_context(
        user_data_dir=str(tmp_path_factory.mktemp("panel_profile")), headless=False,
        args=["--headless=new", f"--disable-extensions-except={ext}", f"--load-extension={ext}",
              "--no-first-run", "--no-default-browser-check"],
        ignore_default_args=["--disable-extensions"])
    e.worker = e.ctx.service_workers[0] if e.ctx.service_workers else e.ctx.wait_for_event("serviceworker", timeout=20000)
    e.ext_id = e.worker.url.split("/")[2]
    e.base = e.ctx.new_page()
    e.base.goto("about:blank")
    e.popup_url = f"chrome-extension://{e.ext_id}/popup/popup.html"
    e.install_spy()
    # test-only: remember the live socket so tests can feed it messages through the REAL onmessage handler
    e.worker.evaluate("""() => {
        const o = WebSocket.prototype.send;
        WebSocket.prototype.send = function (d) { globalThis.__sock = this; return o.call(this, d); };
    }""")
    popup = open_popup(e)
    popup.evaluate("(p) => chrome.storage.local.set({port: p})", e.app.port)
    popup.fill("#code", e.app.code)
    popup.click("#pair")
    e.app.wait(e.base, "paired")
    e.app.wait(e.base, "connected", up=True)
    until(e.base, lambda: e.worker.evaluate("() => !!globalThis.__sock"), msg="socket captured")
    popup.close()
    yield e
    e.ctx.close()
    e.app.close()
    e.site_a.shutdown(); e.site_b.shutdown()


class PanelView:
    """Reads/operates the panel of one page: the closed shadow root is only reachable from the extension's isolated world."""

    def __init__(self, env, page):
        self.env, self.page = env, page
        self.cdp = env.ctx.new_cdp_session(page)
        self.ctxs = {}
        self.frame_id = self.cdp.send("Page.getFrameTree")["frameTree"]["frame"]["id"]
        self.cdp.on("Runtime.executionContextCreated", self._created)
        self.cdp.on("Runtime.executionContextDestroyed", lambda p: self.ctxs.pop(p["executionContextId"], None))
        self.cdp.on("Runtime.executionContextsCleared", lambda p: self.ctxs.clear())
        self.cdp.send("Runtime.enable")

    def _created(self, p):
        c = p["context"]
        aux = c.get("auxData") or {}
        if c.get("origin", "").startswith(f"chrome-extension://{self.env.ext_id}") and aux.get("frameId") == self.frame_id:
            self.ctxs[c["id"]] = c

    def ev(self, js):
        until(self.page, lambda: self.ctxs, timeout=10, msg="extension isolated world")
        cid = list(self.ctxs)[-1]
        res = self.cdp.send("Runtime.evaluate", {
            "expression": "(() => { const Q = (s) => window.__lingestraPanel.root.querySelector(s); "
                          "const QA = (s) => [...window.__lingestraPanel.root.querySelectorAll(s)]; return (" + js + "); })()",
            "contextId": cid, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise AssertionError(res["exceptionDetails"].get("exception", {}).get("description", "eval failed"))
        return res["result"].get("value")

    def present(self):
        return self.page.evaluate("() => document.querySelectorAll('lingestra-panel').length")

    def has_ui(self):
        try:
            return bool(self.ev("!!window.__lingestraPanel"))
        except AssertionError:
            return False

    def rect(self, sel):
        return self.ev(f"(() => {{ const r = Q({json.dumps(sel)}).getBoundingClientRect(); "
                       "return {x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom}; })()")

    def text(self, sel):
        return self.ev(f"Q({json.dumps(sel)}).textContent")

    def hidden(self, sel):
        return self.ev(f"(() => {{ const e = Q({json.dumps(sel)}); return e.hidden || e.getClientRects().length === 0; }})()")

    def attr(self, sel, name):
        return self.ev(f"Q({json.dumps(sel)}).getAttribute({json.dumps(name)})")

    def click(self, sel, nth=None):
        """Real mouse click on the centre of the element (scrolled into view inside the panel first)."""
        i = nth or 0
        r = self.ev(f"(() => {{ const e = QA({json.dumps(sel)})[{i}]; e.scrollIntoView({{block: 'nearest'}}); const r = e.getBoundingClientRect(); "
                    "return {x: r.x, y: r.y, w: r.width, h: r.height}; })()")
        self.page.mouse.click(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2)

    def button(self, label):
        return self.ev(f"(() => {{ const b = QA('button').findIndex(b => b.textContent.trim() === {json.dumps(label)}); return b; }})()")

    def click_button(self, label):
        i = self.button(label)
        assert i >= 0, f"no button {label!r}"
        self.click("button", nth=i)

    def hit_is_panel(self, sel=".panel"):
        r = self.rect(sel)
        return self.page.evaluate("([x, y]) => { const e = document.elementFromPoint(x, y); return !!e && e.tagName === 'LINGESTRA-PANEL'; }",
                                  [r["x"] + r["w"] / 2, r["y"] + 10])

    def paint_count(self):
        return self.ev("window.__lingestraPanel.frames || 0")

    def pixel(self, x, y):
        return self.ev(f"[...Q('canvas').getContext('2d').getImageData({x}, {y}, 1, 1).data]")


def app_allow(env, flag):
    """With the new harness the app itself answers `set preview` with a state push, so the app must agree with what the
    injected states say. Without the harness commands the old harness never pushes state on its own."""
    if HAS_PREVIEW_CMDS:
        n = env.app.count("allow_preview")
        env.app.cmd(f"allow_preview {1 if flag else 0}")
        env.app.wait(env.base, "allow_preview", after=n)


def state_msg(**kw):
    base = dict(type="state", delivery="browser", meta_mode="off", send_policy="manual", submit=False, partial="",
                suggestions=[], status="ready", preview_allowed=False, preview=False)
    base.update(kw)
    return base


def inject_state(env, **kw):
    """Feed a `state` message through the service worker's real socket handler."""
    env.worker.evaluate("m => globalThis.__sock.onmessage({data: JSON.stringify(m)})", state_msg(**kw))


def inject_frame(env, data: bytes):
    env.worker.evaluate("a => globalThis.__sock.onmessage({data: new Uint8Array(a).buffer})", list(data))


def inject_burst(env, data: bytes, count):
    """`count` frames delivered back to back in ONE worker turn (no chance for the panel to finish painting between them)."""
    env.worker.evaluate("([a, n]) => { for (let i = 0; i < n; i++) globalThis.__sock.onmessage({data: new Uint8Array(a).buffer}); }",
                        [list(data), count])


def make_jpeg(left=(220, 20, 20), right=(20, 20, 220)):
    from PIL import Image
    im = Image.new("RGB", (64, 48), left)
    im.paste(right, (32, 0, 64, 48))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def prefs(env, *keys):
    return env.worker.evaluate("k => chrome.storage.local.get(k)", list(keys))


def clear_prefs(env):
    env.worker.evaluate("() => chrome.storage.local.remove(['panelPos', 'panelCollapsed', 'panelHidden'])")


def site_enabled(env, origin):
    return env.worker.evaluate("o => chrome.storage.local.get('enabledOrigins').then(v => !!(v.enabledOrigins || {})[o])", origin)


def open_more(view):
    if view.hidden(".more"):
        view.click(".more-btn")
        until(view.page, lambda: not view.hidden(".more"), msg="settings section open")


def open_panel(env, name="chat_button.html", base=None, more=True, **state):
    """Open a fixture on an enabled site with the panel up and showing the given app state."""
    base = base or env.url_a
    page = env.ctx.new_page()
    page.goto(f"{base}/{name}")
    if not site_enabled(env, base):
        enable_site(env, page)
    page.bring_to_front()
    until(env.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel host")
    view = PanelView(env, page)
    until(page, view.has_ui, msg="panel ui")
    inject_state(env, **state)
    until(page, lambda: view.text(".conn") == "Connected to Lingestra" and not view.hidden(".ctl"), msg="panel shows state")
    if more:
        open_more(view)
    return page, view


def sent_sets(env, key=None):
    return [m for m in env.sent("set") if key is None or m["key"] == key]


def ncmd(env, name):
    return sum(1 for e in env.app.snapshot() if e.get("event") == "cmd" and e.get("name") == name)


def wait_cmd(env, name, after=0, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        hits = [e for e in env.app.snapshot() if e.get("event") == "cmd" and e.get("name") == name]
        if len(hits) > after:
            return hits[after]
        env.base.wait_for_timeout(50)
    raise AssertionError(f"no cmd {name} within {timeout}s")


def sent_cmds(env):
    return env.sent("cmd")


@pytest.fixture(autouse=True)
def _tidy(penv):
    yield
    app_allow(penv, False)
    for p in list(penv.ctx.pages):
        if p is not penv.base and not p.is_closed():
            p.close()
    penv.base.bring_to_front()
    clear_prefs(penv)


# ---- presence ------------------------------------------------------------------------------------------------------
def test_panel_is_inert_on_a_site_that_is_not_enabled(penv):
    page = open_fixture(penv, penv.url_a, "plain_input.html")
    page.bring_to_front()
    page.wait_for_timeout(800)
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    assert page.evaluate("() => document.documentElement.children.length") == 2        # only <head> and <body>


def test_panel_appears_on_enable_only_in_the_top_frame_and_vanishes_on_disable(penv):
    page = open_fixture(penv, penv.url_a, "iframe.html")
    page.bring_to_front()
    page.wait_for_timeout(500)
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    enable_site(penv, page)                                                       # live: the storage watcher reacts
    page.bring_to_front()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel appears")
    page.wait_for_timeout(500)
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1
    frames = [f for f in page.frames if f != page.main_frame]
    assert len(frames) == 1
    assert frames[0].evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0   # none inside the iframe
    disable_site(penv, page)
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel removed")
    enable_site(penv, page)                                                       # leave A enabled for the other tests


def test_panel_is_a_closed_shadow_root_the_page_cannot_see(penv):
    page, view = open_panel(penv)
    info = page.evaluate("() => { const h = document.querySelector('lingestra-panel'); return {shadow: h.shadowRoot, kids: h.children.length}; }")
    assert info["shadow"] is None and info["kids"] == 0
    assert page.evaluate("() => typeof window.__lingestraPanel") == "undefined"      # isolated world: not visible to the page


# ---- state -> UI ---------------------------------------------------------------------------------------------------
def test_state_is_reflected_in_the_panel(penv):
    page, view = open_panel(penv, partial="good morning", status="listening", send_policy="auto", delivery="browser",
                            meta_mode="inline", submit=True, suggestions=[{"label": "hello", "confidence": 0.9}, {"label": "hallo", "confidence": 0.55}])
    until(page, lambda: view.text(".sentence") == "good morning", msg="partial")
    assert view.text(".appstatus") == "Lingestra: Listening"
    labels = view.ev("QA('.pick').map(b => b.textContent)")
    assert labels == ["hello (90%)", "hallo (55%)"]
    assert view.ev("Q('#lg-send_policy').value") == "auto"
    assert view.ev("Q('#lg-delivery').value") == "browser"
    assert view.ev("Q('#lg-meta_mode').value") == "inline"
    assert view.attr(".switch", "aria-checked") == "true"                            # first switch = Press Send for me
    assert not view.hidden(".sugs")
    assert view.text(".target") == "Click a text box on this page first"
    inject_state(penv, partial="", suggestions=[], send_policy="off", delivery="clipboard", meta_mode="newline", submit=False, status="ready")
    until(page, lambda: view.ev("Q('#lg-send_policy').value") == "off" and view.hidden(".sugs"), msg="state update")
    assert view.text(".sentence") == "Nothing yet" and view.text(".appstatus") == "Lingestra: Ready"
    assert view.ev("Q('#lg-meta_mode').value") == "newline" and view.attr(".switch", "aria-checked") == "false"


def test_not_connected_message_when_the_app_is_gone(penv):
    page, view = open_panel(penv)
    penv.app.cmd("stop")
    penv.app.wait(penv.base, "stopped")
    until(page, lambda: view.text(".conn") == "Not connected to Lingestra", timeout=15, msg="disconnected text")
    assert view.hidden(".ctl") and not view.hidden(".offline")
    up = penv.app.count("connected", up=True)
    penv.app.cmd("start")
    penv.app.wait(penv.base, "started")
    penv.app.wait(penv.base, "connected", after=up, up=True, timeout=45)
    until(page, lambda: view.text(".conn") == "Connected to Lingestra", timeout=15, msg="reconnected text")
    # the reconnect's hello went through the patched send, so the test hook points at the new socket
    assert penv.worker.evaluate("() => globalThis.__sock.readyState") == 1


# ---- buttons -> cmd / set ---------------------------------------------------------------------------------------------
def test_buttons_send_the_right_commands(penv):
    page, view = open_panel(penv, suggestions=[{"label": "hello", "confidence": 0.9}])
    until(page, lambda: view.ev("QA('.pick').length") == 1, msg="suggestion button")
    for label, name in [("Send now", "send_now"), ("Undo last word", "undo_last_word"), ("Clear", "clear"), ("Skip", "skip"), ("Try again", "retry")]:
        n = ncmd(penv, name)
        view.click_button(label)
        ev = wait_cmd(penv, name, n)
        assert name != "pick" and (ev["label"] or "") == ""
    n = ncmd(penv, "pick")
    view.click(".pick")
    ev = wait_cmd(penv, "pick", n)
    assert ev["label"] == "hello"
    # what the extension sent to the app matches the protocol exactly
    assert {"type": "cmd", "name": "pick", "label": "hello"} in penv.sent("cmd")
    assert all(set(m) <= {"type", "name", "label"} for m in penv.sent("cmd"))


def test_selects_and_switch_send_set_messages(penv):
    page, view = open_panel(penv, send_policy="off", delivery="clipboard", meta_mode="off", submit=False)
    for key, value in [("send_policy", "auto"), ("delivery", "browser"), ("meta_mode", "newline")]:
        n = penv.app.count("set", key=key)
        view.ev(f"(() => {{ const s = Q('#lg-{key}'); s.value = {json.dumps(value)}; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
        ev = penv.app.wait(penv.base, "set", after=n, key=key)
        assert ev["value"] == value
    # a real keyboard path: focus the select, press ArrowDown
    view.ev("Q('#lg-meta_mode').focus()")
    n = penv.app.count("set", key="meta_mode")
    page.keyboard.press("ArrowDown")
    assert penv.app.wait(penv.base, "set", after=n, key="meta_mode")["value"] == "inline"
    n = penv.app.count("set", key="submit")
    view.click(".switch")                                                            # Press Send for me: off -> on
    assert penv.app.wait(penv.base, "set", after=n, key="submit")["value"] is True
    inject_state(penv, submit=True)
    until(page, lambda: view.attr(".switch", "aria-checked") == "true", msg="switch mirrors state")
    view.click(".switch")
    assert penv.app.wait(penv.base, "set", after=n + 1, key="submit")["value"] is False


def test_keyboard_enter_and_space_activate_buttons_and_everything_is_labelled(penv):
    page, view = open_panel(penv)
    names = view.ev("QA('button').map(b => (b.getAttribute('aria-label') || b.textContent).trim())")
    assert names and all(names), names
    assert view.ev("QA('button, select').every(e => e.tabIndex >= 0)")
    view.ev("Q('.panel').querySelectorAll('button').forEach(b => { if (b.textContent.trim() === 'Clear') b.focus(); })")
    n = ncmd(penv, "clear")
    page.keyboard.press("Enter")
    wait_cmd(penv, "clear", n)
    page.keyboard.press("Space")
    wait_cmd(penv, "clear", n + 1)
    assert page.evaluate("() => window.__enter") == 0                                # the page never saw an Enter key


# ---- focus: the panel stays out of the target path ----------------------------------------------------------------
def test_clicking_the_panel_keeps_focus_and_the_next_insert_lands_in_the_chat_field(penv):
    n = penv.app.count("target", kind="contenteditable")
    page = penv.ctx.new_page()
    page.goto(f"{penv.url_a}/chat_button.html")
    page.bring_to_front()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel")
    view = PanelView(penv, page)
    until(page, view.has_ui, msg="ui")
    inject_state(penv, suggestions=[{"label": "hello", "confidence": 0.9}])
    until(page, lambda: not view.hidden(".ctl"), msg="controls")
    page.click("#f")
    penv.app.wait(penv.base, "target", after=n, kind="contenteditable")
    targets = penv.app.count("target")
    for label in ("Clear", "Undo last word", "Skip"):
        view.click_button(label)
        assert page.evaluate("() => document.activeElement && document.activeElement.id") == "f", label
    view.click(".pick")
    open_more(view)
    assert page.evaluate("() => document.activeElement && document.activeElement.id") == "f"
    view.click(".switch")
    assert page.evaluate("() => document.activeElement && document.activeElement.id") == "f"
    page.wait_for_timeout(300)
    assert penv.app.count("target") == targets                                       # panel focus never reported a target
    # focus that DOES land in the panel (keyboard user, select) must not become the target either
    view.ev("Q('#lg-meta_mode').focus()")
    page.wait_for_timeout(300)
    assert penv.app.count("target") == targets
    res = penv.app.insert(penv.base, "after panel click")
    assert res["ok"] is True, res
    assert page.evaluate("() => document.getElementById('f').textContent") == "after panel click"
    assert page.evaluate("() => [window.__enter, window.__msgs.length]") == [0, 0]   # never Enter, never a chat message


def test_panel_never_submits_even_with_the_submit_setting_on(penv):
    page, view = open_panel(penv, submit=True)
    page.click("#f")
    for label in ("Send now", "Clear", "Undo last word"):
        view.click_button(label)
    page.wait_for_timeout(300)
    assert page.evaluate("() => [window.__enter, window.__msgs.length]") == [0, 0]
    assert not [m for m in penv.sent("ack") if m.get("submitted") is True]


# ---- position, collapse, close ---------------------------------------------------------------------------------------
def drag_grip(page, view, dx, dy):
    r = view.rect(".grip")
    cx, cy = r["x"] + 20, r["y"] + r["h"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + dx, cy + dy, steps=6)
    page.mouse.up()


def test_default_position_is_bottom_right_and_drag_moves_clamps_and_is_remembered(penv):
    page, view = open_panel(penv, more=False)
    vw = page.evaluate("() => document.documentElement.clientWidth")
    vh = page.evaluate("() => document.documentElement.clientHeight")
    r0 = view.rect(".panel")
    assert abs(r0["right"] - (vw - 16)) < 1.5 and abs(r0["bottom"] - (vh - 16)) < 1.5
    drag_grip(page, view, -300, -200)
    r1 = view.rect(".panel")
    assert abs((r0["x"] - r1["x"]) - 300) < 3 and abs((r0["y"] - r1["y"]) - 200) < 3
    drag_grip(page, view, -5000, -5000)                                              # far outside: clamped to the corner
    r2 = view.rect(".panel")
    assert r2["x"] == 0 and r2["y"] == 0
    drag_grip(page, view, 9000, 9000)
    r3 = view.rect(".panel")
    assert abs(r3["right"] - vw) < 1 and abs(r3["bottom"] - vh) < 1
    drag_grip(page, view, -250, -150)
    r4 = view.rect(".panel")
    until(penv.base, lambda: prefs(penv, "panelPos").get("panelPos", {}).get(penv.url_a), msg="position stored")
    saved = prefs(penv, "panelPos")["panelPos"][penv.url_a]
    assert abs(saved["x"] - r4["x"]) < 1 and abs(saved["y"] - r4["y"]) < 1
    page.reload()                                                                    # remembered per origin
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel after reload")
    view2 = PanelView(penv, page)
    until(page, view2.has_ui, msg="ui after reload")
    r5 = view2.rect(".panel")
    assert abs(r5["x"] - r4["x"]) < 2 and abs(r5["y"] - r4["y"]) < 2
    # a smaller window re-clamps it (nothing is stored by that)
    page.set_viewport_size({"width": 520, "height": 420})
    until(page, lambda: view2.rect(".panel")["right"] <= 520.5 and view2.rect(".panel")["bottom"] <= 420.5, msg="re-clamped")
    page.set_viewport_size({"width": 1280, "height": 720})
    # keyboard: arrow keys on the drag handle move it too
    view2.ev("Q('.grip').focus()")
    before = view2.rect(".panel")["x"]
    page.keyboard.press("ArrowLeft")
    until(page, lambda: abs(before - view2.rect(".panel")["x"] - 16) < 1.5 or view2.rect(".panel")["x"] == 0, msg="arrow moved")
    # "Reset position" in the popup: back to the bottom-right corner
    popup = open_popup(penv, page)
    popup.click("#reset-pos")
    until(penv.base, lambda: penv.url_a not in (prefs(penv, "panelPos").get("panelPos") or {}), msg="position cleared")
    popup.close()
    page.bring_to_front()
    until(page, lambda: abs(view2.rect(".panel")["right"] - 1264) < 2, msg="back at bottom-right")


def test_collapse_and_expand_are_remembered(penv):
    page, view = open_panel(penv, more=False)
    assert view.attr(".icon", "aria-expanded") == "true" and not view.hidden(".body")
    view.click(".icon")
    until(page, lambda: view.hidden(".body"), msg="collapsed")
    assert view.attr(".icon", "aria-expanded") == "false" and "Expand" in view.attr(".icon", "aria-label")
    until(penv.base, lambda: prefs(penv, "panelCollapsed").get("panelCollapsed", {}).get(penv.url_a), msg="collapsed stored")
    page.reload()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel after reload")
    view = PanelView(penv, page)
    until(page, view.has_ui, msg="ui")
    assert view.hidden(".body")
    view.click(".icon")
    until(page, lambda: not view.hidden(".body"), msg="expanded")
    until(penv.base, lambda: not prefs(penv, "panelCollapsed").get("panelCollapsed", {}).get(penv.url_a), msg="collapsed cleared")


def test_close_hides_for_this_site_and_the_popup_brings_it_back(penv):
    page, view = open_panel(penv)
    view.click("button[aria-label^='Hide']")
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel gone")
    assert prefs(penv, "panelHidden")["panelHidden"][penv.url_a] is True
    page.reload()
    page.wait_for_timeout(800)
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    popup = open_popup(penv, page)
    assert not popup.is_checked("#panel-show")
    popup.check("#panel-show")
    popup.close()
    page.bring_to_front()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel back")
    # default ON: with no stored flag the popup toggle is checked for an enabled site
    clear_prefs(penv)
    popup = open_popup(penv, page)
    assert popup.is_checked("#panel-show") and popup.is_enabled("#reset-pos")
    popup.close()


# ---- page hostility / survival -----------------------------------------------------------------------------------------
def test_panel_survives_being_removed_and_a_full_spa_rerender(penv):
    page, view = open_panel(penv, "panel_spa.html", partial="still here")
    page.evaluate("() => document.querySelector('lingestra-panel').remove()")
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="re-attached")
    assert view.text(".sentence") == "still here" and view.hit_is_panel()
    page.evaluate("() => window.rerender()")                                         # replaces <head> and <body> and the host
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="re-attached after rerender")
    assert view.hit_is_panel()
    n = ncmd(penv, "clear")
    view.click_button("Clear")
    wait_cmd(penv, "clear", n)


@pytest.mark.parametrize("fixture", ["panel_hostile.html", "panel_transform.html"])
def test_page_css_cannot_hide_or_clip_the_panel(penv, fixture):
    page, view = open_panel(penv, fixture, partial="visible anyway")
    r = view.rect(".panel")
    assert r["w"] > 250 and r["h"] > 100
    assert r["x"] >= 0 and r["bottom"] <= 720 and r["right"] <= 1280
    assert view.hit_is_panel()                                                       # a real hit test lands on the panel
    n = ncmd(penv, "clear")
    view.click_button("Clear")
    wait_cmd(penv, "clear", n)
    host = page.evaluate("() => { const h = document.querySelector('lingestra-panel'); const c = getComputedStyle(h); "
                         "return [c.display, c.position, c.visibility, c.zIndex]; }")
    assert host == ["block", "fixed", "visible", "2147483647"]


# ---- camera preview --------------------------------------------------------------------------------------------------------
def test_preview_switch_is_disabled_with_a_hint_when_the_app_does_not_allow_it(penv):
    app_allow(penv, False)
    page, view = open_panel(penv, preview_allowed=False)
    cam = view.ev("(() => { const b = QA('.switch')[1]; return {disabled: b.disabled, checked: b.getAttribute('aria-checked')}; })()")
    assert cam == {"disabled": True, "checked": "false"}
    assert "Turn on 'Allow the browser panel to show my camera' in Lingestra > Settings" in view.text(".camnote")
    assert not view.hidden(".camnote") and view.hidden(".live") and view.hidden("canvas")
    n = len(sent_sets(penv, "preview"))
    view.click(".switch", nth=1)
    page.wait_for_timeout(300)
    assert len(sent_sets(penv, "preview")) == n                                     # nothing asked
    inject_state(penv, preview_allowed=True)
    until(page, lambda: not view.ev("QA('.switch')[1].disabled") and view.hidden(".camnote"), msg="enabled once allowed")


def painted(view, left=(220, 20, 20), right=(20, 20, 220)):
    l, r = view.pixel(8, 24), view.pixel(56, 24)
    close = lambda px, ref: all(abs(a - b) < 40 for a, b in zip(px[:3], ref)) and px[3] == 255
    return close(l, left) and close(r, right)


def test_preview_frames_are_painted_and_back_pressure_drops_frames(penv):
    jpeg = make_jpeg()
    app_allow(penv, True)
    page, view = open_panel(penv, preview_allowed=True)
    inject_frame(penv, jpeg)                                                         # nobody asked yet: dropped, nothing painted
    page.wait_for_timeout(300)
    assert view.paint_count() == 0
    n = len(sent_sets(penv, "preview"))
    view.click(".switch", nth=1)                                                     # Show my camera
    wait_preview(penv, n, True)
    assert {"type": "set", "key": "preview", "value": True} in sent_sets(penv, "preview")[n:]
    assert view.ev("QA('.switch')[1].getAttribute('aria-checked')") == "true"
    inject_state(penv, preview_allowed=True, preview=True)
    until(page, lambda: not view.hidden(".live"), msg="indicator")
    assert "Camera preview on" in view.text(".live")
    assert not view.hidden("canvas")
    inject_burst(penv, jpeg, 3)                                                      # a burst: only the first is delivered
    until(page, lambda: view.paint_count() >= 1, msg="first frame painted")
    page.wait_for_timeout(300)
    assert view.paint_count() == 1, view.paint_count()
    assert painted(view)
    w = view.ev("Q('canvas').width")
    assert 0 < w <= 360 and view.rect("canvas")["w"] <= 362
    inject_frame(penv, jpeg)                                                         # the previous one is done: delivered
    until(page, lambda: view.paint_count() == 2, msg="second frame painted")
    inject_frame(penv, b"\x00\x01\x02\x03notajpeg")                                  # not a JPEG: ignored, no crash
    inject_frame(penv, b"")
    page.wait_for_timeout(200)
    assert view.paint_count() == 2
    inject_frame(penv, jpeg)                                                         # and the stream continues after junk
    until(page, lambda: view.paint_count() == 3, msg="third frame")
    # switching it off asks the app to stop and blanks the canvas
    n = len(sent_sets(penv, "preview"))
    view.click(".switch", nth=1)
    wait_preview(penv, n, False)
    assert view.hidden("canvas")
    assert view.ev("(() => { const c = Q('canvas'); return !c.width || c.getContext('2d').getImageData(8, 24, 1, 1).data[3] === 0; })()")


def wait_preview(penv, n, value, timeout=8):
    """Wait until a `set preview <value>` was sent after the first n (earlier tests may still be tearing down)."""
    until(penv.base, lambda: any(m["value"] is value for m in sent_sets(penv, "preview")[n:]), timeout=timeout,
          msg=f"set preview {value} sent")


def start_preview(penv, page, view):
    app_allow(penv, True)
    inject_state(penv, preview_allowed=True, preview=False)
    until(page, lambda: not view.ev("QA('.switch')[1].disabled"), msg="allowed")
    n = len(sent_sets(penv, "preview"))
    view.click(".switch", nth=1)
    wait_preview(penv, n, True)
    inject_state(penv, preview_allowed=True, preview=True)
    until(page, lambda: not view.hidden(".live"), msg="indicator")


def expect_preview_off(penv, n):
    wait_preview(penv, n, False)


def test_preview_stops_on_collapse(penv):
    page, view = open_panel(penv)
    start_preview(penv, page, view)
    n = len(sent_sets(penv, "preview"))
    view.click(".icon")                                                              # collapse
    expect_preview_off(penv, n)
    assert view.ev("window.__lingestraPanel.state().userPreview") is False           # and the switch is off again
    inject_frame(penv, make_jpeg())
    page.wait_for_timeout(300)
    assert view.paint_count() == 0


def test_preview_stops_on_close(penv):
    page, view = open_panel(penv)
    start_preview(penv, page, view)
    n = len(sent_sets(penv, "preview"))
    view.click("button[aria-label^='Hide']")
    expect_preview_off(penv, n)


def test_preview_stops_when_the_tab_is_closed(penv):
    page, view = open_panel(penv)
    start_preview(penv, page, view)
    n = len(sent_sets(penv, "preview"))
    page.close()
    expect_preview_off(penv, n)


def test_preview_pauses_when_the_tab_is_hidden_and_resumes_when_visible(penv):
    page, view = open_panel(penv)
    start_preview(penv, page, view)
    n = len(sent_sets(penv, "preview"))
    # Headless Chromium never reports a tab as hidden, so the page's visibility is simulated inside the content script's
    # own JS world (the panel reads document.visibilityState there) and the real visibilitychange event is dispatched.
    def set_visibility(state):
        view.ev(f"(() => {{ Object.defineProperty(document, 'visibilityState', {{configurable: true, get: () => {json.dumps(state)}}}); "
                "document.dispatchEvent(new Event('visibilitychange')); return true; })()")
    set_visibility("hidden")
    expect_preview_off(penv, n)
    inject_frame(penv, make_jpeg())
    page.wait_for_timeout(300)
    assert view.paint_count() == 0                                                   # nothing is painted for a hidden tab
    n = len(sent_sets(penv, "preview"))
    set_visibility("visible")
    wait_preview(penv, n, True)


def test_preview_stops_when_the_site_is_disabled(penv):
    page, view = open_panel(penv)
    start_preview(penv, page, view)
    n = len(sent_sets(penv, "preview"))
    disable_site(penv, page)
    expect_preview_off(penv, n)
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel removed")
    enable_site(penv, page)


# ---- same flows through the harness commands the app side adds (skipped until they exist) -------------------------
@pytest.mark.skipif(not HAS_PREVIEW_CMDS, reason="app_harness.py has no allow_preview / frame commands yet")
def test_preview_end_to_end_with_the_app_harness(penv):
    page, view = open_panel(penv)
    penv.app.cmd("allow_preview 0")
    penv.app.cmd("state")
    until(page, lambda: view.ev("QA('.switch')[1].disabled"), msg="disabled when not allowed")
    penv.app.cmd("allow_preview 1")
    penv.app.cmd("state")
    until(page, lambda: not view.ev("QA('.switch')[1].disabled"), msg="enabled when allowed")
    n = penv.app.count("set", key="preview")
    view.click(".switch", nth=1)
    assert penv.app.wait(penv.base, "set", after=n, key="preview")["value"] is True
    penv.app.cmd("state")
    until(page, lambda: not view.hidden(".live"), msg="indicator from app state")
    # the harness refuses a frame while the socket still has unsent data (back-pressure, by design): retry until accepted
    for _ in range(20):
        before = penv.app.count("frame_sent")
        penv.app.cmd("frame")
        if penv.app.wait(penv.base, "frame_sent", after=before)["ok"]:
            break
        page.wait_for_timeout(100)
    else:
        raise AssertionError("the harness never accepted a frame")
    until(page, lambda: view.paint_count() >= 1, msg="frame painted")
    assert view.ev("Q('canvas').width") > 0
    view.click(".icon")
    assert penv.app.wait(penv.base, "set", after=n + 1, key="preview")["value"] is False
    penv.app.cmd("allow_preview 0")


# ---- pairing gate (last: it forgets this computer) -------------------------------------------------------------------------
def test_panel_disappears_when_the_computer_is_forgotten_and_never_appears_unpaired(penv):
    page, view = open_panel(penv)
    popup = open_popup(penv, page)
    popup.click("#forget")
    popup.close()
    page.bring_to_front()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel removed when unpaired")
    page.reload()
    page.wait_for_timeout(800)
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    assert page.evaluate("() => document.documentElement.children.length") == 2
    # pairing again brings it back
    penv.app.cmd("newcode")
    code = penv.app.wait(penv.base, "code")["code"]
    popup = open_popup(penv)
    popup.fill("#code", code)
    popup.click("#pair")
    popup.close()
    page.bring_to_front()
    until(penv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, timeout=20, msg="panel after pairing")
