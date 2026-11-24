"""Shared setup for the Phase 4 (presets, pinned box) end-to-end tests: the REAL extension in Chromium, the REAL app
control server (app_harness.py), plus Playwright routing that serves fixture HTML for https://meet.google.com/...
style URLs, so the host matchers are exercised without any real network."""
import re
import time
from pathlib import Path

import pytest

from test_full_chain import EXT_DIR, Env, Harness, _serve, enable_site, open_popup, until

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SITES = {}   # host -> fixture file name; filled by the tests, read by the route handler


def _route(route):
    req = route.request
    from urllib.parse import urlsplit
    host = urlsplit(req.url).hostname
    name = SITES.get(host)
    if name is None:
        return route.abort()                                  # never reach a real server
    if urlsplit(req.url).path == "/favicon.ico":
        return route.fulfill(status=404, body="")
    return route.fulfill(status=200, content_type="text/html; charset=utf-8", body=(FIXTURES / name).read_text())


def build_env(pw, tmp_path_factory, label):
    e = Env()
    e.site_a, e.site_b = _serve(), _serve()
    e.url_a = f"http://127.0.0.1:{e.site_a.server_address[1]}"
    e.url_b = f"http://127.0.0.1:{e.site_b.server_address[1]}"
    e.app = Harness()
    ext = str(EXT_DIR)
    e.ctx = pw.chromium.launch_persistent_context(
        user_data_dir=str(tmp_path_factory.mktemp(label)), headless=False,
        args=["--headless=new", f"--disable-extensions-except={ext}", f"--load-extension={ext}",
              "--no-first-run", "--no-default-browser-check"],
        ignore_default_args=["--disable-extensions"])
    e.worker = e.ctx.service_workers[0] if e.ctx.service_workers else e.ctx.wait_for_event("serviceworker", timeout=20000)
    e.ext_id = e.worker.url.split("/")[2]
    e.base = e.ctx.new_page()
    e.base.goto("about:blank")
    e.popup_url = f"chrome-extension://{e.ext_id}/popup/popup.html"
    e.install_spy()
    e.ctx.route(re.compile(r"^https://"), _route)
    popup = open_popup(e)
    popup.evaluate("(p) => chrome.storage.local.set({port: p})", e.app.port)
    popup.fill("#code", e.app.code)
    popup.click("#pair")
    e.app.wait(e.base, "paired")
    e.app.wait(e.base, "connected", up=True)
    popup.close()
    return e


def close_env(e):
    e.ctx.close()
    e.app.close()
    e.site_a.shutdown(); e.site_b.shutdown()
    SITES.clear()


def tidy(e):
    """Between tests: close pages and forget every per-site setting (the pairing stays)."""
    for p in list(e.ctx.pages):
        if p is not e.base and not p.is_closed():
            p.close()
    e.base.bring_to_front()
    e.worker.evaluate("() => chrome.storage.local.remove(['enabledOrigins', 'passwordOrigins', 'pinnedBoxes', 'presetOff', "
                      "'panelHidden', 'panelPos', 'panelCollapsed'])")


def open_site(e, url, enable=True, password=False):
    """Open a page, enable its site through the real popup, wait until the content script is live."""
    page = e.ctx.new_page()
    page.goto(url)
    if enable:
        enable_site(e, page, password=password)
    page.bring_to_front()
    if enable:
        until(e.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel host")
    return page


def stored(e, key):
    return e.worker.evaluate("k => chrome.storage.local.get(k).then(v => v[k] || null)", key)


def target_msgs(e):
    return e.sent("target")


def wait_target(e, n, timeout=10.0, **match):
    """Wait for a `target` message (index >= n) sent to the app that matches all the given fields; returns it."""
    end = time.time() + timeout
    while time.time() < end:
        for m in target_msgs(e)[n:]:
            if all(m.get(k) == v for k, v in match.items()):
                return m
        e.base.wait_for_timeout(50)
    raise AssertionError(f"no target message {match} within {timeout}s; got {target_msgs(e)[n:]}")


def last_ack(e):
    return e.sent("ack")[-1]
