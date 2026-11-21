"""Playwright harness for the pure insertion engine (extension/content/insert.js).

The whole extension is NOT loaded here; the engine script is injected into local fixture pages.
"""
import functools
import http.server
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

from helpers import ENGINE  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass


@pytest.fixture(scope="session")
def base_url():
    handler = functools.partial(_Quiet, directory=str(FIXTURES))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="session")
def pw():
    """One Playwright instance per session (the sync API allows only one at a time)."""
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="session")
def browser(pw):
    b = pw.chromium.launch(headless=True)
    yield b
    b.close()


@pytest.fixture
def open_page(browser, base_url):
    """open_page('rich_chat.html?mode=exec') -> page with the engine injected into every frame."""
    pages = []

    def _open(path):
        page = browser.new_page()
        pages.append(page)
        page.goto(f"{base_url}/{path}")
        page.add_script_tag(path=str(ENGINE))
        return page

    yield _open
    for p in pages:
        p.close()
