"""Helpers shared by the extension insertion tests."""
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent.parent / "extension" / "content" / "insert.js"


def run_insert(page_or_frame, text, **opts):
    """Call the engine in the page (or frame) and return its result dict."""
    return page_or_frame.evaluate(
        "([t, o]) => { if (o.target) o.target = document.querySelector(o.target) || "
        "o.target; return window.__lingestraInsert.insert(t, o); }",
        [text, opts],
    )
