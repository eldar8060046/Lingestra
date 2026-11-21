"""Measures the camera preview chain end to end: frames PRODUCED by the app (PreviewGate -> PreviewEncoder ->
ControlServer.send_frame, fed by the harness `stream <fps> <seconds>` command at the camera rate) versus frames PAINTED in
the in-page panel (panel.js counts every canvas paint in window.__lingestraPanel.frames, readable only from the extension's
isolated world; no frame data is exposed). Run with `-s` to see the numbers. Real extension, real Chromium, real app server."""
import pytest

pytest.importorskip("playwright")

# the shared module-scoped browser/app fixtures and helpers live in test_panel.py (fixtures must be imported by name)
from test_panel import (  # noqa: E402,F401
    _tidy, app_allow, inject_state, open_panel, penv, sent_sets, wait_preview,
)
from test_full_chain import until  # noqa: E402

SECONDS = 6


def run_stream(penv, page, view, fps, seconds=SECONDS, uncapped=False):
    """Start the preview from the panel, stream `fps` camera frames/s for `seconds`; return the app numbers + painted fps."""
    app_allow(penv, True)
    inject_state(penv, preview_allowed=True)
    n = len(sent_sets(penv, "preview"))
    view.click(".switch", nth=1)                                    # Show my camera
    wait_preview(penv, n, True)
    until(page, lambda: not view.hidden(".live"), msg="app confirmed the preview is on")   # the harness answers with state
    before = view.paint_count()
    done_n = penv.app.count("stream_done")
    penv.app.cmd(f"stream {fps} {seconds}" + (" uncapped" if uncapped else ""))
    res = penv.app.wait(page, "stream_done", after=done_n, timeout=seconds + 15)
    page.wait_for_timeout(300)                                      # the last in-flight frames
    painted = view.paint_count() - before
    res = dict(res, painted=painted, painted_fps=round(painted / res["wall_s"], 1),
               sent_fps=round(res["sent"] / res["wall_s"], 1), encoded_fps=round(res["encoded"] / res["wall_s"], 1))
    print(f"\nPREVIEW FPS feed={fps}{' uncapped' if uncapped else ''}: {res}")
    return res


@pytest.mark.parametrize("fps", [15, 30, 60, 30])
def test_preview_frames_produced_vs_painted(penv, fps):
    page, view = open_panel(penv, preview_allowed=True)
    r = run_stream(penv, page, view, fps)
    assert r["sent"] > 0 and r["painted"] > 0
    assert r["painted"] <= r["sent"]                                # never paints a frame that was not sent
    assert r["bytes_avg"] <= 128 * 1024
    from lingestra.control.preview import PREVIEW_MAX_FPS as MAX_FPS
    # a 30 fps camera must come through as (nearly) 30 fps; a 15 Hz feed as (nearly) 15 fps (CI-tolerant thresholds)
    assert MAX_FPS >= 24
    assert r["painted_fps"] >= 0.7 * min(fps, MAX_FPS), r
    assert r["enc_ms_avg"] < 8, r                                    # the encode must not stutter the GUI thread


def test_transport_ceiling_with_the_encoder_cap_lifted(penv):
    """Informational: a 120 Hz feed with no encoder cap shows what the ack-gated chain itself can paint per second."""
    page, view = open_panel(penv, preview_allowed=True)
    r = run_stream(penv, page, view, 120, seconds=4, uncapped=True)
    assert r["painted"] > 0 and r["painted"] <= r["sent"]
