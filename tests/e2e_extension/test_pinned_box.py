"""End-to-end: the pinned box ("Pin a box" pick mode in the in-page panel, extension/content/panel.js) in the REAL
extension against the REAL app control server. Target priority: pinned > preset > last focus."""
import pytest

pytest.importorskip("playwright")

from phase4_env import (  # noqa: E402
    SITES, build_env, close_env, last_ack, open_site, stored, target_msgs, tidy, wait_target,
)
from test_full_chain import enable_site, open_fixture, open_popup, until  # noqa: E402
from test_panel import PanelView  # noqa: E402

MEET = "https://meet.google.com"


@pytest.fixture(scope="module")
def env(pw, tmp_path_factory):
    e = build_env(pw, tmp_path_factory, "pin_profile")
    yield e
    close_env(e)


@pytest.fixture(autouse=True)
def _tidy(env):
    SITES.clear()
    yield
    tidy(env)


def pin_page(env, base=None, enable=True, password=False):
    page = open_site(env, f"{base or env.url_a}/pin_page.html", enable=enable, password=password)
    view = None
    if enable:
        view = PanelView(env, page)
        until(page, view.has_ui, msg="panel ui")
    return page, view


def pin_of(env, base=None):
    return (stored(env, "pinnedBoxes") or {}).get(base or env.url_a)


def center(page, sel):
    b = page.locator(sel).first.bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def hover(page, sel):
    page.mouse.move(*center(page, sel))


def click(page, sel):
    x, y = center(page, sel)
    page.mouse.move(x, y)
    page.mouse.click(x, y)


def start_pick(view):
    view.click_button("Pin a box")
    until(view.page, lambda: view.text(".pinbtn") == "Cancel", msg="pick mode on")
    # pressing the panel button itself bubbled to the page's document listeners: count from here on
    view.page.evaluate("() => { for (const k of Object.keys(window.__events || {})) window.__events[k] = 0; window.__plainClicks = 0; window.__nameClicks = 0; }")


def overlay(view):
    return view.ev("(() => { const o = Q('.pickbox'); if (!o) return null; const r = o.getBoundingClientRect(); "
                   "return {hidden: o.hidden || r.width === 0, x: r.x, y: r.y, w: r.width, h: r.height}; })()")


def picking(view):
    return view.text(".pinbtn") == "Cancel"


def page_events(page):
    return page.evaluate("window.__events")


# ---- pick mode -----------------------------------------------------------------------------------------------------------------------
def test_pick_outlines_the_box_and_swallows_the_click(env):
    page, view = pin_page(env)
    assert view.text(".pinstate").startswith("No box pinned") and view.hidden(".unpinbtn")
    start_pick(view)
    assert "Esc" in view.text(".pinnote")
    hover(page, "#name-box")
    until(page, lambda: (overlay(view) or {}).get("hidden") is False, msg="outline shown")
    o, b = overlay(view), page.locator("#name-box").bounding_box()
    assert abs(o["x"] - (b["x"] - 3)) < 2 and abs(o["y"] - (b["y"] - 3)) < 2 and abs(o["w"] - b["width"]) < 2 and abs(o["h"] - b["height"]) < 2
    hover(page, "#plain")                                              # not editable: no outline
    until(page, lambda: overlay(view)["hidden"], msg="outline hidden over a non-editable element")
    click(page, "#name-box")
    until(env.base, lambda: pin_of(env), msg="pin stored")
    assert pin_of(env) == "input#name-box"
    ev = page_events(page)
    assert ev["click"] == ev["mousedown"] == ev["pointerdown"] == ev["mouseup"] == 0, ev   # the page never saw the click
    assert page.evaluate("window.__nameClicks") == 0
    assert page.evaluate("document.activeElement === document.body")                         # and focus did not move
    assert not picking(view) and overlay(view) is None
    until(page, lambda: view.text(".pinstate") == "A box is pinned on this site.", msg="pin shown")
    assert not view.hidden(".unpinbtn")
    page.click("#name-box")                                                                  # pick mode is over: the page gets clicks again
    assert page.evaluate("window.__nameClicks") == 1


def test_esc_cancels_pick_mode_and_the_page_does_not_see_it(env):
    page, view = pin_page(env)
    start_pick(view)
    hover(page, "#name-box")
    until(page, lambda: (overlay(view) or {}).get("hidden") is False, msg="outline shown")
    page.keyboard.press("Escape")
    until(page, lambda: not picking(view), msg="pick mode off")
    assert overlay(view) is None and pin_of(env) is None
    assert page_events(page)["escape"] == 0
    click(page, "#name-box")                                                                 # a click now is an ordinary page click
    assert page.evaluate("window.__nameClicks") == 1 and pin_of(env) is None


def test_cancel_button_ends_pick_mode(env):
    page, view = pin_page(env)
    start_pick(view)
    view.click_button("Cancel")
    until(page, lambda: not picking(view), msg="pick mode off")
    assert pin_of(env) is None and overlay(view) is None


def test_non_editable_element_is_rejected_and_pick_mode_stays_on(env):
    page, view = pin_page(env)
    start_pick(view)
    click(page, "#plain")
    until(page, lambda: "not a text box" in view.text(".pinnote"), msg="message")
    assert pin_of(env) is None and picking(view)
    assert page.evaluate("window.__plainClicks") == 0 and page_events(page)["click"] == 0   # swallowed as well
    click(page, "#second")                                                                    # then a real box still works
    until(env.base, lambda: pin_of(env), msg="pin stored")
    assert pin_of(env) == 'input#second'


def test_password_box_is_rejected_unless_password_typing_is_allowed(env):
    page, view = pin_page(env)
    start_pick(view)
    click(page, "#pw")
    until(page, lambda: "Password" in view.text(".pinnote"), msg="message")
    assert pin_of(env) is None and picking(view)
    page.keyboard.press("Escape")
    until(page, lambda: not picking(view), msg="pick mode off")
    enable_site(env, page, password=True)                                                     # the real popup switch + confirmation
    page.bring_to_front()
    page.wait_for_timeout(300)
    start_pick(view)
    click(page, "#pw")
    until(env.base, lambda: pin_of(env), msg="pin stored")
    assert pin_of(env) == "input#pw"


def test_pick_stores_only_attributes_never_page_text(env):
    page, view = pin_page(env)
    start_pick(view)
    click(page, "#bare-wrap input")                                                           # no id / name / aria-label: structural path
    until(env.base, lambda: pin_of(env), msg="pin stored")
    sel = pin_of(env)
    assert "#bare-wrap" in sel and ">" in sel and "nth-of-type" not in sel.split("#bare-wrap")[0]
    assert "Just some text" not in sel and "x" != sel
    assert page.evaluate("(s) => document.querySelectorAll(s).length", sel) == 1


# ---- the pin is used for inserts ----------------------------------------------------------------------------------------------------------
def test_pin_survives_reload_and_wins_over_the_last_focused_field(env):
    page, view = pin_page(env)
    start_pick(view)
    click(page, "textarea")
    until(env.base, lambda: pin_of(env), msg="pin stored")
    assert pin_of(env) == 'textarea[aria-label="Notes"]'
    n = len(target_msgs(env))
    page.reload()
    msg = wait_target(env, n, via="pinned", kind="textarea")                                  # reported by the fresh page
    assert msg["origin"] == env.url_a and "preset" not in msg
    page.click("#second")                                                                      # focus elsewhere: the pin still wins
    wait_target(env, n, via="pinned")
    res = env.app.insert(env.base, "into the pinned box")
    assert res["ok"] is True, res
    assert page.input_value("textarea") == "into the pinned box" and page.input_value("#second") == ""
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True
    assert page.evaluate("window.__events.keydown") == 0                                      # no Enter, no keys at all


def test_pinned_contenteditable_receives_text(env):
    page, view = pin_page(env)
    start_pick(view)
    click(page, "#ce")
    until(env.base, lambda: pin_of(env), msg="pin stored")
    assert env.app.insert(env.base, "rich box")["ok"] is True
    assert page.inner_text("#ce") == "rich box"


def test_pin_with_nothing_focused_is_used(env):
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: '#second'}})", env.url_a)
    n = len(target_msgs(env))
    page, view = pin_page(env)
    wait_target(env, n, via="pinned", kind="input")
    assert env.app.insert(env.base, "pinned, nothing focused")["ok"] is True
    assert page.input_value("#second") == "pinned, nothing focused"


# ---- unpin -----------------------------------------------------------------------------------------------------------------------------------
def test_unpin_in_the_panel_returns_to_last_focused(env):
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: 'textarea'}})", env.url_a)
    page, view = pin_page(env)
    until(page, lambda: view.text(".pinstate") == "A box is pinned on this site.", msg="pin shown")
    page.click("#second")
    n = len(target_msgs(env))
    view.click_button("Unpin")
    until(env.base, lambda: pin_of(env) is None, msg="pin removed")
    until(page, lambda: view.text(".pinstate").startswith("No box pinned") and view.hidden(".unpinbtn"), msg="panel updated")
    msg = wait_target(env, n, via="focus")                                                      # re-reported after the change
    assert msg["kind"] == "input"
    assert env.app.insert(env.base, "after unpin")["ok"] is True
    assert page.input_value("#second") == "after unpin" and page.input_value("textarea") == ""


def test_unpin_in_the_popup_only_removes_and_panel_follows(env):
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: 'textarea'}})", env.url_a)
    page, view = pin_page(env)
    popup = open_popup(env, page)
    until(env.base, lambda: popup.is_visible("#pin-block"), msg="popup shows the pin")
    assert not popup.is_visible("#preset-block")                                               # no preset on this site
    assert popup.locator("#pin-block button").count() == 1 and popup.inner_text("#unpin") == "Unpin"   # Unpin only: picking is in the page
    popup.click("#unpin")
    until(env.base, lambda: pin_of(env) is None, msg="pin removed")
    until(env.base, lambda: not popup.is_visible("#pin-block"), msg="popup hides the pin")
    popup.close()
    page.bring_to_front()
    until(page, lambda: view.text(".pinstate").startswith("No box pinned"), msg="panel follows")
    res = env.app.insert(env.base, "nobody home")
    assert res["ok"] is False and res["detail"] == "no_target", res


# ---- falling through -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["#does-not-exist", "###", "input[name=", "#plain"])
def test_pinned_element_missing_or_not_editable_falls_through_to_last_focus(env, bad):
    env.worker.evaluate("([o, s]) => chrome.storage.local.set({pinnedBoxes: {[o]: s}})", [env.url_a, bad])
    n0 = len(target_msgs(env))
    page, view = pin_page(env)
    page.click("#second")
    wait_target(env, n0, via="focus", kind="input")
    res = env.app.insert(env.base, "fell through")
    assert res["ok"] is True, res
    assert page.input_value("#second") == "fell through" and page.input_value("textarea") == ""
    n = len(target_msgs(env))
    page2, _ = pin_page(env)                                                                    # nothing focused here: no target at all
    page2.wait_for_timeout(500)
    assert not [m for m in target_msgs(env)[n:] if m.get("via") == "pinned"]


# ---- priority: pinned beats the preset, the preset beats focus ---------------------------------------------------------------------------------------
def test_pinned_wins_over_preset_then_preset_returns_after_unpin(env):
    SITES["meet.google.com"] = "preset_meet.html"
    n = len(target_msgs(env))
    page = open_site(env, MEET + "/abc-defg-hij")
    view = PanelView(env, page)
    until(page, view.has_ui, msg="panel ui")
    wait_target(env, n, via="preset", preset="Google Meet")
    start_pick(view)
    click(page, "#mine")
    until(env.base, lambda: pin_of(env, MEET), msg="pin stored")
    msg = wait_target(env, n, via="pinned")
    assert "preset" not in msg
    page.click("#other")
    res = env.app.insert(env.base, "pinned beats preset")
    assert res["ok"] is True, res
    assert page.input_value("#mine") == "pinned beats preset" and page.input_value("textarea") == "" and page.input_value("#other") == ""
    n = len(target_msgs(env))
    view.click_button("Unpin")
    wait_target(env, n, via="preset", preset="Google Meet")
    assert env.app.insert(env.base, "preset again")["ok"] is True
    assert page.input_value("textarea") == "preset again"


def test_missing_pin_on_a_preset_site_falls_through_to_the_preset(env):
    SITES["meet.google.com"] = "preset_meet.html"
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: '#vanished'}})", MEET)
    n = len(target_msgs(env))
    page = open_site(env, MEET + "/abc-defg-hij")
    wait_target(env, n, via="preset")
    assert env.app.insert(env.base, "chat")["ok"] is True
    assert page.input_value("textarea") == "chat"


def test_pinned_preset_site_submit_still_uses_preset_send_button(env):
    SITES["meet.google.com"] = "preset_meet.html"
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: 'textarea'}})", MEET)
    n = len(target_msgs(env))
    page = open_site(env, MEET + "/abc-defg-hij")
    wait_target(env, n, via="pinned")
    res = env.app.insert(env.base, "pinned and sent", submit=True)
    assert res["ok"] is True and res["detail"].endswith("and sent"), res
    page.wait_for_timeout(300)
    assert page.evaluate("window.__msgs") == ["pinned and sent"]


# ---- inert on a site that is not enabled -----------------------------------------------------------------------------------------------------------------
def test_site_that_is_not_enabled_ignores_a_stored_pin_and_has_no_panel(env):
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: 'textarea'}})", env.url_b)
    n = len(target_msgs(env))
    page, _ = pin_page(env, base=env.url_b, enable=False)
    page.click("#second")
    page.wait_for_timeout(800)
    assert len(target_msgs(env)) == n
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    res = env.app.insert(env.base, "must not appear")
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page.input_value("textarea") == "" and page.input_value("#second") == ""
    assert page_events(page)["click"] == 3                                                       # input + body + document: the page's own click handling is untouched


def test_pin_is_per_origin(env):
    env.worker.evaluate("o => chrome.storage.local.set({pinnedBoxes: {[o]: 'textarea'}})", env.url_a)
    page, _ = pin_page(env, base=env.url_b)                                                       # site B: enabled, but nothing pinned there
    n = len(target_msgs(env))
    page.click("#second")
    wait_target(env, n, via="focus")
    assert env.app.insert(env.base, "site b")["ok"] is True
    assert page.input_value("#second") == "site b" and page.input_value("textarea") == ""
