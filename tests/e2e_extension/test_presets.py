"""End-to-end: site presets (extension/content/presets.js) in the REAL extension against the REAL app control server.
Host-based presets are exercised by serving fixture HTML for https://meet.google.com/... style URLs through Playwright
routing (phase4_env.py), so the host matcher runs without real network. Target priority: pinned > preset > last focus."""
import pytest

pytest.importorskip("playwright")

from phase4_env import (  # noqa: E402
    SITES, build_env, close_env, last_ack, open_site, stored, target_msgs, tidy, wait_target,
)
from test_full_chain import disable_site, enable_site, open_fixture, open_popup, until  # noqa: E402

MEET = "https://meet.google.com"


@pytest.fixture(scope="module")
def env(pw, tmp_path_factory):
    e = build_env(pw, tmp_path_factory, "preset_profile")
    yield e
    close_env(e)


@pytest.fixture(autouse=True)
def _tidy(env):
    SITES.clear()
    yield
    tidy(env)


def meet(env, enable=True):
    SITES["meet.google.com"] = "preset_meet.html"
    return open_site(env, MEET + "/abc-defg-hij", enable=enable)


# ---- the table ---------------------------------------------------------------------------------------------------------
def test_preset_table_has_the_three_sites_and_matches_hosts_strictly(env):
    page = open_fixture(env, env.url_a, "plain_input.html")
    popup = open_popup(env, page)
    res = popup.evaluate("""() => {
        const P = globalThis.__lingestraPresets;
        const n = (h) => { const p = P.forHost(h); return p && p.name; };
        return {
          meet: n("meet.google.com"), teams: n("teams.microsoft.com"), live: n("teams.live.com"), sub: n("eu.teams.microsoft.com"),
          zoom: n("app.zoom.us"), zoomApex: n("zoom.us"), badMeet: n("xmeet.google.com"), badMeet2: n("meet.google.com.example.org"),
          other: n("example.org"), ids: P.PRESETS.map((p) => p.id), shape: P.PRESETS.every((p) => p.name && p.hosts.length && p.input.length && p.send.length),
        };
    }""")
    popup.close()
    assert res["meet"] == "Google Meet" and res["teams"] == "Microsoft Teams" and res["live"] == "Microsoft Teams"
    assert res["sub"] == "Microsoft Teams" and res["zoom"] == "Zoom"
    assert res["zoomApex"] is None and res["badMeet"] is None and res["badMeet2"] is None and res["other"] is None
    assert res["ids"] == ["meet", "teams", "zoom"] and res["shape"] is True


# ---- target priority: preset over last focus ------------------------------------------------------------------------------
def test_preset_chat_box_is_used_when_nothing_is_focused_and_target_says_so(env):
    n = len(target_msgs(env))
    page = meet(env)
    msg = wait_target(env, n, via="preset")
    assert msg["preset"] == "Google Meet" and msg["kind"] == "textarea"
    assert msg["origin"] == MEET and msg["site_enabled"] is True
    res = env.app.insert(env.base, "hello meet")
    assert res["ok"] is True, res
    assert page.input_value("textarea") == "hello meet" and page.input_value("#other") == ""
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True
    assert page.evaluate("window.__enter") == 0 and page.evaluate("window.__msgs") == []       # typed, not sent


def test_focus_on_another_field_is_overridden_by_the_preset(env):
    n0 = len(target_msgs(env))
    page = meet(env)
    wait_target(env, n0, via="preset")
    n = len(target_msgs(env))
    page.click("#other")
    msg = wait_target(env, n, via="preset")                       # the focus did not change where text goes
    assert msg["preset"] == "Google Meet"
    res = env.app.insert(env.base, "to the chat")
    assert res["ok"] is True, res
    assert page.input_value("textarea") == "to the chat" and page.input_value("#other") == ""


def test_preset_switch_off_falls_through_to_the_last_focused_field(env):
    n0 = len(target_msgs(env))
    page = meet(env)
    wait_target(env, n0, via="preset")
    page.click("#other")
    popup = open_popup(env, page)
    assert popup.is_visible("#preset-block") and popup.is_checked("#preset-on")
    assert "Google Meet" in popup.inner_text("#preset-label")
    n = len(target_msgs(env))
    popup.uncheck("#preset-on")
    until(env.base, lambda: (stored(env, "presetOff") or {}).get(MEET) is True, msg="presetOff stored")
    page.bring_to_front()
    msg = wait_target(env, n, via="focus")                        # re-reported when the switch changed
    assert msg["kind"] == "input" and "preset" not in msg
    res = env.app.insert(env.base, "to the other")
    assert res["ok"] is True, res
    assert page.input_value("#other") == "to the other" and page.input_value("textarea") == ""
    n = len(target_msgs(env))
    popup.check("#preset-on")                                     # and back on
    until(env.base, lambda: not stored(env, "presetOff"), msg="presetOff cleared")
    wait_target(env, n, via="preset")
    popup.close()
    res = env.app.insert(env.base, "back to chat")
    assert res["ok"] is True and page.input_value("textarea") == "back to chat"


def test_preset_off_and_nothing_focused_is_no_target(env):
    env.worker.evaluate("o => chrome.storage.local.set({presetOff: {[o]: true}})", MEET)
    page = meet(env)
    page.wait_for_timeout(700)
    res = env.app.insert(env.base, "nowhere")
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page.input_value("textarea") == "" and page.input_value("#other") == ""
    assert last_ack(env)["error"] == "no_target"


def test_preset_switch_is_per_origin(env):
    SITES["teams.live.com"] = "preset_teams.html"
    n0 = len(target_msgs(env))
    env.worker.evaluate("o => chrome.storage.local.set({presetOff: {[o]: true}})", MEET)
    page = open_site(env, "https://teams.live.com/v2/")
    wait_target(env, n0, via="preset", preset="Microsoft Teams")   # Meet's switch does not touch Teams
    assert env.app.insert(env.base, "per origin")["ok"] is True
    assert page.inner_text("#chat") == "per origin"


# ---- popup: the switch only appears where a preset exists ------------------------------------------------------------------
def test_popup_shows_the_preset_switch_only_for_sites_with_a_preset(env):
    page = open_fixture(env, env.url_a, "plain_input.html")
    popup = open_popup(env, page)
    assert not popup.is_visible("#preset-block") and not popup.is_visible("#preset-section")
    popup.close()
    page2 = meet(env, enable=False)
    popup = open_popup(env, page2)
    assert popup.is_visible("#preset-block") and popup.is_disabled("#preset-on")    # needs the site to be enabled first
    popup.close()


# ---- the other sites and host matching ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("host,fixture,name", [
    ("teams.microsoft.com", "preset_teams.html", "Microsoft Teams"),
    ("teams.live.com", "preset_teams.html", "Microsoft Teams"),
    ("emea.teams.microsoft.com", "preset_teams.html", "Microsoft Teams"),
    ("app.zoom.us", "preset_zoom.html", "Zoom"),
    ("us04web.zoom.us", "preset_zoom.html", "Zoom"),
])
def test_other_site_presets(env, host, fixture, name):
    SITES[host] = fixture
    n = len(target_msgs(env))
    page = open_site(env, f"https://{host}/some/page")
    msg = wait_target(env, n, via="preset", preset=name)
    assert msg["origin"] == f"https://{host}"
    assert env.app.insert(env.base, "chat text")["ok"] is True
    got = page.inner_text("#chat") if "teams" in host else page.input_value("#chat")
    assert got == "chat text" and page.input_value("#other") == ""


@pytest.mark.parametrize("host", ["xmeet.google.com", "meet.google.com.example.org", "zoom.us.example.org"])
def test_hosts_that_only_look_like_a_preset_site_get_no_preset(env, host):
    SITES[host] = "preset_meet.html"
    n = len(target_msgs(env))
    page = open_site(env, f"https://{host}/abc")
    page.wait_for_timeout(700)
    assert not [m for m in target_msgs(env)[n:] if m.get("via") == "preset"]
    res = env.app.insert(env.base, "nope")
    assert res["ok"] is False and res["detail"] == "no_target", res
    page.click("#other")                                             # a plain focus still works, as before
    msg = wait_target(env, n, via="focus")
    assert msg["kind"] == "input" and "preset" not in msg
    assert env.app.insert(env.base, "focused")["ok"] is True and page.input_value("#other") == "focused"


def test_plain_site_reports_focus_without_preset_field(env):
    n = len(target_msgs(env))
    page = open_fixture(env, env.url_a, "plain_input.html")
    enable_site(env, page)
    page.bring_to_front()
    page.click("#f")
    msg = wait_target(env, n, kind="input")
    assert msg["via"] == "focus" and "preset" not in msg


# ---- submit: the preset's send button is tried first -----------------------------------------------------------------------------
def test_submit_uses_the_preset_send_button(env):
    n0 = len(target_msgs(env))
    page = meet(env)
    wait_target(env, n0, via="preset")
    res = env.app.insert(env.base, "send me via preset", submit=True)
    assert res["ok"] is True and res["detail"].endswith("and sent"), res
    page.wait_for_timeout(300)
    assert page.evaluate("window.__msgs") == ["send me via preset"]
    assert page.input_value("textarea") == ""
    ack = last_ack(env)
    assert ack["ok"] is True and ack["verified"] is True and ack["submitted"] is True


def test_no_submit_without_the_flag_even_with_a_preset(env):
    n0 = len(target_msgs(env))
    page = meet(env)
    wait_target(env, n0, via="preset")
    assert env.app.insert(env.base, "just typed")["ok"] is True
    page.wait_for_timeout(500)
    assert page.evaluate("window.__msgs") == [] and page.input_value("textarea") == "just typed"
    assert "submitted" not in last_ack(env)


def test_preset_send_button_is_not_used_for_some_other_focused_field(env):
    env.worker.evaluate("o => chrome.storage.local.set({presetOff: {[o]: true}})", MEET)
    n0 = len(target_msgs(env))
    page = meet(env)
    page.click("#other")
    wait_target(env, n0, via="focus")
    res = env.app.insert(env.base, "elsewhere", submit=True)
    assert res["ok"] is True, res
    page.wait_for_timeout(500)
    assert page.evaluate("window.__msgs") == [] and page.input_value("#other") == "elsewhere"


# ---- inert on a site that is not enabled ------------------------------------------------------------------------------------------------
def test_site_that_is_not_enabled_stays_inert(env):
    n = len(target_msgs(env))
    page = meet(env, enable=False)
    page.click("#other")
    page.wait_for_timeout(800)
    assert len(target_msgs(env)) == n                                 # no target message at all
    assert page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0
    res = env.app.insert(env.base, "must not appear")
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page.input_value("textarea") == "" and page.input_value("#other") == ""


def test_disabling_the_site_drops_the_preset_target(env):
    n0 = len(target_msgs(env))
    page = meet(env)
    wait_target(env, n0, via="preset")
    n = len(target_msgs(env))
    disable_site(env, page)
    wait_target(env, n, kind="none")
    res = env.app.insert(env.base, "gone")
    assert res["ok"] is False and res["detail"] == "no_target", res
    assert page.input_value("textarea") == ""
