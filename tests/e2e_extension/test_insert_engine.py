"""Tests for the extension InsertionEngine against local HTML fixtures (headless Chromium)."""
import pytest

pytest.importorskip("playwright")

from helpers import ENGINE, run_insert  # noqa: E402

ALL_METHODS = ["input-event", "exec-command", "paste-event", "value-setter"]


def caret(page, sel="#f"):
    return page.evaluate("s => { const e = document.querySelector(s); return [e.selectionStart, e.selectionEnd]; }", sel)


def value(page, sel="#f"):
    return page.evaluate("s => document.querySelector(s).value", sel)


def set_field(page, text, start, end=None, sel="#f"):
    page.focus(sel)
    page.evaluate(
        "([s, t, a, b]) => { const e = document.querySelector(s); e.value = t; e.setSelectionRange(a, b); }",
        [sel, text, start, start if end is None else end],
    )


def no_enter_or_submit(page):
    assert page.evaluate("window.__enter || 0") == 0
    assert page.evaluate("(window.__submitted || 0) + (window.__sent || 0)") == 0


# ---- plain fields -------------------------------------------------------------------------------
def test_engine_file_is_a_classic_script():
    src = ENGINE.read_text()
    assert "window.__lingestraInsert" in src or "__lingestraInsert" in src
    assert "eval(" not in src and "fetch(" not in src and "XMLHttpRequest" not in src


def test_input_inserts_at_caret_and_moves_caret(open_page):
    page = open_page("plain_input.html")
    set_field(page, "hello world", 5)
    res = run_insert(page, ",")
    assert res == {"ok": True, "method": "input-event", "verified": True}
    assert value(page) == "hello, world"
    assert caret(page) == [6, 6]


def test_input_replaces_selection(open_page):
    page = open_page("plain_input.html")
    set_field(page, "hello big world", 6, 9)
    res = run_insert(page, "small")
    assert res["ok"] and res["verified"]
    assert value(page) == "hello small world"
    assert caret(page) == [11, 11]


def test_input_empty_field_and_identical_text(open_page):
    page = open_page("plain_input.html")
    set_field(page, "hi", 0, 2)
    res = run_insert(page, "hi")  # replacing "hi" by "hi" must still verify
    assert res["ok"] and res["verified"] and value(page) == "hi"


def test_input_newlines_become_single_space(open_page):
    page = open_page("plain_input.html")
    set_field(page, "", 0)
    res = run_insert(page, "Hello there\n\n[meta: 0.93]")
    assert res["ok"] and res["verified"]
    assert value(page) == "Hello there [meta: 0.93]"
    no_enter_or_submit(page)


@pytest.mark.parametrize("sel", ["#email", "#search"])
def test_other_text_like_inputs(open_page, sel):
    page = open_page("plain_input.html")
    page.focus(sel)
    res = run_insert(page, "a b")
    assert res["ok"] and res["verified"]
    assert value(page, sel) == "a b"


@pytest.mark.parametrize("sel", ["#num", "#ro", "#dis"])
def test_non_text_inputs_are_not_targets(open_page, sel):
    page = open_page("plain_input.html")
    res = run_insert(page, "x", target=sel)
    assert res == {"ok": False, "method": "none", "verified": False, "error": "no_target"}


def test_no_target_when_nothing_focused(open_page):
    page = open_page("plain_input.html")
    assert run_insert(page, "x")["error"] == "no_target"


def test_textarea_keeps_newlines(open_page):
    page = open_page("textarea.html")
    set_field(page, "ab", 1)
    res = run_insert(page, "X\nY\nZ")
    assert res["ok"] and res["verified"]
    assert value(page) == "aX\nY\nZb"
    assert caret(page) == [6, 6]
    no_enter_or_submit(page)


# ---- controlled inputs ---------------------------------------------------------------------------
def test_react_style_controlled_input_updates_state(open_page):
    page = open_page("controlled.html?mode=react")
    page.focus("#f")
    res = run_insert(page, "hello")
    assert res == {"ok": True, "method": "input-event", "verified": True}
    assert page.evaluate("window.__state") == "hello" and value(page) == "hello"


def test_react_style_plain_value_setter_alone_fails(open_page):
    """A bare `el.value = x` is swallowed by the tracker: this is why the native setter comes first."""
    page = open_page("controlled.html?mode=react")
    page.focus("#f")
    res = run_insert(page, "hello", methods=["value-setter"])
    assert not res["ok"] and res["error"] == "not_verified"
    assert value(page) == "" and page.evaluate("window.__state") == ""


def test_synthetic_event_rejecting_input_falls_back_to_exec_command(open_page):
    page = open_page("controlled.html?mode=reject-synthetic")
    page.focus("#f")
    res = run_insert(page, "hello")
    assert res == {"ok": True, "method": "exec-command", "verified": True}
    assert page.evaluate("window.__state") == "hello"


# ---- contenteditable -----------------------------------------------------------------------------
def test_contenteditable_exec_command_and_line_breaks(open_page):
    page = open_page("contenteditable.html")
    page.focus("#f")
    res = run_insert(page, "line one\nline two")
    assert res == {"ok": True, "method": "exec-command", "verified": True}
    html = page.evaluate("document.getElementById('f').innerHTML")
    assert "line one" in html and "line two" in html and ("<br" in html or "\n" in html)
    assert page.evaluate("document.getElementById('f').innerText") == "line one\nline two"
    no_enter_or_submit(page)


def test_contenteditable_inserts_at_caret(open_page):
    page = open_page("contenteditable.html")
    page.evaluate("document.getElementById('f').textContent = 'abcd'")
    page.focus("#f")
    page.evaluate("""() => { const t = document.getElementById('f').firstChild; const r = document.createRange();
        r.setStart(t, 2); r.collapse(true); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }""")
    res = run_insert(page, "XY")
    assert res["ok"] and res["verified"]
    assert page.evaluate("document.getElementById('f').textContent") == "abXYcd"
    # caret sits right after the inserted text
    assert page.evaluate("() => { const r = getSelection().getRangeAt(0); return r.startContainer.textContent.slice(0, r.startOffset); }") == "abXY"


def test_contenteditable_caret_goes_to_end_when_selection_elsewhere(open_page):
    page = open_page("contenteditable.html")
    page.evaluate("document.getElementById('f').textContent = 'abc'")
    page.focus("#f")
    page.evaluate("getSelection().removeAllRanges()")
    assert run_insert(page, "Z")["verified"]
    assert page.evaluate("document.getElementById('f').textContent") == "abcZ"


def test_nested_contenteditable_resolves_to_editing_host(open_page):
    page = open_page("contenteditable.html")
    res = run_insert(page, " more", target="#inner")
    assert res["ok"] and res["verified"]
    assert page.evaluate("document.getElementById('nested').textContent") == "nested text more"


# ---- rich chat-like editors ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode,method",
    [("exec", "exec-command"), ("beforeinput", "input-event"), ("paste-only", "paste-event"), ("none", "value-setter")],
)
def test_rich_chat_each_fallback(open_page, mode, method):
    page = open_page(f"rich_chat.html?mode={mode}")
    page.focus("#f")
    res = run_insert(page, "Hi team\n[meta]")
    assert res == {"ok": True, "method": method, "verified": True}, mode
    assert page.evaluate("document.getElementById('f').innerText") == "Hi team\n[meta]"
    assert page.evaluate("window.__draft").startswith("Hi team")  # the page's input listener saw it
    assert page.evaluate("document.getElementById('send').disabled") is False
    assert page.evaluate("document.getElementById('f').querySelectorAll('br').length") == 1
    no_enter_or_submit(page)


def test_rich_chat_never_duplicates_text(open_page):
    page = open_page("rich_chat.html?mode=beforeinput")
    page.focus("#f")
    run_insert(page, "once")
    assert page.evaluate("document.getElementById('f').textContent") == "once"


# ---- password ------------------------------------------------------------------------------------
def test_password_rejected_without_confirmation(open_page):
    page = open_page("password.html")
    page.focus("#f")
    res = run_insert(page, "secret")
    assert res == {"ok": False, "method": "none", "verified": False, "error": "password_not_allowed"}
    assert value(page) == ""


def test_password_accepted_with_confirmation(open_page):
    page = open_page("password.html")
    page.focus("#f")
    res = run_insert(page, "secret\nmore", allowPassword=True)
    assert res["ok"] and res["verified"]
    assert value(page) == "secret more"


# ---- shadow DOM and iframes ----------------------------------------------------------------------
def test_open_shadow_root_input_is_found_through_active_element(open_page):
    page = open_page("shadow.html")
    page.evaluate("document.getElementById('host').shadowRoot.getElementById('f').focus()")
    res = run_insert(page, "shadowed")
    assert res["ok"] and res["verified"]
    assert page.evaluate("document.getElementById('host').shadowRoot.getElementById('f').value") == "shadowed"


def test_open_shadow_root_contenteditable(open_page):
    page = open_page("shadow.html")
    page.evaluate("document.getElementById('host').shadowRoot.getElementById('ce').focus()")
    res = run_insert(page, "in shadow")
    assert res["ok"] and res["verified"], res
    assert page.evaluate("document.getElementById('host').shadowRoot.getElementById('ce').textContent") == "in shadow"


def test_iframe_input_via_frame_engine(open_page):
    page = open_page("iframe.html")
    frame = next(f for f in page.frames if f != page.main_frame)
    frame.add_script_tag(path=str(ENGINE))
    frame.focus("#f")
    res = run_insert(frame, "framed")
    assert res == {"ok": True, "method": "input-event", "verified": True}
    assert frame.evaluate("document.getElementById('f').value") == "framed"
    assert page.evaluate("document.getElementById('top').value") == ""


# ---- misc ----------------------------------------------------------------------------------------
def test_empty_text_is_a_verified_noop(open_page):
    page = open_page("plain_input.html")
    page.focus("#f")
    assert run_insert(page, "") == {"ok": True, "method": "none", "verified": True}


def test_non_string_text_rejected(open_page):
    page = open_page("plain_input.html")
    page.focus("#f")
    assert page.evaluate("window.__lingestraInsert.insert(42)")["error"] == "bad_text"


# ---- forced-method matrix: which method works on which fixture ------------------------------------------
MATRIX = {
    "plain_input.html": {"input-event", "exec-command", "value-setter"},
    "textarea.html": {"input-event", "exec-command", "value-setter"},
    "controlled.html?mode=react": {"input-event", "exec-command"},
    "controlled.html?mode=reject-synthetic": {"exec-command"},
    "contenteditable.html": {"exec-command", "value-setter"},
    "rich_chat.html?mode=exec": {"exec-command", "value-setter"},
    "rich_chat.html?mode=beforeinput": {"input-event", "exec-command", "value-setter"},
    "rich_chat.html?mode=paste-only": {"paste-event", "value-setter"},
    "rich_chat.html?mode=none": {"value-setter"},
}


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("fixture", list(MATRIX))
def test_method_matrix(open_page, fixture, method):
    page = open_page(fixture)
    page.focus("#f")
    res = run_insert(page, "ab\ncd", methods=[method])
    assert res["ok"] is (method in MATRIX[fixture]), (fixture, method, res)
    if res["ok"]:
        assert res["method"] == method and res["verified"] is True
    no_enter_or_submit(page)


# ---- opt-in submit ("Press Send for me after typing") -----------------------------------------------------------
def msgs(page):
    return page.evaluate("window.__msgs")


def test_submit_is_off_by_default_and_adds_no_key(open_page):
    page = open_page("chat_enter.html")
    page.focus("#f")
    res = run_insert(page, "hello")                       # no submit option at all
    assert res == {"ok": True, "method": "input-event", "verified": True}
    assert msgs(page) == [] and value(page) == "hello" and page.evaluate("window.__enter") == 0
    res = run_insert(page, " again", submit=False)
    assert "submitted" not in res and msgs(page) == [] and page.evaluate("window.__enter") == 0


def test_submit_enter_key_sequence_sends_once(open_page):
    page = open_page("chat_enter.html")
    page.evaluate("""() => { window.__keys = [];
        for (const t of ['keydown', 'keypress', 'keyup'])
          document.getElementById('f').addEventListener(t, (e) => window.__keys.push(
            [e.type, e.key, e.code, e.keyCode, e.which, e.bubbles, e.cancelable, e.shiftKey, e.ctrlKey]));
    }""")
    page.focus("#f")
    res = run_insert(page, "hello there", submit=True)
    assert res == {"ok": True, "method": "input-event", "verified": True, "submitted": True}
    assert msgs(page) == ["hello there"] and value(page) == ""
    assert page.evaluate("document.getElementById('log').textContent") == "hello there"
    assert page.evaluate("window.__keys") == [
        ["keydown", "Enter", "Enter", 13, 13, True, True, False, False],
        ["keypress", "Enter", "Enter", 13, 13, True, True, False, False],
        ["keyup", "Enter", "Enter", 13, 13, True, True, False, False]]


def test_submit_falls_back_to_the_send_button(open_page):
    page = open_page("chat_button.html")
    page.click("#f")
    res = run_insert(page, "hi from a sign\nsecond line", submit=True)
    assert res["ok"] and res["verified"] and res["submitted"] is True, res
    assert msgs(page) == ["hi from a signsecond line"] and page.evaluate("document.getElementById('f').textContent") == ""
    assert page.evaluate("window.__enter") == 1               # Enter was tried first, did nothing


def test_submit_reports_false_when_nothing_can_send(open_page):
    page = open_page("chat_none.html")
    page.focus("#f")
    res = run_insert(page, "stays here", submit=True)
    assert res == {"ok": True, "method": "input-event", "verified": True, "submitted": False}
    assert msgs(page) == [] and value(page) == "stays here"


def test_submit_waits_for_a_slow_handler_and_never_sends_twice(open_page):
    page = open_page("chat_slow.html")                       # Enter clears after 400 ms; a Send button would duplicate
    page.focus("#f")
    res = run_insert(page, "only once", submit=True)
    assert res["ok"] and res["submitted"] is True, res
    page.wait_for_timeout(900)
    assert msgs(page) == ["only once"]


def test_submit_never_for_password_fields(open_page):
    page = open_page("chat_password.html")
    page.focus("#f")
    res = run_insert(page, "hunter2", allowPassword=True, submit=True)
    assert res == {"ok": True, "method": "input-event", "verified": True, "submitted": False}
    assert msgs(page) == [] and value(page) == "hunter2" and page.evaluate("window.__enter") == 0


def test_submit_never_for_empty_text(open_page):
    page = open_page("chat_enter.html")
    page.focus("#f")
    res = run_insert(page, "", submit=True)
    assert res == {"ok": True, "method": "none", "verified": True, "submitted": False}
    assert msgs(page) == [] and page.evaluate("window.__enter") == 0
    page.evaluate("document.getElementById('f').value = 'draft'")
    res = run_insert(page, "\n\n", submit=True)               # whitespace only is not a message either
    assert res["submitted"] is False and msgs(page) == [] and page.evaluate("window.__enter") == 0


def test_submit_never_when_the_insert_was_not_verified(open_page):
    page = open_page("chat_enter.html")
    page.evaluate("""() => { const f = document.getElementById('f');
        f.addEventListener('beforeinput', (e) => e.preventDefault(), true);
        f.addEventListener('input', (e) => { f.value = ''; }, true); }""")
    page.focus("#f")
    res = run_insert(page, "refused", submit=True, methods=["input-event"])
    assert res["ok"] is False and res["error"] == "not_verified" and "submitted" not in res
    assert msgs(page) == [] and page.evaluate("window.__enter") == 0


def test_submit_no_target_never_presses_enter(open_page):
    page = open_page("chat_enter.html")
    page.evaluate("document.activeElement && document.activeElement.blur()")
    res = run_insert(page, "x", submit=True)
    assert res["ok"] is False and res["error"] == "no_target"
    assert msgs(page) == [] and page.evaluate("window.__enter") == 0


def test_submit_single_line_input_in_a_form_clicks_the_submit_button(open_page):
    page = open_page("chat_form.html")
    page.focus("#f")
    res = run_insert(page, "one line\nonly", submit=True)
    assert res["submitted"] is True and msgs(page) == ["one line only"]


def test_submit_single_line_input_without_button_uses_request_submit(open_page):
    page = open_page("chat_formonly.html")
    page.focus("#f")
    res = run_insert(page, "no button", submit=True)
    assert res["submitted"] is True and msgs(page) == ["no button"]


def test_submit_disabled_send_button_is_not_clicked(open_page):
    page = open_page("chat_button.html")
    page.click("#f")
    page.evaluate("""() => { Object.defineProperty(document.getElementById('send'), 'disabled',
        { get: () => true, set: () => {} }); }""")                      # the page never enables the button
    res = run_insert(page, "blocked", submit=True)
    assert res["ok"] and res["submitted"] is False and msgs(page) == []
