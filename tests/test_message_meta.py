"""Optional 'how sure I was / how fast' note: formatting, delivery router, per-message meta (undo / clear /
questions / Send now) and the worker. Off (the default) must change nothing."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from lingestra.output import ChatSender, ChatSenderBackend, DeliveryRouter, MessageMeta, SendResult, build_meta, format_message
from lingestra.live.recognizer import Recognizer, Event


def ev(conf, lat=0.0, label="w"):
    return NS(kind="sign", label=label, confidence=conf, latency_ms=lat)


# ---------------------------------------------------------------- format_message
META = MessageMeta(0.87, 0.6, 140.0, 3)


def test_off_and_missing_meta_leave_the_text_unchanged():
    assert format_message("Hello there", META, "off") == "Hello there"
    assert format_message("Hello there", None, "newline") == "Hello there"
    assert format_message("Hello there", None, "inline") == "Hello there"


def test_newline_and_inline_footer():
    assert format_message("Hello there", META, "newline") == "Hello there\n(confidence 87%, latency 140 ms)"
    assert format_message("Hello there", META, "inline") == "Hello there (confidence 87%, latency 140 ms)"


def test_empty_text_never_gets_a_footer():
    for mode in ("newline", "inline"):
        assert format_message("", META, mode) == "" and format_message("  ", META, mode) == "  "


def test_partial_meta_omits_the_missing_part():
    assert format_message("hi", MessageMeta(0.5, 0.5, None, 1), "inline") == "hi (confidence 50%)"
    assert format_message("hi", MessageMeta(None, None, 99.6, 1), "inline") == "hi (latency 100 ms)"
    assert format_message("hi", MessageMeta(None, None, None, 1), "newline") == "hi"       # nothing known: no footer


def test_rounding():
    assert format_message("a", MessageMeta(0.8749, 0.8, 140.4, 2), "inline") == "a (confidence 87%, latency 140 ms)"
    assert format_message("a", MessageMeta(0.876, 0.8, 140.6, 2), "inline") == "a (confidence 88%, latency 141 ms)"
    assert format_message("a", MessageMeta(1.0, 1.0, 0.2, 1), "inline") == "a (confidence 100%, latency 0 ms)"


@pytest.mark.parametrize("mode", ["", "OFF", "bogus", None, 3])
def test_unknown_mode_is_off(mode):
    assert format_message("Hello", META, mode) == "Hello"


# ---------------------------------------------------------------- build_meta
def test_build_meta_from_events():
    m = build_meta([ev(0.9, 100), ev(0.6, 0.0), ev(0.9, 200)])
    assert m.words == 3 and m.confidence_mean == pytest.approx(0.8) and m.confidence_min == 0.6
    assert m.latency_ms == pytest.approx(150.0)                  # the event without a measurement is ignored
    m = build_meta([ev(1.0, 0.0)])
    assert m.latency_ms is None and m.confidence_mean == 1.0 and m.words == 1
    assert build_meta([]) is None and build_meta(None) is None


# ---------------------------------------------------------------- DeliveryRouter
class Fake:
    def __init__(self, ok=True, boom=False):
        self.ok, self.boom, self.got = ok, boom, []

    def deliver(self, text):
        self.got.append(text)
        if self.boom:
            raise RuntimeError("down")
        return SendResult(self.ok, "fake", "d")


def test_router_formats_before_delivery():
    a = Fake(); r = DeliveryRouter({"clipboard": a})
    assert r.send("Hi", META, "newline").ok
    assert a.got == ["Hi\n(confidence 87%, latency 140 ms)"]


def test_router_off_is_identical_to_calling_the_backend():
    a = Fake(); b = Fake()
    assert DeliveryRouter({"clipboard": a}).send("Hi") == b.deliver("Hi")
    DeliveryRouter({"clipboard": a}).send("Hi", META, "off")
    assert a.got == b.got + ["Hi"] and a.got[0] == "Hi"


def test_router_falls_back_on_failure_and_on_exception():
    a, b = Fake(ok=False), Fake()
    r = DeliveryRouter({"clipboard": a, "other": b}, fallback="other")
    assert r.send("Hi", META, "inline").ok and a.got == b.got == ["Hi (confidence 87%, latency 140 ms)"]
    a2 = Fake(boom=True); b2 = Fake()
    assert DeliveryRouter({"clipboard": a2, "other": b2}, fallback="other").send("Hi").ok and b2.got == ["Hi"]
    assert DeliveryRouter({"clipboard": a2, "other": Fake(ok=False)}, fallback="other").send("Hi").ok is False


def test_router_without_fallback_behaves_like_the_backend():
    assert DeliveryRouter({"clipboard": Fake(ok=False)}).send("Hi").ok is False
    with pytest.raises(RuntimeError):
        DeliveryRouter({"clipboard": Fake(boom=True)}).send("Hi")       # same as ChatSender.send raising
    assert DeliveryRouter({}).send("Hi").ok is False                    # unknown backend: a plain failure
    sel = Fake(); other = Fake()
    DeliveryRouter({"clipboard": other, "x": sel}).send("Hi", backend="x"); assert sel.got == ["Hi"] and not other.got


def test_chat_sender_backend_wraps_the_existing_sender():
    class Clip:
        def __init__(self): self.t = None
        def copy(self, t): self.t = t; return True
    class Kb:
        def paste(self, enter): pass
    clip = Clip()
    r = DeliveryRouter({"clipboard": ChatSenderBackend(ChatSender(clipboard=clip, keyboard=Kb()))})
    assert r.send("Hello", META, "inline").method == "clipboard+paste"
    assert clip.t == "Hello (confidence 87%, latency 140 ms)"
    assert r.send("  ", META, "inline").ok is False                      # empty stays empty (and fails as before)


# ---------------------------------------------------------------- per-message meta from the recogniser
def _rec3():
    import test_continuous as tc
    return tc, Recognizer(None, templates=tc.templates(["alpha", "beta", "gamma"]))


def _stream_words(tc, rec, names):
    ch, _ = tc.named(names)
    st = tc.stream(ch, tail_s=0.2)[0]              # not flushed: the words wait in rec.words
    rec.reset()
    out = []
    for i, f in enumerate(st):
        out += rec.push_frame(f, i / tc.FPS)
    return out


def test_sentence_event_carries_the_events_of_its_words_only():
    tc, rec = _rec3()
    ev_ = _stream_words(tc, rec, ["alpha", "beta", "gamma"])
    assert rec.words == ["alpha", "beta", "gamma"]
    rec.undo_last_word()                           # 3 words, the last one undone
    (s,) = rec.flush_sentence()
    assert s.kind == "sentence" and s.label == "alpha beta"
    assert [e.label for e in s.word_events] == ["alpha", "beta"]
    assert all(e.kind == "sign" for e in s.word_events)
    meta = build_meta(s.word_events)
    assert meta.words == 2 and 0 < meta.confidence_mean <= 1 and meta.latency_ms and meta.latency_ms > 0
    gamma = [e for e in ev_ if e.kind == "sign" and e.label == "gamma"][0]
    assert gamma not in s.word_events
    assert rec.words == [] and rec.flush_sentence() == []


def test_clear_then_new_words_start_a_new_message():
    tc, rec = _rec3()
    _stream_words(tc, rec, ["alpha", "beta"])
    rec.clear_words()
    assert rec.flush_sentence() == []
    _stream_words(tc, rec, ["gamma"])
    (s,) = rec.flush_sentence()
    assert s.label == "gamma" and [e.label for e in s.word_events] == ["gamma"]


def test_picked_word_replaces_the_question_and_skipped_word_is_left_out():
    rec = Recognizer(None)
    hole = object()
    rec.words = [rec_word(rec, "a", 0.9, 10.0), hole, rec_word(rec, "c", 0.7, 30.0)]
    rec.pending = {"hole": hole, "source": 'personal'}
    (picked,) = rec.confirm("b")
    (s,) = rec.flush_sentence()
    assert s.label == "a b c" and [e.label for e in s.word_events] == ["a", "b", "c"] and s.word_events[1] is picked
    rec.words = [rec_word(rec, "a", 0.9, 10.0), hole]
    rec.pending = {"hole": hole, "source": 'personal'}
    rec.skip()                                     # Skip: the question and its placeholder go
    (s,) = rec.flush_sentence()
    assert s.label == "a" and [e.label for e in s.word_events] == ["a"]


def rec_word(rec, label, conf, lat):
    from lingestra.live.recognizer import Word
    return Word(label, Event("sign", label, conf, lat))


def test_event_and_plain_word_lists_still_work():
    e = Event("sentence", "x", 1.0, 0.0)
    assert e.word_events == []                     # old construction keeps working
    rec = Recognizer(None); rec.words = ["x", "y"]  # plain strings (older callers / tests)
    (s,) = rec.flush_sentence()
    assert s.label == "x y" and s.word_events == []


# ---------------------------------------------------------------- worker: what is actually sent
def _worker(mode, sink):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from lingestra.app import worker as W

    class Backend:
        def deliver(self, text):
            sink.append(text); return SendResult(True, "clipboard-only", "x")

    w = W.RecognitionWorker("webcam", None, send_mode="clipboard", meta_mode=mode)
    w._router = DeliveryRouter({"clipboard": Backend()})
    w._sender = None
    return w


def test_worker_sends_the_note_only_when_asked_and_matches_the_remaining_words():
    tc, rec = _rec3()
    _stream_words(tc, rec, ["alpha", "beta", "gamma"])
    rec.undo_last_word()
    (s,) = rec.flush_sentence()
    sink_off, sink_new, sink_in, sig = [], [], [], []
    w = _worker("off", sink_off); w.sent.connect(lambda t, ok, d: sig.append((t, ok)))
    w._send(s.label, s.word_events)
    assert sink_off == ["alpha beta"] and sig == [("alpha beta", True)]           # byte-identical to before
    w = _worker("newline", sink_new); w._send(s.label, s.word_events)
    w = _worker("inline", sink_in); w._send(s.label, s.word_events)
    m = build_meta(s.word_events)
    foot = f"(confidence {round(m.confidence_mean * 100)}%, latency {round(m.latency_ms)} ms)"
    assert sink_new == [f"alpha beta\n{foot}"] and sink_in == [f"alpha beta {foot}"]
    w = _worker("newline", [])
    w._send("alpha beta", None)                                                    # no events known: text unchanged
    assert w.meta_mode == "newline"


def test_worker_handle_events_passes_the_message_events_and_ui_text_has_no_note():
    sink, sig = [], []
    w = _worker("inline", sink); w.sent.connect(lambda t, ok, d: sig.append(t))
    a, b = Event("sign", "a", 0.9, 100.0), Event("sign", "b", 0.7, 200.0)
    w._handle_events([Event("sentence", "a b", 1.0, 0.0, word_events=[a, b])], None)
    assert sink == ["a b (confidence 80%, latency 150 ms)"] and sig == ["a b"]    # the history row matches on the plain text
    w.meta_mode = "off"                                                            # live change, no restart
    w._handle_events([Event("sentence", "a b", 1.0, 0.0, word_events=[a, b])], None)
    assert sink[-1] == "a b"


def test_router_passes_submit_only_to_a_backend_that_supports_it():
    class Sub(Fake):
        supports_submit = True
        def deliver(self, text, submit=False):
            self.got.append((text, submit)); return SendResult(self.ok, "sub", "d")
    s, clip = Sub(), Fake()
    r = DeliveryRouter({"clipboard": clip, "extension": s}, default="clipboard", fallback="clipboard")
    assert r.send("Hi", backend="extension", submit=True).ok and s.got == [("Hi", True)]
    assert r.send("Hi", backend="extension").ok and s.got[-1] == ("Hi", False)
    r.send("Yo", submit=True)                                       # the clipboard backend never gets the flag
    assert clip.got == ["Yo"]
    s2 = Sub(ok=False)                                              # extension failed: the fallback does not submit
    r2 = DeliveryRouter({"clipboard": clip, "extension": s2}, default="clipboard", fallback="clipboard")
    r2.send("Z", backend="extension", submit=True)
    assert s2.got == [("Z", True)] and clip.got[-1] == "Z"
    r.send("  ", backend="extension", submit=True)
    assert s.got[-1] == ("  ", False)                               # blank text is never submitted
