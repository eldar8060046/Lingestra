"""Variants: several signs (ids) for one word are separate matcher classes; the output stays the label text.
Synthetic streams, deterministic (tests/synth.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from lingestra.live.matcher import MatcherConfig, PersonalMatcher     # noqa: E402
from lingestra.live.recognizer import Recognizer                       # noqa: E402
from synth import FPS, SIGNS, sign, stream                             # noqa: E402


def take(name, seed=None):
    return sign(name, noise=0.0 if seed is None else 0.002, rng=None if seed is None else np.random.default_rng(seed))


def tpl(id_, label, name, takes=1, **kw):
    return dict(id=id_, label=label, frames=[take(name, t or None) for t in range(takes)], **kw)


def build(*templates):
    m = PersonalMatcher()
    m.set_templates(list(templates))
    return m


def two_variants(takes=1):
    return build(tpl("v1", "hello", "alpha", takes), tpl("v2", "hello", "beta", takes), tpl("o", "other", "gamma", takes))


def test_same_label_different_ids_are_separate_classes():
    m = two_variants()
    assert m.labels == ["hello", "hello", "other"] and m.class_ids == ["v1", "v2", "o"]
    assert m.class_label == m.labels and m.classes_of("hello") == [0, 1]
    assert len(m.thr) == 3 and m.n_takes == 3
    assert [m.variant_id(i) for i in range(3)] == ["v1", "v2", "o"] and m.variant_id(7) is None


@pytest.mark.parametrize("name,vid", [("alpha", "v1"), ("beta", "v2")])
def test_each_variant_recognised_by_its_own_movement(name, vid):
    r = two_variants().classify(take(name), trim=False)
    assert r.kind == "sign" and r.label == "hello" and r.variant_id == vid


def test_output_text_is_the_shared_label_and_unrelated_sign_unaffected():
    m = two_variants()
    r = m.classify(take("gamma"), trim=False)
    assert (r.kind, r.label, r.variant_id) == ("sign", "other", "o")
    assert m.classify(take("delta"), trim=False).kind == "unknown"       # not enrolled


def test_candidates_never_list_a_label_twice():
    m = two_variants()
    d, _ = m.distances(take("alpha"), trim=False)
    assert len(d) == 3                                                   # one distance per variant class
    r = m.decide(d)
    labs = [c[0] for c in r.candidates]
    assert len(labs) == len(set(labs)) and labs[0] == "hello"
    # two near-equal variants of one word must not turn into a 'clarify' between the word and itself
    a = take("alpha")
    twin = build(dict(id="a", label="w", frames=[a]), dict(id="b", label="w", frames=[a.copy()]))
    r = twin.classify(a, trim=False)
    assert r.kind == "sign" and r.label == "w" and [c[0] for c in r.candidates] == ["w"]


def test_clarify_suggestions_collapse_variants():
    a = take("alpha")
    m = build(dict(id="1", label="one", frames=[a]), dict(id="1b", label="one", frames=[take("alpha", 3)]),
              dict(id="2", label="two", frames=[a.copy()]))
    r = m.classify(a, trim=False)
    labs = [c[0] for c in r.candidates]
    assert len(labs) == len(set(labs)) and set(labs) >= {"one", "two"}
    assert r.kind in ("clarify", "sign")
    if r.kind == "clarify":
        assert {c[0] for c in r.candidates[:2]} == {"one", "two"}


def test_best_scoring_variant_is_reported_even_when_listed_second():
    m = build(tpl("far", "w", "delta"), tpl("near", "w", "alpha"))
    r = m.classify(take("alpha"), trim=False)
    assert r.variant_id == "near" and r.label == "w"


def test_calibration_is_per_variant():
    m = build(tpl("v1", "w", "alpha", takes=3), tpl("v2", "w", "beta", takes=1), tpl("o", "x", "gamma", takes=3))
    li1, li2 = m.classes_of("w")
    assert m.thr[li2] == m.cfg.default_thr                               # single-take variant: documented default
    exp = float(np.clip(m.cfg.thr_margin * max(m.calibration["by_class"]["v1"]), m.cfg.thr_lo, m.cfg.thr_hi))
    assert abs(m.thr[li1] - exp) < 1e-9 and len(m.calibration["by_class"]["v1"]) == 3
    assert "v2" not in m.calibration["by_class"]
    assert "w#v1" in m.calibration["loo"] and "x" in m.calibration["loo"]  # pooled-label name only when unambiguous


def test_pooling_would_have_polluted_the_calibration():
    # Two different signs as ONE class: their leave-one-out distance is huge, the threshold hits the ceiling.
    pooled = build(dict(id="p", label="w", frames=[take("alpha"), take("beta")]))
    sep = build(tpl("v1", "w", "alpha", takes=2), tpl("v2", "w", "beta", takes=2))
    assert pooled.thr[0] >= sep.thr.max()
    assert sep.thr.max() < pooled.cfg.thr_hi


def test_single_variant_labels_behave_as_before():
    names = ["alpha", "beta", "gamma"]
    new = build(*[tpl(f"id{k}", n, n, takes=2) for k, n in enumerate(names)])
    old = build(*[tpl(f"id{k}", n, n, takes=2) for k, n in enumerate(names)])
    assert new.labels == names and np.allclose(new.thr, old.thr)
    r = new.classify(take("beta"), trim=False)
    assert (r.kind, r.label, r.variant_id) == ("sign", "beta", "id1")


def test_same_id_twice_is_one_class():
    m = build(tpl("s", "w", "alpha"), tpl("s", "w", "alpha"), tpl("o", "x", "beta"))
    assert m.labels == ["w", "x"] and m.class_ids == ["s", "o"] and m.n_takes == 3
    r = m.classify(take("alpha"), trim=False)
    assert r.label == "w" and r.variant_id == "s"


def test_merged_ids_pool_and_explicit_sign_key_pools():
    from lingestra import labels as L
    mid = next(iter(L.MERGE_TO))
    m = build(tpl("base", "w", "alpha", takes=2), tpl(mid, "w", "alpha", takes=1), tpl("v2", "w", "beta"))
    assert m.labels == ["w", "w"] and m.class_ids == ["base", "v2"] and m.n_takes == 4    # merged id joins its base sign
    k = build(tpl("a", "w", "alpha", sign="S"), tpl("b", "w", "alpha", sign="S"), tpl("c", "w", "beta"))
    assert k.labels == ["w", "w"] and k.n_takes == 3


def test_templates_without_id_still_pool_by_label():
    m = build(dict(label="w", frames=[take("alpha")]), dict(label="w", frames=[take("beta")]))
    assert m.labels == ["w"] and m.n_takes == 2


def test_decode_sequence_variants_carry_ids_and_label():
    m = two_variants()
    ep = stream(sign("beta"), tail_s=0.3)[0]
    segs = m.decode_sequence(ep, fps=FPS)
    words = [(s.label, s.variant_id) for s in segs if s.kind == "sign"]
    assert words == [("hello", "v2")]


def test_continuous_recogniser_emits_label_with_variant_id():
    rec = Recognizer(None, templates=[tpl("v1", "hello", "alpha"), tpl("v2", "hello", "beta"), tpl("o", "other", "gamma")])
    evs = []
    for k, name in enumerate(("beta", "alpha")):
        raw = stream(sign(name), tail_s=0.3)[0]
        rec.reset()
        evs += [e for i, f in enumerate(raw) for e in rec.push_frame(f, 100 * k + i / FPS) if e.kind == "sign"]
    assert [(e.label, e.variant_id) for e in evs][:2] == [("hello", "v2"), ("hello", "v1")]


def _hint(rec, name, label, variant_id=None):
    win = np.array(stream(sign(name), tail_s=0.3)[0])
    rec.pending = dict(t=0.0, candidates=[(label, 0.6)], source="personal", window=win, fps=FPS)
    rec.last_t = 50.0 + len(getattr(rec, "_learned_t", {}))
    ev = rec.confirm(label, variant_id) if variant_id else rec.confirm(label)
    return ev[0].learn


def test_learning_goes_to_the_variant_that_matched_best():
    ts = [tpl("v1", "hello", "alpha"), tpl("v2", "hello", "beta")]
    rec = Recognizer(None, templates=ts)
    h = _hint(rec, "beta", "hello")
    assert h and h["ok"] and h["sign_id"] == "v2" and h["label"] == "hello"
    rec2 = Recognizer(None, templates=ts)
    h = _hint(rec2, "alpha", "hello")
    assert h and h["ok"] and h["sign_id"] == "v1"                         # not simply the first id of the label


def test_learning_respects_an_explicit_variant_pick():
    rec = Recognizer(None, templates=[tpl("v1", "hello", "alpha"), tpl("v2", "hello", "beta")])
    h = _hint(rec, "alpha", "hello", variant_id="v1")
    assert h and h["ok"] and h["sign_id"] == "v1"
    rec = Recognizer(None, templates=[tpl("v1", "hello", "alpha"), tpl("v2", "hello", "beta")])
    h = _hint(rec, "alpha", "hello", variant_id="v2")                     # the pick wins over the best match
    assert h and h["sign_id"] == "v2"
    rec = Recognizer(None, templates=[tpl("v1", "hello", "alpha"), tpl("v2", "hello", "beta")])
    assert _hint(rec, "alpha", "hello", variant_id="nope")["sign_id"] == "v1"   # unknown pick: falls back to the best match


def test_learning_unknown_label_teaches_nothing_and_single_variant_unchanged():
    rec = Recognizer(None, templates=[tpl("only", "solo", "alpha")])
    assert _hint(rec, "alpha", "missing") is None
    h = _hint(rec, "alpha", "solo")
    assert h["ok"] and h["sign_id"] == "only"


def test_clarify_never_pairs_a_sign_with_itself():
    # best raw distance is OVER its own (tight) threshold, the runner-up is within its own: the question must name two signs
    m = build(tpl("a", "one", "alpha"), tpl("b", "two", "beta"))
    m.thr = np.array([0.1, 0.45])
    d = np.array([0.11, 0.2])
    r = m.decide(d)
    labs = [c[0] for c in r.candidates]
    assert len(labs) == len(set(labs))
    assert r.kind == "clarify" and {c[0] for c in r.candidates[:2]} == {"one", "two"}
