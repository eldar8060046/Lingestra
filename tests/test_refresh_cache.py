"""Fast refresh (docs/sign_library_design.md, E): the caches must not change any result.

* SignLibrary.templates() caches decrypted takes: after every write path the output must equal what a freshly
  opened library (empty caches) returns.
* PersonalMatcher caches the leave-one-out calibration per class: a long-lived matcher fed an evolving set of
  templates must equal a brand-new matcher on the same set (labels, class ids, thresholds, calibration, stacked
  arrays, distances and classify() results), and unchanged classes must not be recalibrated.
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from lingestra import library as LIB                                    # noqa: E402
from lingestra.library import SignLibrary                               # noqa: E402
from lingestra.live import matcher as M                                 # noqa: E402
from lingestra.live.matcher import MatcherConfig, PersonalMatcher       # noqa: E402
from lingestra.labels import MERGE_TO                                   # noqa: E402
from lingestra.security.store import SecureStore                        # noqa: E402
from synth import SIGNS, sign                                           # noqa: E402

NAMES = list(SIGNS)


def take(name, seed):
    rng = np.random.default_rng(seed)
    return sign(name, noise=0.002, rng=rng, speed=float(rng.uniform(0.85, 1.2)))


# =============================================================================== matcher
def rand_templates(seed, n=7):
    """Random template set: shared labels (variants), 1-4 takes, a MERGE_TO id pooled into its label."""
    rng = np.random.default_rng(seed)
    labs = ["hello", "thanks", "water", "home"]
    out = []
    for k in range(n):
        name = NAMES[int(rng.integers(len(NAMES)))]
        nt = int(rng.integers(1, 5))
        out.append(dict(id=f"s{k}", label=labs[int(rng.integers(len(labs)))],
                        frames=[take(name, int(rng.integers(10 ** 6))) for _ in range(nt)],
                        fps=[25.0] * nt))
    mid, mlabel = next(iter(MERGE_TO.items()))
    out.append(dict(id=str(mid), label=str(mlabel), frames=[take("alpha", 5), take("alpha", 6)], fps=[25.0, 25.0]))
    out.append(dict(id="m_base", label=str(mlabel), frames=[take("beta", 7), take("beta", 8)], fps=[25.0, 25.0]))
    return out


def queries():
    return [take(n, 900 + i) for i, n in enumerate(NAMES)] + [take("gamma", 77), take("delta", 78)]


def assert_same(a: PersonalMatcher, b: PersonalMatcher):
    assert a.labels == b.labels and a.class_ids == b.class_ids and a.n_takes == b.n_takes
    assert np.array_equal(a.take_label, b.take_label)
    assert np.array_equal(a.thr, b.thr)
    assert a.calibration == b.calibration                                # floats compared exactly
    if a.n_takes:
        assert np.array_equal(a._TX, b._TX) and np.array_equal(a._TM, b._TM) and np.array_equal(a._lens, b._lens)
        assert np.array_equal(a._DX, b._DX) and np.array_equal(a._DM, b._DM) and np.array_equal(a._dlens, b._dlens)
    for q in queries():
        ra, rb = a.classify(q, trim=False), b.classify(q, trim=False)
        assert dataclasses.replace(ra, ms=0) == dataclasses.replace(rb, ms=0)
        if a.ready:
            da, _ = a.distances(q, trim=False)
            db, _ = b.distances(q, trim=False)
            assert np.array_equal(da, db)


def fresh(templates, cfg=None):
    m = PersonalMatcher(cfg)
    m.set_templates(templates)
    return m


@pytest.mark.parametrize("seed", range(4))
def test_evolving_template_sets_equal_a_fresh_matcher(seed):
    rng = np.random.default_rng(100 + seed)
    t = rand_templates(seed)
    m = PersonalMatcher()
    m.set_templates(t)
    assert_same(m, fresh(t))
    for step in range(6):
        kind = step % 6
        t = [dict(x, frames=list(x["frames"]), fps=list(x["fps"])) for x in t]
        if kind == 0:                                                    # a new class
            t.append(dict(id=f"n{seed}", label="water", frames=[take("delta", 500 + seed)], fps=[25.0]))
        elif kind == 1:                                                  # one more take of an existing class
            x = t[int(rng.integers(len(t)))]
            x["frames"].append(take("gamma", 600 + step)); x["fps"].append(25.0)
        elif kind == 2:                                                  # an edited take
            x = t[int(rng.integers(len(t)))]
            x["frames"][0] = take("beta", 700 + step)
        elif kind == 3:                                                  # a removed class
            t.pop(int(rng.integers(len(t))))
        elif kind == 4:                                                  # a removed take (keep one)
            x = next(x for x in t if len(x["frames"]) > 1)
            x["frames"].pop(); x["fps"].pop()
        else:                                                            # reordered input, an fps change
            t = t[::-1]
            t[0]["fps"][0] = 30.0
        m.set_templates(t)
        assert_same(m, fresh(t))


def test_unchanged_classes_are_not_recalibrated(monkeypatch):
    t = rand_templates(1)
    m = PersonalMatcher()
    m.set_templates(t)
    calls = []
    real = M.dtw_batch
    monkeypatch.setattr(M, "dtw_batch", lambda *a, **k: calls.append(1) or real(*a, **k))
    m.set_templates([dict(x) for x in t])                                # the very same set again
    assert calls == []
    t2 = [dict(x) for x in t] + [dict(id="one", label="x", frames=[take("alpha", 3)], fps=[25.0])]
    m.set_templates(t2)                                                  # a new single-take class: nothing to calibrate
    assert calls == []
    t3 = [dict(x, frames=list(x["frames"]), fps=list(x["fps"])) for x in t2]
    t3[0]["frames"].append(take("delta", 12)); t3[0]["fps"].append(25.0)
    m.set_templates(t3)
    n = len(t3[0]["frames"])
    assert len(calls) == n and n >= 2                                    # only the grown class: one DTW batch per take
    assert_same(m, fresh(t3))


def test_cfg_change_invalidates_calibration():
    t = rand_templates(2)
    m = PersonalMatcher()
    m.set_templates(t)
    m.cfg.band = 3
    m.cfg.thr_margin = 1.6
    m.set_templates([dict(x) for x in t])                                # prepare cache hit, calibration must follow cfg
    assert_same(m, fresh(t, dataclasses.replace(m.cfg)))


def test_calibration_cache_is_pruned_to_the_current_set():
    t = rand_templates(3)
    m = PersonalMatcher()
    m.set_templates(t)
    n_multi = len(m._cal_cache)
    assert n_multi >= 3
    m.set_templates(t[:2])
    assert len(m._cal_cache) <= 2
    m.set_templates([])
    assert len(m._cal_cache) <= 2 and not m.ready
    m.set_templates(t)
    assert_same(m, fresh(t))


# =============================================================================== library
@pytest.fixture(autouse=True)
def _no_keyring(monkeypatch):
    monkeypatch.setenv("LINGESTRA_NO_KEYRING", "1")


class Env:
    def __init__(self, tmp_path, dictionary=True):
        self.dir = tmp_path / "store"
        self.root = tmp_path / "root"
        (self.root / "landmarks").mkdir(parents=True)
        if dictionary:
            import json
            man = [dict(id="d1", label="Brown", category="Colors"), dict(id="d2", label="Green", category="Colors")]
            (self.root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            np.save(self.root / "landmarks" / "d1.npy", take("alpha", 1))
            np.save(self.root / "landmarks" / "d2.npy", take("beta", 2))
        self.lib = self.open()

    def open(self):
        return SignLibrary(SecureStore(self.dir), data_root=self.root)

    def reference(self, like):
        """Templates of a freshly opened library (empty caches), in the id order of `like` (the order of a
        reopened library differs from a live one's; that is not what the cache changes)."""
        ref = {t["id"]: t for t in self.open().templates()}
        assert set(ref) == {t["id"] for t in like}
        return [ref[t["id"]] for t in like]

    def check(self, lib=None):
        """The cached library's templates == those of a freshly opened one (empty caches)."""
        lib = lib or self.lib
        got = lib.templates()
        ref = self.reference(got)
        assert [(g["id"], g["label"]) for g in got] == [(r["id"], r["label"]) for r in ref]
        for g, r in zip(got, ref):
            assert g["fps"] == r["fps"] and len(g["frames"]) == len(r["frames"])
            for a, b in zip(g["frames"], r["frames"]):
                assert a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
        assert lib._tcache_bytes == sum(a.nbytes for a in lib._tcache.values())
        assert set(lib._tcache) <= lib._take_keys
        return got


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def counting(lib, monkeypatch):
    calls = []
    real = lib.store.load_blob
    monkeypatch.setattr(lib.store, "load_blob", lambda ns, key: (calls.append(key) if ns == LIB._TAKES else None) or real(ns, key))
    return calls


def test_second_refresh_decrypts_nothing_and_a_new_take_decrypts_one(env, monkeypatch):
    lib = env.lib
    a = lib.add_recorded("Mother", take("alpha", 10))
    b = lib.add_recorded("Father", take("beta", 11))
    lib.add_take(b, take("beta", 12))
    env.check()
    calls = counting(lib, monkeypatch)
    t1 = lib.templates()
    assert calls == []
    n = lib.add_take(a, take("alpha", 13))
    lib.templates()
    assert calls == [f"{a}_t{n}"]
    c = lib.add_recorded("Aunt", take("gamma", 14))
    calls.clear()
    lib.templates()
    assert calls == [f"{c}_t0"]
    assert t1 and all(not f.flags.writeable for x in lib.templates() for f in x["frames"])
    env.check()


def test_every_write_path_invalidates(env):
    lib = env.lib
    a = lib.add_recorded("Mother", take("alpha", 20))
    b = lib.add_recorded("Father", take("beta", 21))
    env.check()
    lib.replace_animation(a, take("gamma", 22))                         # edit a take
    got = {x["id"]: x for x in env.check()}
    assert np.array_equal(got[a]["frames"][0], np.asarray(take("gamma", 22), np.float32), equal_nan=True)
    lib.replace_animation(a, take("delta", 23), fps=30.0)               # change fps (and data)
    assert {x["id"]: x for x in env.check()}[a]["fps"] == [30.0]
    lib.replace_animation(a, take("delta", 24), fps=LIB.OUT_FPS)        # same key, new data again
    env.check()
    n = lib.add_take(b, take("alpha", 25), fps=20.0)
    assert {x["id"]: x for x in env.check()}[b]["fps"][-1] == 20.0
    lib.remove_take(b, n)                                               # remove a take
    assert len({x["id"]: x for x in env.check()}[b]["frames"]) == 1
    n2 = lib.add_take(b, take("gamma", 26))                             # a number is reused after removal of the LAST one
    assert n2 == n
    assert np.array_equal({x["id"]: x for x in env.check()}[b]["frames"][-1], np.asarray(take("gamma", 26), np.float32), equal_nan=True)
    lib.set_active(a, False); env.check()                               # toggle active
    lib.set_active(a, True); env.check()
    lib.set_active_many([a, b], False); assert env.check() == []
    prev = lib.set_active_many([a, b], True); env.check()
    lib.restore_active(prev); assert env.check() == []
    lib.set_active_many([a, b], True); env.check()
    lib.hide(b); env.check()
    lib.unhide(b); env.check()
    lib.delete_recorded(a)                                              # delete a sign
    assert [x["id"] for x in env.check()] == [b]
    assert not any(k.startswith(a + "_t") for k in lib._tcache)


def test_auto_takes_and_eviction(env):
    lib = env.lib
    a = lib.add_recorded("Mother", take("alpha", 30))
    env.check()
    for k in range(LIB.MAX_AUTO_TAKES + 2):
        lib.add_auto_take(a, take("alpha", 40 + k), now=1000.0 + k)
        got = env.check()
        assert len(got[0]["frames"]) == min(1 + k + 1, 1 + LIB.MAX_AUTO_TAKES)


def test_dictionary_sign_with_user_take(env):
    lib = env.lib
    assert env.check() == []                                           # plain dictionary signs are off
    lib.set_active_many(["d1", "d2"], True)
    got = {x["id"]: x for x in env.check()}
    assert np.array_equal(got["d1"]["frames"][0], np.asarray(take("alpha", 1), np.float32), equal_nan=True)
    lib.replace_animation("d1", take("gamma", 50))                      # re-record the dictionary clip (take 0 now in the store)
    got = {x["id"]: x for x in env.check()}
    assert np.array_equal(got["d1"]["frames"][0], np.asarray(take("gamma", 50), np.float32), equal_nan=True)
    lib.add_take("d1", take("delta", 51)); env.check()
    lib.remove_take("d1", 0)                                            # removing the re-recording restores the built-in clip
    got = {x["id"]: x for x in env.check()}
    assert np.array_equal(got["d1"]["frames"][0], np.asarray(take("alpha", 1), np.float32), equal_nan=True)


def item(label, seeds, op="new", **kw):
    d = dict(op=op, uid=None, label=label, notes="", aliases=[], path=("en", "Imported"), active=None,
             takes=[dict(data=take("alpha", s), fps=25.0, auto=False, sha=None) for s in seeds])
    d.update(kw)
    return d


def test_import_signs_and_reimport(env):
    lib = env.lib
    a = lib.add_recorded("Mother", take("alpha", 60))
    env.check()
    r = lib.import_signs([item("One", [61]), item("Two", [62, 63]), dict(op="merge", id=a, takes=[dict(data=take("beta", 64), fps=22.0)])])
    assert len(r["created"]) == 2 and r["merged"] == [a]
    got = {x["id"]: x for x in env.check()}
    assert got[a]["fps"] == [25.0, 22.0] and len(got[r["created"][1]]["frames"]) == 2
    r2 = lib.import_signs([dict(op="merge", id=a, takes=[dict(data=take("gamma", 65), fps=25.0)])])   # re-import into the same sign
    assert r2["merged"] == [a]
    assert len({x["id"]: x for x in env.check()}[a]["frames"]) == 3
    lib.import_signs([item("Off", [67])], activate="none")             # imported but switched off
    env.check()


def test_failed_import_rolls_back_and_cache_stays_correct(env):
    lib = env.lib
    a = lib.add_recorded("Mother", take("alpha", 70))
    env.check()

    def boom():
        raise RuntimeError("disk")
    bad = item("Bad", [71])
    bad["takes"].append(dict(data=boom, fps=25.0, auto=False, sha=None))
    with pytest.raises(RuntimeError):
        lib.import_signs([item("Fine", [72]), dict(op="merge", id=a, takes=[dict(data=take("beta", 73), fps=25.0)]), bad])
    got = env.check()
    assert [x["id"] for x in got] == [a] and len(got[0]["frames"]) == 1
    assert len(lib._take_keys) == 1


def test_cache_budget_is_respected(env, monkeypatch):
    monkeypatch.setattr(LIB, "TAKE_CACHE_MB", 0.15)                    # one synth take is ~34 KB: about four fit
    lib = env.lib
    for k in range(12):
        lib.add_recorded(f"S{k}", take(NAMES[k % 4], 80 + k))
    env.check()
    assert 0 < lib._tcache_bytes <= int(0.15 * 2 ** 20) and len(lib._tcache) < 12
    monkeypatch.setattr(LIB, "TAKE_CACHE_MB", 0)
    lib._tc_clear()
    env.check()
    assert lib._tcache == {}


def test_library_to_matcher_pipeline_equals_fresh(env):
    """The long-lived matcher (as in the worker) fed lib.templates() after every change == a fresh matcher."""
    lib = env.lib
    m = PersonalMatcher()
    ids = []

    def sync():
        t = lib.templates()
        m.set_templates(t)
        assert_same(m, fresh(env.reference(t)))

    for k, name in enumerate(["alpha", "beta", "gamma"]):
        ids.append(lib.add_recorded(["hello", "hello", "water"][k], take(name, 90 + k)))
        sync()
    lib.add_take(ids[0], take("alpha", 95)); sync()
    lib.add_take(ids[1], take("beta", 96)); lib.add_take(ids[1], take("beta", 97)); sync()
    lib.replace_animation(ids[2], take("delta", 98)); sync()
    lib.set_active(ids[0], False); sync()
    lib.set_active(ids[0], True); sync()
    lib.import_signs([item("Imp", [99, 100]), item("Imp2", [101])]); sync()
    lib.remove_take(ids[1], 1); sync()
    lib.delete_recorded(ids[2]); sync()
