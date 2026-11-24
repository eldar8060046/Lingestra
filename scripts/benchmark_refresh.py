"""Wall times of the 'template refresh' that follows every library change (docs/sign_library_design.md, E).

    LINGESTRA_NO_KEYRING=1 .venv/bin/python scripts/benchmark_refresh.py [--quick]

Pipeline measured (what main_window._push_templates_now + the worker do):
    SignLibrary.templates()            (GUI thread; decrypts every take of every active sign)
    PersonalMatcher.set_templates()    (worker thread; prepare / _stack / _calibrate / _build_dense)
Uses a TEMPORARY SecureStore and an empty temp data root (never the user's store); the real dictionary
landmarks (data/landmarks/*.npy) are only read, as the clip material. Takes 2 and 3 of a sign are the
dictionary clip plus small seeded noise. Matcher timings use one long-lived matcher (as the worker does),
the first call is the cold one, later calls are warm refreshes.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import tracemalloc
import warnings
from pathlib import Path

os.environ.setdefault("LINGESTRA_NO_KEYRING", "1")
os.environ.setdefault("LINGESTRA_SYNC_WARM", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np                                                       # noqa: E402

from lingestra import library as LIB                                    # noqa: E402
from lingestra.live import matcher as M                                 # noqa: E402
from lingestra.security.store import SecureStore                        # noqa: E402

DATA = ROOT / "data"
T = {}                                                                   # name -> accumulated seconds


def _timed(name, fn):
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t0
    return w


def instrument(matcher):
    """Wrap the existing steps (module level prepare/_stack once, bound _calibrate/_build_dense per matcher)."""
    if not getattr(M, "_bench_wrapped", False):
        M.prepare = _timed("prepare", M.prepare)
        M._stack = _timed("stack", M._stack)
        M._bench_wrapped = True
    matcher._calibrate = _timed("calibrate", matcher._calibrate)
    matcher._build_dense = _timed("dense", matcher._build_dense)


def clips(n):
    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for e in man:
        p = DATA / "landmarks" / f"{e['id']}.npy"
        if p.exists():
            a = np.load(p)
            if 8 <= len(a) <= 3000:
                out.append((str(e["label"]), a))
        if len(out) >= n:
            break
    return out


def noisy(raw, seed):
    r = np.random.default_rng(seed)
    return (raw + r.normal(0, 0.004, raw.shape)).astype(np.float32)


def ms(x):
    return f"{x * 1000:8.0f}"


def refresh(lib, matcher, tag, rows):
    """One full refresh; returns dict of wall times (seconds)."""
    T.clear()
    t0 = time.perf_counter()
    tpl = lib.templates()
    t1 = time.perf_counter()
    matcher.set_templates(tpl)
    t2 = time.perf_counter()
    other = (t2 - t1) - sum(T.get(k, 0) for k in ("prepare", "stack", "calibrate", "dense"))
    r = dict(tag=tag, signs=len(tpl), takes=int(matcher.n_takes), templates=t1 - t0, set_templates=t2 - t1,
             prepare=T.get("prepare", 0), stack=T.get("stack", 0), calibrate=T.get("calibrate", 0),
             dense=T.get("dense", 0), other=other)
    rows.append(r)
    print(f"{tag:46s} signs={r['signs']:5d} takes={r['takes']:5d} | templates() {ms(r['templates'])} ms | set_templates "
          f"{ms(r['set_templates'])} ms = prepare {ms(r['prepare'])} stack {ms(r['stack'])} calibrate {ms(r['calibrate'])} "
          f"dense {ms(r['dense'])} other {ms(r['other'])}", flush=True)
    return r


def build_lib(tmp, n_signs, takes_for_first=0):
    store = SecureStore(Path(tmp) / "store", passphrase="bench-pass")
    root = Path(tmp) / "root"
    root.mkdir()
    lib = LIB.SignLibrary(store, data_root=root)
    ids = []
    t0 = time.perf_counter()
    for k, (label, raw) in enumerate(clips(n_signs)):
        i = lib.add_recorded(label, raw, actor="bench")
        ids.append(i)
        if k < takes_for_first:
            lib.add_take(i, noisy(raw, k), actor="bench")
            lib.add_take(i, noisy(raw, 1000 + k), actor="bench")
    print(f"  (setup: {len(ids)} signs in {time.perf_counter() - t0:.1f} s)", flush=True)
    return lib, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the 1243 scenarios")
    ap.add_argument("--json", help="write the rows to this file")
    a = ap.parse_args()
    rows = []
    tmp = tempfile.mkdtemp(prefix="lingestra_bench_")
    try:
        sizes = (100, 500) if a.quick else (100, 500, 1243)
        # (a)+(b): templates() and set_templates for 1 take per sign
        for n in sizes:
            sub = tempfile.mkdtemp(dir=tmp)
            lib, ids = build_lib(sub, n)
            m = M.PersonalMatcher()
            instrument(m)
            refresh(lib, m, f"{n} signs x1 take (cold matcher)", rows)
            refresh(lib, m, f"{n} signs x1 take (same set again)", rows)
            if n in (500, 1243):
                # (c) next refresh after ONE new sign / ONE extra take
                label, raw = clips(n + 1)[-1]
                lib.add_recorded("bench new sign", noisy(raw, 7), actor="bench")
                refresh(lib, m, f"{n}: +1 new sign", rows)
                lib.add_take(ids[n // 2], noisy(clips(n // 2 + 1)[-1][1], 5), actor="bench")
                refresh(lib, m, f"{n}: +1 take on an existing sign", rows)
            del lib, m
        # 100 signs x 3 takes
        sub = tempfile.mkdtemp(dir=tmp)
        lib, ids = build_lib(sub, 100, takes_for_first=100)
        m = M.PersonalMatcher()
        instrument(m)
        refresh(lib, m, "100 signs x3 takes (cold matcher)", rows)
        refresh(lib, m, "100 signs x3 takes (same set again)", rows)
        lib.add_take(ids[50], noisy(clips(51)[-1][1], 9), actor="bench")
        refresh(lib, m, "100x3: +1 take on an existing sign", rows)
        # a library whose signs mostly have several examples (auto-learned / imported): calibration dominates
        if not a.quick:
            sub = tempfile.mkdtemp(dir=tmp)
            lib, ids = build_lib(sub, 500, takes_for_first=500)
            m = M.PersonalMatcher()
            instrument(m)
            refresh(lib, m, "500 signs x3 takes (cold matcher)", rows)
            refresh(lib, m, "500x3: same set again", rows)
            lib.add_recorded("bench new sign", noisy(clips(501)[-1][1], 7), actor="bench")
            refresh(lib, m, "500x3: +1 new sign", rows)
            lib.add_take(ids[250], noisy(clips(251)[-1][1], 5), actor="bench")
            refresh(lib, m, "500x3: +1 take on an existing sign", rows)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


def mem():
    """Python-heap MB held after templates() + set_templates for 1243 signs (library caches + matcher)."""
    import gc
    tmp = tempfile.mkdtemp(prefix="lingestra_bench_")
    try:
        lib, ids = build_lib(tmp, 1243)
        m = M.PersonalMatcher()
        gc.collect()
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        tpl = lib.templates()
        m.set_templates(tpl)
        del tpl
        gc.collect()
        cur = tracemalloc.get_traced_memory()[0] - base
        tracemalloc.stop()
        lc = getattr(lib, "_tcache_bytes", 0)
        print(f"retained after templates()+set_templates (1243 signs): {cur / 2**20:.1f} MB total = "
              f"library take cache {lc / 2**20:.1f} MB + matcher {(cur - lc) / 2**20:.1f} MB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if "--mem" in sys.argv:
        sys.argv.remove("--mem")
        mem()
    else:
        main()
