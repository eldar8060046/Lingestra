"""Sign packages (.lsign): export / import round trips, merging, encryption and hostile-file safety."""
import copy
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth
from lingestra import features as F
from lingestra import packages as P
from lingestra.library import SignLibrary
from lingestra.packages import PackageError, export_package, import_package, inspect_package
from lingestra.taxonomy import LANG_ESL, LANG_ESL_NAME

ESL = LANG_ESL_NAME
NAMES = ["Mother", "Father", "Brother", "Sister", "Red", "Blue"]


def win(seed, n=None, name="alpha"):
    w = synth.sign_frames(synth.SIGNS[name], noise=0.004, rng=np.random.default_rng(seed))
    return w.astype(np.float32) if n is None else w[:n].astype(np.float32)


def make_dict(root, n=6):
    (root / "landmarks").mkdir(parents=True)
    man = []
    for k in range(n):
        man.append(dict(id=str(100 + k), category=("Family", "Colors")[k % 2], label=NAMES[k], variant=1))
        np.save(root / "landmarks" / f"{100 + k}.npy", win(k, name=("alpha", "beta", "gamma")[k % 3]))
    (root / "manifest.json").write_text(json.dumps(man))
    return root


@pytest.fixture
def dd(tmp_path):
    return make_dict(tmp_path / "dict")


def blank():
    """A library without dictionary signs."""
    return SignLibrary(data_root=Path("/nonexistent-lingestra-dict"))


def mklib(dd):
    return SignLibrary(data_root=dd)


def rec(lib, label="Hello", seed=1, **kw):
    return lib.add_recorded(label, win(seed), **kw)


def package(lib, tmp_path, name="p.lsign", **kw):
    p = tmp_path / name
    return p, export_package(lib, p, **kw)


def take_windows(lib, id_):
    return [lib._raw(id_, n)[0] for n in lib.take_numbers(id_)]


def find(lib, label):
    return [e for e in lib.entries(include_hidden=True) if e.label == label]


def snapshot(lib):
    st = lib.store
    return (copy.deepcopy({k: v for k, v in st.d.items() if not isinstance(v, np.ndarray)}),
            {k: v.tobytes() for k, v in st.d.items() if isinstance(v, np.ndarray)},
            len(st.log), list(lib._order))


# ---------------------------------------------------------------- crafted packages
def craft(path, signs=None, man_edit=None, extra=(), file_edit=None, zip_kw=None):
    """Write a package by hand. signs: [(label, [window or bytes...])]."""
    signs = signs if signs is not None else [("Crafted", [win(5)])]
    files, ms, n = {}, [], 0
    for k, (label, takes) in enumerate(signs):
        tl = []
        for t in takes:
            data = t if isinstance(t, bytes) else P.npy_bytes(t)
            name = f"takes/{n}.npy"
            n += 1
            files[name] = data
            tl.append(dict(file=name, fps=25.0, auto=False, sha256=hashlib.sha256(data).hexdigest()))
        ms.append(dict(uid=f"{k:032x}", label=label, default_label=label, aliases=[], notes="",
                       path=[ESL, "Family"], source="recorded", active=True, takes=tl))
    man = dict(format="lingestra-signs", format_version=1, n_pts=67, app="x", encrypted=False, tree=[], signs=ms)
    if man_edit:
        man_edit(man)
    if file_edit:
        file_edit(files)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, **(zip_kw or {})) as zf:
            for name, data in files.items():
                zf.writestr(name, data)
            for name, data in extra:
                zf.writestr(name, data)
            zf.writestr("manifest.json", json.dumps(man))
    return man


def unchanged(lib, fn):
    before = snapshot(lib)
    with pytest.raises(PackageError):
        fn()
    assert snapshot(lib) == before


# ================================================================ round trips
def test_roundtrip_single_sign(tmp_path, dd):
    a = mklib(dd)
    sid = rec(a, "Hello", 1, notes="a note", aliases=["Hi", "Hey"], category="Greetings")
    a.add_take(sid, win(2), fps=30.0)
    p, rep = package(a, tmp_path, sign_ids=[sid])
    assert (rep.signs, rep.takes, rep.encrypted) == (1, 2, False) and p.exists() and rep.size == p.stat().st_size
    b = blank()
    r = import_package(b, p)
    assert (r.created, r.takes_added, r.merged) == (1, 2, 0) and len(r.changed_ids) == 1
    e = b.get(r.changed_ids[0])
    assert (e.label, e.notes, e.aliases, e.path) == ("Hello", "a note", ["Hi", "Hey"], (ESL, "Greetings"))
    assert e.source == "recorded" and e.id.startswith("u_") and e.id != sid and e.takes == 2
    w = take_windows(b, e.id)
    assert np.array_equal(w[0], a._raw(sid, 0)[0], equal_nan=True) and np.array_equal(w[1], win(2), equal_nan=True)
    assert b._fps[f"{e.id}_t1"] == 30.0 and f"{e.id}_t0" not in b._fps


def test_roundtrip_several_signs(tmp_path, dd):
    a = mklib(dd)
    ids = [rec(a, f"Sign{k}", k) for k in range(5)]
    p, rep = package(a, tmp_path, sign_ids=ids[:3])
    b = blank()
    r = import_package(b, p)
    assert (rep.signs, r.created) == (3, 3)
    assert sorted(e.label for e in b.entries()) == ["Sign0", "Sign1", "Sign2"]


def test_roundtrip_category_subtree_with_nested_and_empty_nodes(tmp_path, dd):
    a = mklib(dd)
    tx = a.taxonomy
    fam = tx.find_child(LANG_ESL, "Family")
    sub = tx.add_node(fam, "Cousins")
    deep = tx.add_node(sub, "Far")
    empty = tx.add_node(fam, "Nobody here")
    s1, s2 = rec(a, "Uncle", 1), rec(a, "Cousin", 2)
    tx.move_sign(s1, sub); tx.move_sign(s2, deep)
    p, rep = package(a, tmp_path, node_id=sub)
    assert rep.signs == 2 and rep.categories >= 3             # language, Family, Cousins, Far
    b = blank()
    pv = inspect_package(p, lib=b)
    assert pv.new_categories >= 3 and pv.signs == 2
    r = import_package(b, p)
    paths = {e.label: e.path for e in b.entries()}
    assert paths == {"Uncle": (ESL, "Family", "Cousins"), "Cousin": (ESL, "Family", "Cousins", "Far")}
    assert r.categories_created >= 1
    # a category scope on the parent includes the empty sibling
    p2, _ = package(a, tmp_path, "q.lsign", node_id=fam)
    c = blank()
    import_package(c, p2)
    assert c.taxonomy.find_child(c.taxonomy.find_child(LANG_ESL, "Family"), "Nobody here") is not None


def test_roundtrip_everything_with_dictionary(tmp_path, dd):
    a = mklib(dd)
    mine = rec(a, "Mine", 3, category="Extra")
    a.add_take(mine, win(4))
    p, rep = package(a, tmp_path, everything=True)
    assert rep.signs == 7 and rep.takes == 8
    b = blank()                                   # no dictionary here
    r = import_package(b, p)
    assert r.created == 7 and len(b.entries()) == 7
    assert sorted(e.label for e in b.entries()) == sorted(NAMES + ["Mine"])
    assert {e.category for e in b.entries()} == {"Family", "Colors", "Extra"}


def test_aliases_notes_fps_active_preserved(tmp_path, dd):
    a = mklib(dd)
    s1 = rec(a, "One", 1, notes="n1\nline2", aliases=["uno"])
    s2 = rec(a, "Two", 2)
    a.set_active(s2, False)
    a.add_take(s1, win(3), fps=50.0)
    p, _ = package(a, tmp_path, sign_ids=[s1, s2])
    b = blank()
    import_package(b, p)
    one, two = find(b, "One")[0], find(b, "Two")[0]
    assert one.notes == "n1\nline2" and one.aliases == ["uno"] and b.is_active(one.id) and not b.is_active(two.id)
    assert b._fps[f"{one.id}_t1"] == 50.0


def test_edited_label_roundtrip_keeps_default_and_label(tmp_path, dd):
    a = mklib(dd)
    sid = rec(a, "Original", 1)
    a.update(sid, label="Renamed")
    p, _ = package(a, tmp_path, sign_ids=[sid])
    b = blank()
    import_package(b, p)
    e = b.entries()[0]
    assert (e.label, e.default_label) == ("Renamed", "Original")


def test_auto_flag_preserved(tmp_path, dd):
    a = mklib(dd)
    sid = rec(a, "Auto", 1)
    a.add_auto_take(sid, win(2), now=1000.0)
    p, _ = package(a, tmp_path, sign_ids=[sid])
    b = blank()
    import_package(b, p)
    e = b.entries()[0]
    assert [x["kind"] for x in b.examples(e.id)] == ["mine", "learned"]


def test_hidden_signs_skipped_in_everything_and_empty_export_refused(tmp_path, dd):
    a = mklib(dd)
    for e in a.entries():
        a.hide(e.id)
    s = rec(a, "Visible", 1)
    p, rep = package(a, tmp_path, everything=True)
    assert rep.signs == 1
    with pytest.raises(PackageError):
        export_package(mklib(make_dict(tmp_path / "d2", 1)), tmp_path / "e.lsign", sign_ids=[])


def test_scope_must_be_exactly_one(tmp_path, dd):
    a = mklib(dd)
    with pytest.raises(PackageError):
        export_package(a, tmp_path / "x.lsign")
    with pytest.raises(PackageError):
        export_package(a, tmp_path / "x.lsign", everything=True, sign_ids=["100"])
    with pytest.raises(PackageError):
        export_package(a, tmp_path / "x.lsign", sign_ids=["nope"])
    with pytest.raises(PackageError):
        export_package(a, tmp_path / "x.lsign", node_id="c_missing")
    assert not list(tmp_path.glob("*.lsign")) and not list(tmp_path.glob(".lsign_*"))


# ---------------------------------------------------------------- uids and duplicates
def test_uids_stable_and_dictionary_uid(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Mine", 1)
    u1 = a.uids_for([s, "100"])
    assert u1["100"] == "esl:100" and len(u1[s]) == 32 and u1[s] != "esl:100"
    n_writes = len(a.store.log)
    assert a.uids_for([s, "100"]) == u1 and len(a.store.log) == n_writes     # minted once, no new write
    p, _ = package(a, tmp_path, sign_ids=[s, "100"])
    with zipfile.ZipFile(p) as zf:
        m = json.loads(zf.read("manifest.json"))
    assert [x["uid"] for x in m["signs"]] == [u1[s], "esl:100"]
    assert m["format"] == "lingestra-signs" and m["format_version"] == 1 and m["n_pts"] == 67


def test_reimport_is_skipped(tmp_path, dd):
    a = mklib(dd)
    ids = [rec(a, f"S{k}", k) for k in range(3)]
    p, _ = package(a, tmp_path, sign_ids=ids)
    b = blank()
    r1 = import_package(b, p)
    before = snapshot(b)
    r2 = import_package(b, p)
    assert (r1.created, r2.created, r2.duplicates, r2.takes_added, r2.changed_ids) == (3, 0, 3, 0, [])
    assert len(b.entries()) == 3 and r2.takes_skipped == 3
    assert [x for x in snapshot(b)[0]] == [x for x in before[0]]            # blobs unchanged


def test_reimport_adds_only_new_takes_and_never_resurrects_removed_ones(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Grow", 1)
    p1, _ = package(a, tmp_path, "1.lsign", sign_ids=[s])
    b = blank()
    r = import_package(b, p1)
    bid = r.changed_ids[0]
    a.add_take(s, win(2))
    p2, _ = package(a, tmp_path, "2.lsign", sign_ids=[s])
    r2 = import_package(b, p2)
    assert (r2.created, r2.duplicates, r2.takes_added, r2.takes_skipped, r2.changed_ids) == (0, 1, 1, 1, [bid])
    assert b.get(bid).takes == 2
    b.remove_take(bid, 1)
    r3 = import_package(b, p2)
    assert r3.takes_added == 0 and b.get(bid).takes == 1


def test_duplicate_detection_survives_reopen_and_ignores_deleted(tmp_path, dd):
    from lingestra.security.store import SecureStore
    a = mklib(dd)
    s = rec(a, "Persist", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    d = tmp_path / "store"; d.mkdir()
    b = SignLibrary(store=SecureStore(d, passphrase="x"))
    bid = import_package(b, p).changed_ids[0]
    b2 = SignLibrary(store=SecureStore(d, passphrase="x"))
    assert b2.get(bid).label == "Persist" and import_package(b2, p).created == 0
    b2.delete_recorded(bid)
    assert import_package(b2, p).created == 1                      # a deleted sign can be imported again


# ---------------------------------------------------------------- dictionary merge
def test_dictionary_merge_adds_only_missing_takes(tmp_path, dd):
    a, b = mklib(dd), mklib(dd)
    a.add_take("100", win(9))
    p, _ = package(a, tmp_path, sign_ids=["100", "101"])
    b.update("100", label="My Mother", notes="mine")
    b.taxonomy.move_sign("100", b.taxonomy.add_node(LANG_ESL, "Elsewhere"))
    r = import_package(b, p)
    assert (r.created, r.dictionary_merges, r.merged, r.takes_added, r.takes_skipped) == (0, 2, 1, 1, 2)
    e = b.get("100")
    assert (e.label, e.notes, e.takes, e.category) == ("My Mother", "mine", 2, "Elsewhere")    # edits kept
    assert b.get("101").takes == 1 and len(b.entries()) == 6
    assert np.array_equal(b._raw("100", 1)[0], win(9), equal_nan=True)
    r2 = import_package(b, p)
    assert (r2.takes_added, r2.changed_ids) == (0, [])


def test_dictionary_sign_created_when_library_lacks_it(tmp_path, dd):
    a = mklib(dd)
    p, _ = package(a, tmp_path, sign_ids=["102"])
    b = blank()
    r = import_package(b, p)
    e = b.get(r.changed_ids[0])
    assert (e.label, e.default_label, e.path, e.source) == ("Brother", "Brother", (ESL, "Family"), "recorded")
    assert np.array_equal(b._raw(e.id, 0)[0], a._raw("102", 0)[0], equal_nan=True)
    assert b._recorded[e.id]["origin_uid"] == "esl:102" and b.uids_for([e.id])[e.id] == "esl:102"
    # and re-importing, or importing it where the dictionary exists, does not duplicate it
    assert import_package(b, p).created == 0
    c = mklib(dd)
    p2, _ = package(b, tmp_path, "b.lsign", sign_ids=[e.id])
    r3 = import_package(c, p2)
    assert (r3.created, r3.dictionary_merges, r3.takes_added) == (0, 1, 0)


def test_include_dictionary_false(tmp_path, dd):
    a = mklib(dd)
    a.add_take("100", win(9))
    s = rec(a, "Mine", 1)
    p, rep = package(a, tmp_path, everything=True, include_dictionary=False)
    assert (rep.signs, rep.takes, rep.skipped) == (2, 2, 5)
    with zipfile.ZipFile(p) as zf:
        assert len(zf.namelist()) == 3                              # manifest + the two user takes
    b = mklib(dd)
    r = import_package(b, p)
    assert (r.created, r.merged, r.takes_added) == (1, 1, 2) and b.get("100").takes == 2


# ---------------------------------------------------------------- label conflicts
def test_label_conflict_policies(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Clash", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    for policy, created, total, takes in (("variant", 1, 2, 1), ("skip", 0, 1, 1), ("merge_takes", 0, 1, 2)):
        b = blank()
        local = rec(b, "Clash", 7)
        r = import_package(b, p, on_label_conflict=policy)
        assert (r.created, len(b.entries()), b.get(local).takes) == (created, total, takes), policy
        assert r.conflicts == (1 if policy == "variant" else 0) and r.skipped == (1 if policy == "skip" else 0)
        if policy == "variant":
            assert [e.label for e in b.entries()] == ["Clash", "Clash"]


def test_conflict_counts_in_preview(tmp_path, dd):
    a = mklib(dd)
    s1, s2 = rec(a, "Clash", 1), rec(a, "Fresh", 2)
    p, _ = package(a, tmp_path, sign_ids=[s1, s2, "100"])
    b = mklib(dd)
    rec(b, "Clash", 5)
    pv = inspect_package(p, lib=b)
    assert (pv.signs, pv.new_signs, pv.label_conflicts, pv.dictionary_merges, pv.duplicates) == (3, 2, 1, 1, 0)
    import_package(b, p)
    pv2 = inspect_package(p, lib=b)
    assert (pv2.duplicates, pv2.new_signs, pv2.dictionary_merges, pv2.label_conflicts) == (3, 0, 0, 0)


# ---------------------------------------------------------------- activation and templates
def test_imported_active_signs_appear_in_templates_at_once(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Live", 1)
    a.add_take(s, win(2))
    p, _ = package(a, tmp_path, sign_ids=[s, "100"])
    b = mklib(dd)
    r = import_package(b, p)                                       # 'keep': user sign was on, dictionary sign was off
    t = {x["label"]: x for x in b.templates()}
    assert set(t) == {"Live"} and len(t["Live"]["frames"]) == 2 and t["Live"]["id"] in r.changed_ids


def test_activate_all_and_none(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Live", 1)
    p, _ = package(a, tmp_path, sign_ids=[s, "100"])
    b = mklib(dd)
    r = import_package(b, p, activate="all")
    assert {x["label"] for x in b.templates()} == {"Live", "Mother"} and "100" in r.changed_ids
    c = mklib(dd)
    import_package(c, p, activate="none")
    assert c.templates() == [] and not c.is_active("100")
    d = mklib(dd)
    d.set_active("100", True)
    import_package(d, p, activate="none")
    assert d.is_active("100")                                      # existing signs are never switched off


# ---------------------------------------------------------------- batching
def test_import_is_one_batch(tmp_path, dd):
    a = mklib(dd)
    ids = [rec(a, f"B{k}", k, category=f"Cat{k % 2}") for k in range(6)]
    for i in ids[:3]:
        a.add_take(i, win(20), fps=30.0)
    p, _ = package(a, tmp_path, sign_ids=ids)
    b = blank()
    saves, tax = [], []
    orig = b._save; b._save = lambda k, o, ac: (saves.append(k), orig(k, o, ac))[1]
    otax, oplace = b.taxonomy._save_tax, b.taxonomy._save_place
    b.taxonomy._save_tax = lambda ac: (tax.append("t"), otax(ac))[1]
    b.taxonomy._save_place = lambda ac: (tax.append("p"), oplace(ac))[1]
    n0 = len(b.store.log)
    r = import_package(b, p)
    assert r.created == 6 and r.takes_added == 9
    assert sorted(saves) == sorted(set(saves)) and set(saves) == {"recorded", "fps", "uids", "imported", "imported_takes", "active"}
    assert tax == ["t", "p"]
    audits = [x for x in b.store.log[n0:] if x["action"].startswith("library_import")]
    assert [x["action"] for x in audits].count("library_import_sign") == 6 and sum(x["action"] == "library_import" for x in audits) == 1
    assert b.take_numbers(b.entries()[0].id)


def test_new_ids_are_local_and_random(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Id", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    with zipfile.ZipFile(p) as zf:
        assert s not in zf.read("manifest.json").decode()
    b, c = blank(), blank()
    i1, i2 = import_package(b, p).changed_ids[0], import_package(c, p).changed_ids[0]
    assert i1.startswith("u_") and i2.startswith("u_") and i1 != i2 and len(i1) == 14


def test_missing_language_created_and_existing_matched_by_name(tmp_path, dd):
    a = mklib(dd)
    lang = a.taxonomy.add_node(None, "Other Sign Language")
    cat = a.taxonomy.add_node(lang, "Food")
    s = rec(a, "Apple", 1)
    a.taxonomy.move_sign(s, cat)
    p, _ = package(a, tmp_path, sign_ids=[s])
    b = blank()
    import_package(b, p)
    assert b.entries()[0].path == ("Other Sign Language", "Food")
    n = len(b.taxonomy.children(None))
    p2, _ = package(a, tmp_path, "2.lsign", sign_ids=[s])
    c = blank()
    c.taxonomy.add_node(None, "other sign language")                # same name, other case: matched, not duplicated
    import_package(c, p2)
    assert len(c.taxonomy.children(None)) == 2 and c.entries()[0].path[0] == "other sign language"


# ---------------------------------------------------------------- legacy export untouched
def test_legacy_export_user_signs_still_works(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Legacy", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    b = blank()
    import_package(b, p)
    n = b.export_user_signs(tmp_path / "legacy")
    assert n == 1 and (tmp_path / "legacy" / "labels.json").exists()
    assert len(list((tmp_path / "legacy").glob("*.npy"))) == 1


def test_real_dictionary_subset_roundtrip(tmp_path):
    a = SignLibrary()
    ids = [e.id for e in a.entries()][:12]
    p, rep = package(a, tmp_path, sign_ids=ids)
    b = SignLibrary(data_root=tmp_path / "nodict")
    r = import_package(b, p)
    assert rep.signs + rep.skipped == 12 and r.created == rep.signs
    by_label = {e.label: e for e in b.entries()}
    for i in ids:
        e = a.get(i)
        if e.label in by_label and len(find(a, e.label)) == 1:
            assert by_label[e.label].path == e.path
            assert np.array_equal(b._raw(by_label[e.label].id, 0)[0], a._raw(i, 0)[0], equal_nan=True)


# ================================================================ inspect
def test_inspect_reads_without_writing(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Peek", 1)
    p, _ = package(a, tmp_path, everything=True)
    b = mklib(dd)
    before = snapshot(b)
    pv = inspect_package(p, lib=b)
    assert snapshot(b) == before
    assert (pv.signs, pv.takes, pv.encrypted, pv.needs_passphrase, pv.format_version) == (7, 7, False, False, 1)
    assert pv.dictionary_merges == 6 and pv.new_signs == 1 and pv.duplicates == 0 and pv.label_conflicts == 0
    assert pv.languages == [ESL] and pv.categories >= 3 and pv.bytes_total > 6 * 20000 and pv.file_size == p.stat().st_size
    assert {it["status"] for it in pv.items} == {"dictionary", "new"}
    pv0 = inspect_package(p)
    assert pv0.new_signs is None and pv0.signs == 7


def test_inspect_encrypted(tmp_path, dd):
    a = mklib(dd)
    p, rep = package(a, tmp_path, sign_ids=["100"], passphrase="correct horse")
    assert rep.encrypted
    pv = inspect_package(p)
    assert pv.encrypted and pv.needs_passphrase and pv.signs == 0
    assert inspect_package(p, "correct horse").signs == 1
    with pytest.raises(PackageError, match="wrong passphrase or damaged file"):
        inspect_package(p, "nope")


# ================================================================ encryption
def test_encrypted_roundtrip(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Secret label", 1, notes="secret note")
    p, _ = package(a, tmp_path, sign_ids=[s], passphrase="pässphrase ✓")
    raw = p.read_bytes()
    assert raw.startswith(b"LSGN\x01") and b"PK\x03\x04" not in raw[:64] and b"Secret" not in raw and b"manifest" not in raw
    b = blank()
    r = import_package(b, p, passphrase="pässphrase ✓")
    assert b.get(r.changed_ids[0]).notes == "secret note"


def test_plain_package_is_a_zip_with_same_extension(tmp_path, dd):
    p, _ = package(mklib(dd), tmp_path, sign_ids=["100"])
    assert p.suffix == ".lsign" and p.read_bytes()[:2] == b"PK"
    assert import_package(blank(), p, passphrase="whatever").created == 1


def test_wrong_and_missing_passphrase(tmp_path, dd):
    p, _ = package(mklib(dd), tmp_path, sign_ids=["100"], passphrase="right")
    b = blank()
    before = snapshot(b)
    for pw in ("wrong", ""):
        with pytest.raises(PackageError, match="wrong passphrase or damaged file|may not be empty"):
            import_package(b, p, passphrase=pw)
    with pytest.raises(P.PassphraseRequired):
        import_package(b, p)
    assert snapshot(b) == before
    with pytest.raises(PackageError):
        export_package(mklib(dd), tmp_path / "e.lsign", sign_ids=["100"], passphrase="")


@pytest.mark.parametrize("where", ["header", "start", "middle", "end"])
def test_flipped_byte_detected(tmp_path, dd, where):
    p, _ = package(mklib(dd), tmp_path, sign_ids=["100", "101"], passphrase="pw")
    raw = bytearray(p.read_bytes())
    pos = {"header": 12, "start": 9 + struct.unpack(">I", raw[5:9])[0] + 3,
           "middle": len(raw) // 2, "end": len(raw) - 1}[where]
    raw[pos] ^= 0x01
    bad = tmp_path / "bad.lsign"
    bad.write_bytes(bytes(raw))
    b = blank()
    unchanged(b, lambda: import_package(b, bad, passphrase="pw"))


def test_truncation_reordering_and_extension_detected(tmp_path, dd, monkeypatch):
    monkeypatch.setattr(P, "CHUNK", 4096)                           # many small chunks
    p, _ = package(mklib(dd), tmp_path, everything=True, passphrase="pw")
    raw = p.read_bytes()
    hl = struct.unpack(">I", raw[5:9])[0]
    body_at = 9 + hl
    csize = 4096 + 16
    assert (len(raw) - body_at) > 3 * csize
    ok = import_package(blank(), p, passphrase="pw")
    assert ok.created == 6
    cases = {
        "cut last byte": raw[:-1],
        "cut at chunk boundary": raw[:body_at + csize * 2],
        "cut whole last chunk": raw[:body_at + ((len(raw) - body_at - 1) // csize) * csize],
        "swapped chunks": raw[:body_at] + raw[body_at + csize:body_at + 2 * csize] + raw[body_at:body_at + csize] + raw[body_at + 2 * csize:],
        "duplicated chunk": raw[:body_at + csize] + raw[body_at:body_at + csize] + raw[body_at + csize:],
        "trailing bytes": raw + b"\x00" * 7,
        "empty body": raw[:body_at],
        "only magic": raw[:5],
    }
    b = blank()
    for name, data in cases.items():
        bad = tmp_path / "bad.lsign"
        bad.write_bytes(data)
        unchanged(b, lambda: import_package(b, bad, passphrase="pw"))


def test_encrypted_chunks_use_unique_nonces_and_random_salt(tmp_path, dd, monkeypatch):
    monkeypatch.setattr(P, "CHUNK", 4096)
    a = mklib(dd)
    p1, _ = package(a, tmp_path, "1.lsign", everything=True, passphrase="pw")
    p2, _ = package(a, tmp_path, "2.lsign", everything=True, passphrase="pw")
    r1, r2 = p1.read_bytes(), p2.read_bytes()
    assert r1[9:9 + struct.unpack(">I", r1[5:9])[0]] != r2[9:9 + struct.unpack(">I", r2[5:9])[0]]     # salt differs
    assert P._nonce(0) != P._nonce(1) and len(P._nonce(7)) == 12


def test_bad_scrypt_header_values_rejected(tmp_path, dd):
    p, _ = package(mklib(dd), tmp_path, sign_ids=["100"], passphrase="pw")
    raw = p.read_bytes()
    hl = struct.unpack(">I", raw[5:9])[0]
    head = json.loads(raw[9:9 + hl])
    for key, val in (("n", 2 ** 30), ("chunk", 10), ("kdf", "pbkdf2"), ("r", 64)):
        h = dict(head, **{key: val})
        hb = json.dumps(h).encode()
        bad = tmp_path / "b.lsign"
        bad.write_bytes(raw[:5] + struct.pack(">I", len(hb)) + hb + raw[9 + hl:])
        with pytest.raises(PackageError, match="wrong passphrase"):
            import_package(blank(), bad, passphrase="pw")


def test_not_a_package(tmp_path):
    for data in (b"", b"hello world", os.urandom(300), b"PK\x03\x04garbage"):
        f = tmp_path / "x.lsign"
        f.write_bytes(data)
        with pytest.raises(PackageError):
            import_package(blank(), f)
        with pytest.raises(PackageError):
            inspect_package(f)
    with pytest.raises(PackageError):
        import_package(blank(), tmp_path / "missing.lsign")


# ================================================================ hostile packages
def test_craft_baseline_is_importable(tmp_path):
    p = tmp_path / "c.lsign"
    craft(p)
    b = blank()
    assert import_package(b, p).created == 1 and b.entries()[0].label == "Crafted"


def test_zip_bomb_rejected(tmp_path):
    p = tmp_path / "bomb.lsign"
    craft(p, file_edit=lambda f: f.update({"takes/9.npy": bytes(15 << 20)}), man_edit=lambda m: m["signs"][0]["takes"].append(
        dict(file="takes/9.npy", fps=25.0, auto=False, sha256="0" * 64)))
    assert p.stat().st_size < (1 << 20)
    b = blank()
    unchanged(b, lambda: import_package(b, p))
    with pytest.raises(PackageError, match="bomb"):
        inspect_package(p)


@pytest.mark.parametrize("name", ["../evil.npy", "/abs/evil.npy", "takes\\0.npy", "takes/../../x.npy", "takes//1.npy",
                                  "takes/./2.npy", "C:evil", "other.txt", "takes/1.npy/"])
def test_unsafe_entry_names_rejected(tmp_path, name):
    p = tmp_path / "t.lsign"
    craft(p, extra=[(name, b"x")])
    b = blank()
    unchanged(b, lambda: import_package(b, p))
    assert not (tmp_path.parent / "evil.npy").exists()


def test_symlink_entry_rejected(tmp_path):
    p = tmp_path / "s.lsign"
    craft(p)
    with zipfile.ZipFile(p, "a") as zf:
        zi = zipfile.ZipInfo("takes/77.npy")
        zi.create_system = 3
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_duplicate_entries_rejected(tmp_path):
    p = tmp_path / "d.lsign"
    craft(p, extra=[("takes/0.npy", b"second copy")])
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_oversize_file_rejected(tmp_path):
    p = tmp_path / "o.lsign"
    big = os.urandom(P.MAX_FILE_BYTES + 1)
    craft(p, signs=[("Big", [big])])
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_total_size_cap(tmp_path, monkeypatch):
    p = tmp_path / "t.lsign"
    craft(p, signs=[("A", [win(1), win(2)])])
    monkeypatch.setattr(P, "MAX_TOTAL_BYTES", 30000)
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_declared_size_lie_detected(tmp_path):
    p = tmp_path / "lie.lsign"
    craft(p)
    raw = bytearray(p.read_bytes())
    i = raw.rfind(b"takes/0.npy")                                 # central directory entry: uncompressed size (offset 24)
    struct.pack_into("<I", raw, i - 46 + 24, 5)
    p.write_bytes(bytes(raw))
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_nan_only_window_rejected(tmp_path):
    p = tmp_path / "n.lsign"
    craft(p, signs=[("Ok", [win(1)]), ("Empty", [np.full((20, 67, 3), np.nan, np.float32)])])
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_inf_and_huge_values_rejected(tmp_path):
    for k, val in enumerate((np.inf, -np.inf, 1e9)):
        w = win(1); w[3, 0, 0] = val
        p = tmp_path / f"i{k}.lsign"
        craft(p, signs=[("Bad", [w])])
        b = blank()
        unchanged(b, lambda: import_package(b, p))


@pytest.mark.parametrize("shape", [(20, 66, 3), (20, 67, 2), (5, 67, 3), (20, 67), (3001, 67, 3), (4, 20, 67, 3)])
def test_wrong_shape_rejected(tmp_path, shape):
    p = tmp_path / "w.lsign"
    craft(p, signs=[("Shape", [np.zeros(shape, np.float32) + 0.5])])
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_non_float_and_pickled_arrays_rejected(tmp_path):
    buf = io.BytesIO(); np.save(buf, np.ones((20, 67, 3), np.int32))
    obj = io.BytesIO(); np.save(obj, np.array([{"a": 1}] * 3, dtype=object), allow_pickle=True)
    for k, data in enumerate((buf.getvalue(), obj.getvalue(), b"\x93NUMPY\x01\x00\x10\x00garbage")):
        p = tmp_path / f"{k}.lsign"
        craft(p, signs=[("Bad", [data])])
        b = blank()
        unchanged(b, lambda: import_package(b, p))


def test_huge_header_shape_does_not_allocate(tmp_path):
    hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (3000, 67, 3000000), }"
    hdr = hdr + " " * (63 - len(hdr)) + "\n"
    data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode() + b"\x00" * 100
    p = tmp_path / "h.lsign"
    craft(p, signs=[("Bad", [data])])
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_newer_and_wrong_format_rejected(tmp_path):
    for k, edit in enumerate((lambda m: m.update(format_version=2), lambda m: m.update(format="other"),
                              lambda m: m.update(format_version=0), lambda m: m.update(format_version="1"),
                              lambda m: m.pop("format"))):
        p = tmp_path / f"v{k}.lsign"
        craft(p, man_edit=edit)
        b = blank()
        unchanged(b, lambda: import_package(b, p))
    p = tmp_path / "newer.lsign"
    craft(p, man_edit=lambda m: m.update(format_version=7))
    with pytest.raises(PackageError, match="newer"):
        inspect_package(p)


def test_n_pts_must_be_67(tmp_path):
    for k, v in enumerate((66, 68, "67", None, True)):
        p = tmp_path / f"n{k}.lsign"
        craft(p, man_edit=lambda m, v=v: m.update(n_pts=v))
        b = blank()
        unchanged(b, lambda: import_package(b, p))


def test_hash_mismatch_and_unlisted_or_missing_files(tmp_path):
    cases = {
        "hash": dict(man_edit=lambda m: m["signs"][0]["takes"][0].update(sha256="a" * 64)),
        "missing file": dict(man_edit=lambda m: m["signs"][0]["takes"][0].update(file="takes/50.npy")),
        "unlisted": dict(extra=[("takes/40.npy", P.npy_bytes(win(1)))]),
        "shared file": dict(signs=[("A", [win(1)]), ("B", [win(2)]),],
                            man_edit=lambda m: m["signs"][1]["takes"][0].update(file=m["signs"][0]["takes"][0]["file"])),
        "no takes": dict(man_edit=lambda m: m["signs"][0].update(takes=[])),
        "bad sha format": dict(man_edit=lambda m: m["signs"][0]["takes"][0].update(sha256="xyz")),
        "no manifest": None,
    }
    for name, kw in cases.items():
        p = tmp_path / "h.lsign"
        if kw is None:
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("takes/0.npy", P.npy_bytes(win(1)))
        else:
            craft(p, **kw)
        b = blank()
        unchanged(b, lambda: import_package(b, p))


def test_caps_on_signs_takes_and_per_sign(tmp_path, monkeypatch):
    p = tmp_path / "c.lsign"
    craft(p, signs=[("A", [win(1), win(2), win(3)]), ("B", [win(4)])])
    for attr, val in (("MAX_SIGNS", 1), ("MAX_TAKE_FILES", 2), ("MAX_TAKES_PER_SIGN", 2)):
        with monkeypatch.context() as mp:
            mp.setattr(P, attr, val)
            b = blank()
            unchanged(b, lambda: import_package(b, p))
    assert import_package(blank(), p).takes_added == 4


@pytest.mark.parametrize("edit", [
    lambda m: m["signs"][0].update(label="a/b"),
    lambda m: m["signs"][0].update(label="x\x00y"),
    lambda m: m["signs"][0].update(label=""),
    lambda m: m["signs"][0].update(label="L" * 200),
    lambda m: m["signs"][0].update(label=7),
    lambda m: m["signs"][0].update(notes="n" * 1000),
    lambda m: m["signs"][0].update(notes="bad\x07bell"),
    lambda m: m["signs"][0].update(aliases="notalist"),
    lambda m: m["signs"][0].update(aliases=["ok"] * 3 + ["a\\b"]),
    lambda m: m["signs"][0].update(path=[ESL, "bad/cat"]),
    lambda m: m["signs"][0].update(path=[]),
    lambda m: m["signs"][0].update(path=[ESL, "a", "b", "c", "d", "e"]),
    lambda m: m["signs"][0].update(uid="../../x"),
    lambda m: m["signs"][0].update(source="hacked"),
    lambda m: m["signs"][0].update(active="yes"),
    lambda m: m["signs"][0]["takes"][0].update(fps=0),
    lambda m: m["signs"][0]["takes"][0].update(fps=1e9),
    lambda m: m["signs"][0]["takes"][0].update(auto="x"),
    lambda m: m.update(tree=[{"name": "bad\x00", "children": []}]),
    lambda m: m.update(tree=[{"name": "A", "children": [{"name": "B", "children": [{"name": "C", "children": [
        {"name": "D", "children": [{"name": "E", "children": [{"name": "F", "children": []}]}]}]}]}]}]),
    lambda m: m.update(signs="nope"),
])
def test_invalid_manifest_text_rejected(tmp_path, edit):
    p = tmp_path / "m.lsign"
    craft(p, man_edit=edit)
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_repeated_uid_rejected(tmp_path):
    p = tmp_path / "u.lsign"
    craft(p, signs=[("A", [win(1)]), ("B", [win(2)])], man_edit=lambda m: m["signs"][1].update(uid=m["signs"][0]["uid"]))
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_nan_in_manifest_json_rejected(tmp_path):
    p = tmp_path / "j.lsign"
    craft(p)
    with zipfile.ZipFile(p) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    files["manifest.json"] = files["manifest.json"].replace(b'"fps": 25.0', b'"fps": NaN')
    with zipfile.ZipFile(p, "w") as zf:
        for n, d in files.items():
            zf.writestr(n, d)
    b = blank()
    unchanged(b, lambda: import_package(b, p))


def test_texts_never_logged(tmp_path, dd, caplog):
    import logging
    a = mklib(dd)
    s = rec(a, "TopSecretLabel", 1, notes="TopSecretNote")
    with caplog.at_level(logging.DEBUG):
        p, _ = package(a, tmp_path, sign_ids=[s], passphrase="pw")
        b = blank()
        import_package(b, p, passphrase="pw")
        with pytest.raises(PackageError):
            import_package(b, p, passphrase="bad")
    assert "TopSecret" not in caplog.text
    assert not any("TopSecret" in json.dumps(x) for x in b.store.log)


# ================================================================ atomicity
def test_failed_import_midway_rolls_back(tmp_path, dd):
    a = mklib(dd)
    ids = [rec(a, f"R{k}", k, category=f"NewCat{k}") for k in range(4)]
    for i in ids:
        a.add_take(i, win(30), fps=40.0)
    p, _ = package(a, tmp_path, sign_ids=ids)
    b = blank()
    keep = rec(b, "Existing", 9)
    before, tree_before = snapshot(b), b.taxonomy.tree()
    calls = {"n": 0}
    orig = b.store.save_blob
    def flaky(ns, key, obj, actor=None):
        if ns == "lib_takes":
            calls["n"] += 1
            if calls["n"] == 5:
                raise OSError("disk full")
        return orig(ns, key, obj, actor=actor)
    b.store.save_blob = flaky
    with pytest.raises(OSError):
        import_package(b, p)
    b.store.save_blob = orig
    assert [x for x in b.store.d if x[0] == "lib_takes"] == [("lib_takes", f"{keep}_t0")]
    assert {k: v for k, v in snapshot(b)[0].items()} == {k: v for k, v in before[0].items()}
    assert b.taxonomy.tree() == tree_before and [e.label for e in b.entries()] == ["Existing"]
    assert b._take_keys == {f"{keep}_t0"} and b.imported_map() == {}
    r = import_package(b, p)                                         # and the library still works afterwards
    assert r.created == 4 and len(b.entries()) == 5


def test_failure_in_final_metadata_save_rolls_back(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Meta", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    b = blank()
    orig = b.taxonomy._save_place
    b.taxonomy._save_place = lambda actor: (_ for _ in ()).throw(OSError("boom"))
    with pytest.raises(OSError):
        import_package(b, p)
    b.taxonomy._save_place = orig
    assert b.entries() == [] and b.taxonomy.tree()[0]["children"] == [] and not b.store.list_blobs("lib_takes")
    assert import_package(b, p).created == 1


def test_validation_failure_leaves_everything_untouched(tmp_path):
    p = tmp_path / "v.lsign"
    craft(p, signs=[("Good1", [win(1)]), ("Good2", [win(2)]), ("Bad", [np.full((20, 67, 3), np.nan, np.float32)])])
    b = blank()
    before = snapshot(b)
    with pytest.raises(PackageError):
        import_package(b, p)
    assert snapshot(b) == before and b.entries() == []


def test_maximum_depth_path_is_accepted(tmp_path, dd):
    a = mklib(dd)
    s = rec(a, "Deep", 1)
    p, _ = package(a, tmp_path, sign_ids=[s])
    b = blank()
    from lingestra.taxonomy import MAX_LEVELS
    # a path of exactly the maximum depth is fine
    q = tmp_path / "ok.lsign"
    craft(q, man_edit=lambda m: m["signs"][0].update(path=[ESL, "a", "b", "c", "d"][:1 + MAX_LEVELS]))
    assert import_package(b, q).created == 1


# ================================================================ output files
def test_never_overwrites_silently_and_cleans_up(tmp_path, dd):
    a = mklib(dd)
    p, _ = package(a, tmp_path, sign_ids=["100"])
    first = p.read_bytes()
    with pytest.raises(PackageError, match="already exists"):
        export_package(a, p, sign_ids=["101"])
    assert p.read_bytes() == first
    export_package(a, p, sign_ids=["101"], overwrite=True)
    assert p.read_bytes() != first
    assert [x.name for x in tmp_path.iterdir() if x.name.startswith(".lsign_")] == []
    with pytest.raises(PackageError):
        export_package(a, tmp_path / "nodir" / "x.lsign", sign_ids=["100"])


def test_file_appearing_during_export_is_not_clobbered(tmp_path, dd, monkeypatch):
    a = mklib(dd)
    target = tmp_path / "race.lsign"
    orig = P._finalize
    def late(tmp, tgt, ow):
        tgt.write_bytes(b"someone else's file")
        return orig(tmp, tgt, ow)
    monkeypatch.setattr(P, "_finalize", late)
    with pytest.raises(PackageError, match="already exists"):
        export_package(a, target, sign_ids=["100"])
    assert target.read_bytes() == b"someone else's file"
    assert [x.name for x in tmp_path.iterdir() if x.name.startswith(".lsign_")] == []


def test_exported_file_permissions_and_audit(tmp_path, dd):
    a = mklib(dd)
    n0 = len(a.store.log)
    p, _ = package(a, tmp_path, sign_ids=["100"])
    assert (p.stat().st_mode & 0o777) == 0o600
    assert a.store.log[-1]["action"] == "library_package_export" and a.store.log[-1]["extra"]["signs"] == 1


def test_progress_callbacks(tmp_path, dd):
    a = mklib(dd)
    ev = []
    p, _ = package(a, tmp_path, everything=True, progress=lambda *x: ev.append(x))
    assert ev[-1] == ("export", 6, 6)
    ev.clear()
    import_package(blank(), p, progress=lambda *x: ev.append(x))
    assert ("check", 6, 6) in ev and ev[-1] == ("import", 6, 6)


def test_exception_in_progress_callback_rolls_back(tmp_path, dd):
    a = mklib(dd)
    p, _ = package(a, tmp_path, everything=True)
    b = blank()
    before = snapshot(b)
    def cb(stage, done, total):
        if stage == "import" and done == 3:
            raise RuntimeError("cancel")
    with pytest.raises(RuntimeError):
        import_package(b, p, progress=cb)
    assert snapshot(b)[0] == before[0] and b.entries() == [] and not b.store.list_blobs("lib_takes")


def test_encrypted_store_roundtrip_with_secure_store(tmp_path, dd):
    from lingestra.security.store import SecureStore
    d = tmp_path / "st"; d.mkdir()
    store = SecureStore(d, passphrase="p")
    a = SignLibrary(store=store, data_root=dd)
    s = rec(a, "Stored", 1)
    p, _ = package(a, tmp_path, everything=True)
    d2 = tmp_path / "st2"; d2.mkdir()
    b = SignLibrary(store=SecureStore(d2, passphrase="q"))
    r = import_package(b, p)
    assert r.created == 7
    assert {t["label"] for t in b.templates()} == {"Stored"}
    assert store.verify_audit() and b.store.verify_audit()
