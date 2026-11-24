"""Sign taxonomy (Language > Category > sub-categories): migration, edits, placement, persistence, compatibility."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

import numpy as np
import pytest

from lingestra import features as F
from lingestra.library import SignLibrary, LibraryError, USER_CATEGORY, _MemStore
from lingestra.security.store import SecureStore
from lingestra.taxonomy import Taxonomy, LANG_ESL, LANG_ESL_NAME, MAX_LEVELS, UNSORTED

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
CATS = sorted({e["category"] for e in MANIFEST}, key=str.lower)


def window(n=40, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros((n, F.N_PTS, 3), np.float32)
    w[:] = rng.uniform(0.4, 0.6, (n, F.N_PTS, 3)) * 0.01
    w[:, F.L_SH] = [0.6, 0.4, 0]; w[:, F.R_SH] = [0.4, 0.4, 0]
    w[:, F.N_POSE:] = np.nan
    w[:, F.N_POSE + 21:] = 0.3 + rng.uniform(0, 0.01, (n, 21, 3))
    return w


@pytest.fixture
def sdir(tmp_path):
    return tmp_path / "store"


def mk(d):
    return SecureStore(d, passphrase="test-pass")


def blobs(store):
    return set(store.list_blobs("library"))


def top(lib, name):
    return lib.taxonomy.find_child(LANG_ESL, name)


def first_of(lib, cat):
    return next(e for e in lib.entries() if e.category == cat)


def pure(signs):
    """A Taxonomy over an in-memory store and a fixed {sign_id: base category} map."""
    return Taxonomy(_MemStore(), base_category=signs.get, sign_ids=lambda: list(signs))


# ---------------------------------------------------------------- migration
def test_migration_creates_esl_and_21_categories(sdir):
    lib = SignLibrary(mk(sdir))
    tree = lib.taxonomy.tree()
    assert [n["id"] for n in tree] == [LANG_ESL] and tree[0]["name"] == LANG_ESL_NAME == "Emirati Sign Language"
    assert tree[0]["kind"] == "language"
    kids = tree[0]["children"]
    assert len(kids) == 21 == len(CATS)
    assert [k["name"] for k in kids] == CATS                       # initial order: case-insensitive alphabetical
    assert all(k["kind"] == "category" and k["id"].startswith("c_") and len(k["id"]) == 14 for k in kids)
    assert "My signs" not in [k["name"] for k in kids]             # created on demand only


def test_migration_adds_only_two_blobs_and_is_idempotent(sdir):
    st = mk(sdir)
    assert blobs(st) == set()
    lib = SignLibrary(st)
    assert blobs(st) == {"taxonomy", "placement"}
    before = lib.taxonomy.tree()
    n_audit = len(st.read_audit())
    lib2 = SignLibrary(mk(sdir))
    assert lib2.taxonomy.tree() == before                          # same ids, same order
    assert len(mk(sdir).read_audit()) == n_audit                   # a second open writes nothing


def test_sign_resolves_to_base_category_and_path(sdir):
    lib = SignLibrary(mk(sdir))
    e = first_of(lib, "Family")
    assert e.node_id == top(lib, "Family")
    assert e.path == (LANG_ESL_NAME, "Family")
    assert lib.taxonomy.node_of(e.id) == e.node_id and lib.taxonomy.path_of(e.id) == e.path
    assert all(x.node_id and x.path[0] == LANG_ESL_NAME and x.category == x.path[-1] for x in lib.entries())


def test_old_store_layout_opens_unchanged(sdir):
    st = mk(sdir)
    eid = first_of(SignLibrary(_MemStore()), "Family").id
    st.save_blob("library", "overrides", {eid: {"label": "Mum", "category": "Old cat"}})
    st.save_blob("library", "recorded", {"u_aabbccddeeff": dict(default_label="Mine", notes="", aliases=[], category="Weird")})
    lib = SignLibrary(st)
    assert lib.get(eid).category == "Old cat" and lib.get(eid).label == "Mum"
    assert lib.get("u_aabbccddeeff").category == "Weird"
    assert top(lib, "Old cat") and top(lib, "Weird")               # nothing orphaned: nodes created
    assert st.load_blob("library", "overrides") == {eid: {"label": "Mum", "category": "Old cat"}}   # format untouched
    assert set(st.load_blob("library", "recorded")["u_aabbccddeeff"]) == {"default_label", "notes", "aliases", "category"}
    assert blobs(st) >= {"taxonomy", "placement", "overrides", "recorded"}


def test_in_memory_store_works():
    lib = SignLibrary()
    assert len(lib.taxonomy.tree()[0]["children"]) == 21
    e = first_of(lib, "Colors")
    sub = lib.taxonomy.add_node(top(lib, "Colors"), "Dark")
    lib.taxonomy.move_sign(e.id, sub)
    assert lib.get(e.id).category == "Dark" and lib.get(e.id).path[-2:] == ("Colors", "Dark")


# ---------------------------------------------------------------- compatibility with SignLibrary
def test_categories_and_filter_keep_working(sdir):
    lib = SignLibrary(mk(sdir))
    assert lib.categories() == CATS
    e = first_of(lib, "Family")
    assert all(x.category == "Family" for x in lib.entries(category="Family")) and e in lib.entries(category="Family")
    sub = lib.taxonomy.add_node(top(lib, "Family"), "Cousins")
    lib.taxonomy.move_sign(e.id, sub)
    assert "Cousins" in lib.categories() and lib.get(e.id).category == "Cousins"
    lib.hide(e.id)
    assert lib.categories() == CATS                                # hidden signs do not contribute


def test_update_category_finds_or_creates_top_level(sdir):
    lib = SignLibrary(mk(sdir))
    e = first_of(lib, "Family")
    lib.update(e.id, category="Colors")                            # existing top-level node
    assert lib.get(e.id).node_id == top(lib, "Colors") and len(lib.taxonomy.tree()[0]["children"]) == 21
    lib.update(e.id, category="Brand new")                         # created under ESL
    g = lib.get(e.id)
    assert g.category == "Brand new" and g.path == (LANG_ESL_NAME, "Brand new") and top(lib, "Brand new")
    assert "Brand new" in lib.categories()
    lib2 = SignLibrary(mk(sdir))
    assert lib2.get(e.id).category == "Brand new" and lib2.get(e.id).node_id == g.node_id


def test_update_category_case_insensitive_reuses_node(sdir):
    lib = SignLibrary(mk(sdir))
    e = first_of(lib, "Family")
    lib.update(e.id, category="colors")
    assert lib.get(e.id).node_id == top(lib, "Colors") and lib.get(e.id).category == "Colors"


def test_reset_restores_base_category(sdir):
    lib = SignLibrary(mk(sdir))
    e = first_of(lib, "Family")
    lib.update(e.id, category="Colors")
    lib.reset(e.id)
    assert lib.get(e.id).category == "Family" and lib.get(e.id).node_id == top(lib, "Family")


def test_recorded_sign_lands_in_my_signs(sdir):
    lib = SignLibrary(mk(sdir))
    uid = lib.add_recorded("Hello friend", window())
    e = lib.get(uid)
    assert e.category == USER_CATEGORY == "My signs" and e.path == (LANG_ESL_NAME, "My signs")
    assert top(lib, "My signs") == e.node_id
    assert lib.taxonomy.tree()[0]["children"][-1]["name"] == "My signs"     # appended after the dictionary ones
    lib2 = SignLibrary(mk(sdir))
    assert lib2.get(uid).node_id == e.node_id and "My signs" in lib2.categories()
    uid2 = lib2.add_recorded("Other", window(seed=1), category="Custom")
    assert lib2.get(uid2).path == (LANG_ESL_NAME, "Custom")


def test_delete_recorded_forgets_placement(sdir):
    st = mk(sdir)
    lib = SignLibrary(st)
    uid = lib.add_recorded("Hello friend", window())
    assert uid in st.load_blob("library", "placement")
    lib.delete_recorded(uid)
    assert uid not in st.load_blob("library", "placement")
    assert uid not in [e.id for e in lib.entries()]


# ---------------------------------------------------------------- tree edits
def test_add_and_rename_node(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    n = t.add_node(top(lib, "Family"), "Cousins")
    assert t.path_of_node(n) == (LANG_ESL_NAME, "Family", "Cousins")
    t.rename_node(n, "Cousins and kin")
    assert t.node(n)["name"] == "Cousins and kin"
    assert SignLibrary(mk(sdir)).taxonomy.node(n)["name"] == "Cousins and kin"
    t.rename_node(n, "COUSINS AND KIN")                           # same node, case change allowed
    assert t.node(n)["name"] == "COUSINS AND KIN"


def test_rename_top_level_keeps_signs_and_survives_reopen(sdir):
    lib = SignLibrary(mk(sdir))
    ids = [e.id for e in lib.entries(category="Family")]
    lib.taxonomy.rename_node(top(lib, "Family"), "Relatives")
    assert {e.id for e in lib.entries(category="Relatives")} == set(ids) and not lib.entries(category="Family")
    lib2 = SignLibrary(mk(sdir))
    assert {e.id for e in lib2.entries(category="Relatives")} == set(ids)
    assert "Family" not in lib2.categories() and len(lib2.taxonomy.tree()[0]["children"]) == 21


def test_sibling_names_unique_case_insensitive(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    with pytest.raises(LibraryError):
        t.add_node(LANG_ESL, "family")
    a = t.add_node(top(lib, "Family"), "Sub")
    with pytest.raises(LibraryError):
        t.add_node(top(lib, "Family"), "SUB")
    b = t.add_node(top(lib, "Colors"), "Sub")                      # same name under another parent is fine
    with pytest.raises(LibraryError):
        t.rename_node(top(lib, "Colors"), "Family")
    with pytest.raises(LibraryError):
        t.move_node(b, top(lib, "Family"))                         # would collide with `a`
    assert t.node(a)["parent"] == top(lib, "Family")


def test_bad_names_rejected(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    for bad in ["a/b", "a\\b", "bad\x00name", "tab\tname", "x" * 41, "", "   ", "line\nbreak", 5, None]:
        with pytest.raises(LibraryError):
            t.add_node(LANG_ESL, bad)
        with pytest.raises(LibraryError):
            t.rename_node(top(lib, "Family"), bad)
    assert len(t.tree()[0]["children"]) == 21
    assert t.add_node(LANG_ESL, "x" * 40)                          # exactly the limit is fine
    assert t.add_node(LANG_ESL, "  Spaced   name ") and t.find_child(LANG_ESL, "Spaced name")


def test_invalid_ids_raise_library_error(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    e = first_of(lib, "Family")
    for call in (lambda: t.add_node("nope", "x"), lambda: t.rename_node("nope", "x"),
                 lambda: t.move_node("nope", LANG_ESL), lambda: t.move_node(top(lib, "Family"), "nope"),
                 lambda: t.delete_node("nope"), lambda: t.delete_node(top(lib, "Family"), move_signs_to="nope"),
                 lambda: t.move_sign(e.id, "nope"), lambda: t.move_sign("no_such_sign", top(lib, "Colors")),
                 lambda: t.move_signs([e.id, "no_such_sign"], top(lib, "Colors")),
                 lambda: t.reorder(LANG_ESL, ["nope"]), lambda: t.node_of("no_such_sign"),
                 lambda: t.move_sign(e.id, LANG_ESL)):
        with pytest.raises(LibraryError):
            call()
    assert lib.get(e.id).category == "Family"                      # nothing half-applied


def test_move_and_reorder(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    fam, col, edu = top(lib, "Family"), top(lib, "Colors"), top(lib, "Education")
    t.move_node(edu, fam)
    assert t.path_of_node(edu) == (LANG_ESL_NAME, "Family", "Education")
    assert len(t.children(LANG_ESL)) == 20
    e = first_of(lib, "Education")
    assert e.path == (LANG_ESL_NAME, "Family", "Education")        # its signs follow the node
    t.move_node(edu, LANG_ESL, index=0)
    assert t.children(LANG_ESL)[0] == edu
    kids = t.children(LANG_ESL)
    t.reorder(LANG_ESL, [kids[2], kids[1]])
    assert t.children(LANG_ESL)[:3] == [kids[2], kids[1], kids[0]]
    assert [t.node(i)["order"] for i in t.children(LANG_ESL)] == list(range(21))
    t2 = SignLibrary(mk(sdir)).taxonomy
    assert t2.children(LANG_ESL) == t.children(LANG_ESL)
    with pytest.raises(LibraryError):
        t.reorder(fam, [col])                                      # not a child of fam


def test_move_top_level_keeps_unplaced_signs(sdir):
    lib = SignLibrary(mk(sdir))
    ids = {e.id for e in lib.entries(category="Colors")}
    lib.taxonomy.move_node(top(lib, "Colors"), top(lib, "Family"))
    assert {e.id for e in lib.entries(category="Colors")} == ids
    assert {e.id for e in SignLibrary(mk(sdir)).entries(category="Colors")} == ids
    assert len(SignLibrary(mk(sdir)).taxonomy.children(LANG_ESL)) == 20     # not re-created at reopening


def test_depth_limit(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    n = LANG_ESL
    for i in range(MAX_LEVELS):
        n = t.add_node(n, f"L{i}")
    assert t.depth(n) == MAX_LEVELS == 4
    with pytest.raises(LibraryError):
        t.add_node(n, "too deep")
    with pytest.raises(LibraryError):
        t.move_node(top(lib, "Family"), n)                         # target is already at the last level
    with pytest.raises(LibraryError):
        t.move_node(top(lib, "L0"), n)


def test_move_subtree_respects_depth(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    a = t.add_node(top(lib, "Family"), "A")
    b = t.add_node(a, "B")
    c = t.add_node(b, "C")                                         # Family(1) A(2) B(3) C(4)
    with pytest.raises(LibraryError):
        t.move_node(top(lib, "Family"), top(lib, "Colors"))        # subtree height 3 under depth 1 -> level 5
    t.move_node(a, top(lib, "Colors"))                             # A,B,C -> levels 2..4: fits
    assert t.path_of_node(c) == (LANG_ESL_NAME, "Colors", "A", "B", "C")


def test_cycle_rejected(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    a = t.add_node(top(lib, "Family"), "A")
    b = t.add_node(a, "B")
    for tgt in (a, b):
        with pytest.raises(LibraryError):
            t.move_node(top(lib, "Family"), tgt)
    with pytest.raises(LibraryError):
        t.move_node(a, a)
    assert t.path_of_node(b) == (LANG_ESL_NAME, "Family", "A", "B")


def test_language_node_protected(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    with pytest.raises(LibraryError):
        t.delete_node(LANG_ESL)
    with pytest.raises(LibraryError):
        t.delete_node(LANG_ESL, move_signs_to=top(lib, "Family"))
    with pytest.raises(LibraryError):
        t.move_node(LANG_ESL, top(lib, "Family"))
    other = t.add_node(None, "Other Language")                     # further languages are possible
    assert t.node(other)["kind"] == "language" and [n["id"] for n in t.tree()] == [LANG_ESL, other]
    with pytest.raises(LibraryError):
        t.move_node(other, LANG_ESL)
    with pytest.raises(LibraryError):
        t.add_node(None, "other language")
    x = t.add_node(other, "Greetings")
    assert t.path_of_node(x) == ("Other Language", "Greetings")
    assert lib.taxonomy.node(LANG_ESL)["name"] == LANG_ESL_NAME


# ---------------------------------------------------------------- delete
def test_delete_moves_signs_to_parent(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    sub = t.add_node(top(lib, "Family"), "Cousins")
    e = first_of(lib, "Family")
    t.move_sign(e.id, sub)
    grand = t.add_node(sub, "Far")
    t.delete_node(sub)
    g = lib.get(e.id)
    assert g.node_id == top(lib, "Family") and g.category == "Family"      # to the parent
    assert t.path_of_node(grand) == (LANG_ESL_NAME, "Family", "Far")        # child re-parented
    with pytest.raises(LibraryError):
        t.node(sub)
    assert SignLibrary(mk(sdir)).get(e.id).node_id == top(lib, "Family")


def test_delete_with_move_signs_to(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    n_all = len(lib.entries(include_hidden=True))
    fam_ids = {e.id for e in lib.entries(category="Family")}
    col_ids = {e.id for e in lib.entries(category="Colors")}
    t.delete_node(top(lib, "Family"), move_signs_to=top(lib, "Colors"))
    assert len(t.children(LANG_ESL)) == 20 and "Family" not in lib.categories()
    assert {e.id for e in lib.entries(category="Colors")} == fam_ids | col_ids
    assert len(lib.entries(include_hidden=True)) == n_all
    lib2 = SignLibrary(mk(sdir))
    assert {e.id for e in lib2.entries(category="Colors")} == fam_ids | col_ids        # Family not re-created
    assert len(lib2.taxonomy.children(LANG_ESL)) == 20


def test_delete_top_level_without_target_goes_to_unsorted_and_loses_nothing(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    ids = {e.id for e in lib.entries(category="Sports")}
    assert ids
    t.delete_node(top(lib, "Sports"))
    uns = top(lib, UNSORTED)
    assert uns and {e.id for e in lib.entries(category=UNSORTED)} == ids
    assert all(lib.get(i).node_id == uns for i in ids)
    assert all(e.node_id and e.node_id in {n for n in t.assignments().values()} for e in lib.entries())
    assert len(SignLibrary(mk(sdir)).entries(category=UNSORTED)) == len(ids)


def test_delete_rejects_destination_inside_deleted_subtree(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    sub = t.add_node(top(lib, "Family"), "Cousins")
    with pytest.raises(LibraryError):
        t.delete_node(top(lib, "Family"), move_signs_to=sub)
    with pytest.raises(LibraryError):
        t.delete_node(sub, move_signs_to=sub)
    assert t.node(sub)["name"] == "Cousins"


def test_delete_reparent_makes_names_unique_and_checks_depth(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    fam = top(lib, "Family")
    a = t.add_node(fam, "Dup")
    t.add_node(a, "Dup")                                           # a child named like its parent
    t.delete_node(a)                                               # child -> Family; fine here (a is gone)
    assert [t.node(i)["name"] for i in t.children(fam)] == ["Dup"]
    p = LANG_ESL
    chain = []
    for i in range(MAX_LEVELS):
        p = t.add_node(p, f"Q{i}")
        chain.append(p)
    k = t.add_node(top(lib, "Colors"), "Kid")
    t.add_node(k, "GrandKid")
    with pytest.raises(LibraryError):
        t.delete_node(top(lib, "Colors"), move_signs_to=chain[-2])     # Kid subtree would pass level 4
    assert t.node(k)["parent"] == top(lib, "Colors")


# ---------------------------------------------------------------- signs
def test_move_sign_persists_across_reopen_and_data_untouched(sdir):
    def snap():
        man = ROOT / "data" / "manifest.json"
        lm = ROOT / "data" / "landmarks"
        files = sorted(lm.glob("*.npy"))[:200]
        return (man.stat().st_mtime_ns, man.stat().st_size, lm.stat().st_mtime_ns,
                [(f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files])
    before = snap()
    lib = SignLibrary(mk(sdir))
    e = first_of(lib, "Family")
    sub = lib.taxonomy.add_node(top(lib, "Colors"), "Moved here")
    lib.taxonomy.move_sign(e.id, sub)
    assert lib.get(e.id).category == "Moved here" and lib.get(e.id).path == (LANG_ESL_NAME, "Colors", "Moved here")
    assert not lib.get(e.id).edited                                # a pure placement is not an edit of the sign
    lib2 = SignLibrary(mk(sdir))
    g = lib2.get(e.id)
    assert g.node_id == sub and g.category == "Moved here" and lib2.taxonomy.node_of(e.id) == sub
    assert e.id in lib2.taxonomy.signs_in(sub)
    assert snap() == before


def test_move_signs_is_one_store_write(sdir):
    st = mk(sdir)
    lib = SignLibrary(st)
    ids = [e.id for e in lib.entries(category="Family")][:5]
    assert len(ids) == 5
    n0 = len(st.read_audit())
    lib.taxonomy.move_signs(ids, top(lib, "Colors"))
    new = st.read_audit()[n0:]
    assert [a["id"] for a in new if a["action"] == "blob_save"] == ["library/placement"] and len(new) == 1
    assert all(lib.get(i).category == "Colors" for i in ids)
    lib.taxonomy.move_signs([], top(lib, "Colors"))                # no-op
    assert len(st.read_audit()) == n0 + 1


def test_empty_category_allowed_and_survives_reopen(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    n = t.add_node(LANG_ESL, "Brand new empty")
    sub = t.add_node(n, "Inner")
    assert t.signs_in(n, recursive=True) == [] and "Brand new empty" not in lib.categories()
    t2 = SignLibrary(mk(sdir)).taxonomy
    assert t2.node(n)["name"] == "Brand new empty" and t2.path_of_node(sub) == (LANG_ESL_NAME, "Brand new empty", "Inner")
    t2.delete_node(n)                                              # deleting an empty branch needs no target
    assert [x for x in t2.tree()[0]["children"] if x["name"] == "Inner"]


def test_signs_in_counts(sdir):
    lib = SignLibrary(mk(sdir))
    t = lib.taxonomy
    n_fam = len(lib.entries(category="Family", include_hidden=True))
    sub = t.add_node(top(lib, "Family"), "S")
    e = first_of(lib, "Family")
    t.move_sign(e.id, sub)
    assert len(t.signs_in(top(lib, "Family"))) == n_fam - 1
    assert len(t.signs_in(top(lib, "Family"), recursive=True)) == n_fam
    assert t.signs_in(sub) == [e.id]
    assert sum(len(t.signs_in(c)) for c in t.children(LANG_ESL)) + len(t.signs_in(sub)) == len(lib.entries(include_hidden=True))


def test_listeners_notified_and_entries_fresh(sdir):
    lib = SignLibrary(mk(sdir))
    seen = []
    lib.taxonomy.listeners.append(seen.append)
    e = first_of(lib, "Family")
    lib.taxonomy.move_sign(e.id, top(lib, "Colors"))
    lib.taxonomy.rename_node(top(lib, "Colors"), "Hues")
    assert seen == [{e.id}, None]
    assert lib.get(e.id).category == "Hues"


# ---------------------------------------------------------------- pure Taxonomy (no SignLibrary)
def test_pure_taxonomy_without_sign_provider():
    t = Taxonomy(_MemStore())
    assert [n["id"] for n in t.tree()] == [LANG_ESL]
    c = t.add_node(LANG_ESL, "A")
    t.move_sign("any_id", c)                                       # no sign list: any id accepted
    assert t.node_of("any_id") == c and t.path_of("any_id") == (LANG_ESL_NAME, "A")
    with pytest.raises(LibraryError):
        t.node_of("other")
    t.delete_node(c)
    assert t.node_of("any_id") == t.find_child(LANG_ESL, UNSORTED)


def test_pure_migration_from_sign_map_is_deterministic_and_pins_on_rename():
    signs = {"1": "banana", "2": "Apple", "3": "apple", "4": "Cherry"}
    t = pure(signs)
    assert [t.node(i)["name"].lower() for i in t.children(LANG_ESL)] == ["apple", "banana", "cherry"]
    assert t.node_of("2") == t.node_of("3")                        # case-insensitive: same node
    n = t.node_of("1")
    t.rename_node(n, "Bananas")
    assert t.path_of("1")[-1] == "Bananas"                          # pinned: still found after the rename
    assert t.migrate() is False                                    # idempotent
    assert len(t.children(LANG_ESL)) == 3


def test_corrupt_taxonomy_blob_is_rebuilt():
    st = _MemStore()
    st.save_blob("library", "taxonomy", {"nodes": {"x": {"name": "", "parent": "zz", "order": "a", "kind": "?"}}})
    st.save_blob("library", "placement", ["not", "a", "dict"])
    t = Taxonomy(st, base_category={"1": "Fam"}.get, sign_ids=lambda: ["1"])
    assert t.path_of("1") == (LANG_ESL_NAME, "Fam")
    assert st.load_blob("library", "placement") == {}
