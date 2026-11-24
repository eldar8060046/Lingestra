"""SecureStore protection marker, StoreLocked / WrongPassphrase and the crash-safe re-key
(set_passphrase / clear_passphrase). tmp dirs only; the OS keyring is never touched (LINGESTRA_NO_KEYRING)
except through an in-memory fake in the keyring tests."""
import os
import threading
import unicodedata

import numpy as np
import pytest

import lingestra.security.store as S
from lingestra.security.store import (InvalidPassphrase, SecureStore, StoreError, StoreLocked,
                                      WrongPassphrase)

PW = "correct horse"
PW2 = "battery staple 2"


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch):
    monkeypatch.setenv("LINGESTRA_NO_KEYRING", "1")


def lm(seed=0, n=24):
    return np.random.RandomState(seed).rand(n, 67, 3).astype(np.float32)


def populate(s, blobs=6, unknown=3):
    exp = {"blobs": {}, "unknown": {}, "settings": {"theme": "dark", "n": 3}}
    for i in range(blobs):
        ns = ("recorded", "edits", "misc")[i % 3]
        if i % 2:
            obj = lm(i)
            s.save_blob(ns, f"k{i}", obj, actor="t")
        else:
            obj = {"i": i, "text": f"sign é {i}"}
            s.save_blob(ns, f"k{i}", obj, actor="t")
        exp["blobs"][(ns, f"k{i}")] = obj
    for i in range(unknown):
        a = lm(100 + i)
        exp["unknown"][s.save_unknown(a, {"label": f"u{i}", "created": 1.0})] = a
    s.save_settings(exp["settings"])
    return exp


def check(s, exp):
    for (ns, k), obj in exp["blobs"].items():
        got = s.load_blob(ns, k)
        if isinstance(obj, np.ndarray):
            assert np.array_equal(got, obj)
        else:
            assert got == obj
    for i, a in exp["unknown"].items():
        arr, meta = s.load_unknown(i)
        assert np.array_equal(arr, a) and meta["created"] == 1.0
    assert s.load_settings() == exp["settings"]
    assert {m["id"] for m in s.list_unknown()} == set(exp["unknown"])
    assert s.verify_audit()


def snapshot(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def siblings(d):
    return sorted(p.name for p in d.parent.iterdir())


# ------------------------------------------------------------------ defaults and marker
def test_default_store_is_open_and_marked_none(tmp_path):
    s = SecureStore(tmp_path / "s")
    assert s.protection() == "none"
    assert (tmp_path / "s" / "protection.json").read_text().replace(" ", "") == '{"mode":"none","version":1}'
    exp = populate(s)
    s2 = SecureStore(tmp_path / "s")                        # nothing needed to reopen
    assert s2.protection() == "none"
    check(s2, exp)


def test_peek_protection_does_not_create_or_open(tmp_path):
    d = tmp_path / "s"
    assert SecureStore.peek_protection(d) == "none" and not d.exists()
    SecureStore(d).set_passphrase(PW)
    assert SecureStore.peek_protection(d) == "passphrase"


def test_new_store_with_passphrase_is_marked(tmp_path):
    s = SecureStore(tmp_path / "s", passphrase="pw")        # constructor stays permissive (legacy callers)
    assert s.protection() == "passphrase"
    with pytest.raises(StoreLocked):
        SecureStore(tmp_path / "s")


def test_exceptions_are_store_errors():
    assert issubclass(StoreLocked, StoreError) and issubclass(WrongPassphrase, StoreError)
    assert issubclass(InvalidPassphrase, StoreError) and StoreLocked is not WrongPassphrase


def test_keyfile_store_unchanged_byte_for_byte_when_opened(tmp_path):
    d = tmp_path / "s"
    populate(SecureStore(d))
    before = snapshot(d)
    SecureStore(d)
    SecureStore(d).load_settings()
    assert snapshot(d) == before


def test_legacy_keyfile_store_without_marker_opens_and_is_not_rewritten(tmp_path):
    d = tmp_path / "s"
    exp = populate(SecureStore(d))
    (d / "protection.json").unlink()
    before = snapshot(d)
    s = SecureStore(d)
    assert s.protection() == "none"
    check(s, exp)
    assert snapshot(d) == before and not (d / "protection.json").exists()


def test_legacy_passphrase_store_without_marker_is_detected(tmp_path):
    d = tmp_path / "s"
    exp = populate(SecureStore(d, passphrase="pw"))
    (d / "protection.json").unlink()                        # exactly what an old store looks like
    before = snapshot(d)
    assert SecureStore.peek_protection(d) == "passphrase"
    with pytest.raises(StoreLocked):
        SecureStore(d)
    with pytest.raises(WrongPassphrase):
        SecureStore(d, passphrase="nope")
    s = SecureStore(d, passphrase="pw")
    assert s.protection() == "passphrase"
    check(s, exp)
    assert snapshot(d) == before


def test_legacy_stray_salt_on_keyfile_store_still_opens(tmp_path):
    d = tmp_path / "s"
    exp = populate(SecureStore(d))
    (d / "protection.json").unlink()
    (d / "kdf_salt").write_bytes(os.urandom(16))            # left by the old failed "passphrase on a keyfile store"
    assert SecureStore.peek_protection(d) == "none"
    s = SecureStore(d)
    assert s.protection() == "none"
    check(s, exp)


def test_passphrase_on_unprotected_store_is_wrong_and_writes_nothing(tmp_path):
    d = tmp_path / "s"
    populate(SecureStore(d))
    before = snapshot(d)
    with pytest.raises(WrongPassphrase):
        SecureStore(d, passphrase="whatever1")
    assert snapshot(d) == before and not (d / "kdf_salt").exists()


# ------------------------------------------------------------------ turning the passphrase on / off
def test_set_passphrase_then_reopen_requires_it(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    assert s.set_passphrase(PW) is None
    assert s.protection() == "passphrase" and not (d / "store.key").exists()
    check(s, exp)                                           # the open instance keeps working
    before = snapshot(d)
    with pytest.raises(StoreLocked):
        SecureStore(d)
    with pytest.raises(WrongPassphrase):
        SecureStore(d, passphrase="not the one")
    assert snapshot(d) == before                            # failed opens damage nothing
    s2 = SecureStore(d, passphrase=PW)
    assert s2.protection() == "passphrase"
    check(s2, exp)
    assert siblings(d) == ["s"]                             # backup removed after the verified swap
    for p in d.rglob("*.enc"):                              # nothing readable with the old keyfile key
        assert b"sign" not in p.read_bytes()


def test_clear_passphrase_returns_to_none(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    s.set_passphrase(PW)
    assert s.clear_passphrase(PW) is None
    assert s.protection() == "none" and not (d / "kdf_salt").exists()
    check(s, exp)
    s2 = SecureStore(d)                                     # free access again
    assert s2.protection() == "none"
    check(s2, exp)
    assert siblings(d) == ["s"]


def test_change_passphrase(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    s.set_passphrase(PW)
    with pytest.raises(WrongPassphrase):
        s.set_passphrase(PW2)                               # old is required
    with pytest.raises(WrongPassphrase):
        s.set_passphrase(PW2, old="wrong wrong")
    s.set_passphrase(PW2, old=PW)
    with pytest.raises(WrongPassphrase):
        SecureStore(d, passphrase=PW)
    check(SecureStore(d, passphrase=PW2), exp)


def test_wrong_old_passphrase_changes_nothing(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    populate(s)
    s.set_passphrase(PW)
    before = snapshot(d)
    with pytest.raises(WrongPassphrase):
        s.clear_passphrase("wrong wrong")
    assert snapshot(d) == before and siblings(d) == ["s"]


def test_clear_on_unprotected_store_is_a_noop(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    populate(s)
    before = snapshot(d)
    assert s.clear_passphrase("anything") is None
    assert snapshot(d) == before


@pytest.mark.parametrize("bad", ["short", "1234567", "x" * 257, "", None, b"bytes-pass-word"])
def test_bad_new_passphrase_rejected_store_untouched(tmp_path, bad):
    d = tmp_path / "s"
    s = SecureStore(d)
    populate(s)
    before = snapshot(d)
    with pytest.raises(InvalidPassphrase):
        s.set_passphrase(bad)
    assert snapshot(d) == before and s.protection() == "none" and siblings(d) == ["s"]


def test_length_limits_inclusive(tmp_path):
    s = SecureStore(tmp_path / "s")
    s.set_passphrase("12345678")
    s.set_passphrase("y" * 256, old="12345678")
    assert S.normalize_passphrase("12345678") == "12345678"


def test_unicode_passphrase_nfc_equivalence(tmp_path):
    composed = "café sécurité"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    s.set_passphrase(decomposed)
    check(SecureStore(d, passphrase=composed), exp)
    check(SecureStore(d, passphrase=decomposed), exp)
    with pytest.raises(WrongPassphrase):
        SecureStore(d, passphrase="cafe securite")


def test_audit_chain_valid_after_rekey_and_has_no_secret(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    populate(s)
    n_before = len(s.read_audit())
    s.set_passphrase(PW)
    assert s.verify_audit()
    recs = s.read_audit()
    assert len(recs) == n_before + 1 and recs[-1]["action"] == "rekey"
    assert recs[-1]["extra"]["from"] == "none" and recs[-1]["extra"]["to"] == "passphrase"
    s.clear_passphrase(PW)
    assert [r["action"] for r in s.read_audit()][-2:] == ["rekey", "rekey"]
    s.save_blob("misc", "after", {"a": 1})                  # chain keeps growing after the swap
    s2 = SecureStore(d)
    assert s2.verify_audit() and s2.read_audit()[-1]["id"] == "misc/after"
    assert PW.encode() not in (d / "audit.log").read_bytes()


def test_keep_backup_true_keeps_a_decryptable_old_copy(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    kept = s.set_passphrase(PW, keep_backup=True)
    assert kept is not None and kept.name.startswith("s.rekey-backup-") and kept.is_dir()
    check(SecureStore(kept), exp)                           # old keyfile still opens it


def test_big_store_rekey_roundtrip_and_progress(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = {"blobs": {}, "unknown": {}, "settings": {"x": 1}}
    for i in range(200):
        obj = lm(i, 8) if i % 2 else {"i": i, "t": "w" * (i % 17)}
        s.save_blob("recorded", f"b{i:03d}", obj)
        exp["blobs"][("recorded", f"b{i:03d}")] = obj
    s.save_settings(exp["settings"])
    calls = []
    s.set_passphrase(PW, progress=lambda a, b: calls.append((a, b)))
    assert calls and calls[-1][0] == calls[-1][1] == 2 * 201
    assert [c[0] for c in calls] == sorted(c[0] for c in calls) and len({c[1] for c in calls}) == 1
    check(SecureStore(d, passphrase=PW), exp)
    s.clear_passphrase(PW)
    check(SecureStore(d), exp)


def test_rekey_from_a_worker_thread(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    out = []
    t = threading.Thread(target=lambda: out.append(s.set_passphrase(PW)))
    t.start(); t.join(60)
    assert out == [None]
    check(SecureStore(d, passphrase=PW), exp)


# ------------------------------------------------------------------ failure injection
def _assert_untouched(d, before, exp, passphrase=None):
    assert snapshot(d) == before
    assert siblings(d) == [d.name]                          # no backup / partial directories
    check(SecureStore(d, passphrase=passphrase), exp)


@pytest.mark.parametrize("fail_at", [1, 4, 9, 13])
def test_write_failure_leaves_original_untouched(tmp_path, monkeypatch, fail_at):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    before = snapshot(d)
    real, calls = S._atomic_write, []

    def flaky(path, data, mode=0o600):
        calls.append(path)
        if len(calls) == fail_at:
            raise OSError("disk full")
        return real(path, data, mode)
    monkeypatch.setattr(S, "_atomic_write", flaky)
    with pytest.raises(StoreError):
        s.set_passphrase(PW)
    monkeypatch.setattr(S, "_atomic_write", real)
    assert len(calls) == fail_at and s.protection() == "none"
    _assert_untouched(d, before, exp)
    s.save_blob("misc", "still-writable", {"ok": 1})        # the instance is still fully usable


def test_verification_failure_leaves_original_untouched(tmp_path, monkeypatch):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    before = snapshot(d)

    def bad(*a, **k):
        raise StoreError("verification failed: content differs")
    monkeypatch.setattr(SecureStore, "_rekey_verify", bad)
    with pytest.raises(StoreError, match="verification"):
        s.set_passphrase(PW)
    _assert_untouched(d, before, exp)


def test_corrupted_rewrite_is_caught_by_verification(tmp_path, monkeypatch):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    before = snapshot(d)
    real = S._atomic_write

    def corrupting(path, data, mode=0o600):                 # silently write the wrong content for one blob
        if path.name == "k1.enc":
            data = S.Fernet(S.Fernet.generate_key()).encrypt(b"Jgarbage")
        return real(path, data, mode)
    monkeypatch.setattr(S, "_atomic_write", corrupting)
    with pytest.raises(StoreError):
        s.set_passphrase(PW)
    monkeypatch.setattr(S, "_atomic_write", real)
    _assert_untouched(d, before, exp)


def test_progress_callback_can_abort(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    before = snapshot(d)

    class Cancel(Exception):
        pass

    def cb(done, total):
        if done == 3:
            raise Cancel()
    with pytest.raises(Cancel):
        s.set_passphrase(PW, progress=cb)
    _assert_untouched(d, before, exp)


def test_undecryptable_file_aborts_without_changes(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    (d / "blobs" / "misc" / "k2.enc").write_bytes(b"garbage")
    before = snapshot(d)
    with pytest.raises(StoreError, match="could not be decrypted"):
        s.set_passphrase(PW)
    assert snapshot(d) == before and siblings(d) == ["s"]


def test_swap_failure_rolls_back(tmp_path, monkeypatch):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    before = snapshot(d)
    real, n = os.rename, []

    def rename(a, b):
        n.append(1)
        if len(n) == 2:                                     # second rename of the swap: new -> store
            raise OSError("boom")
        return real(a, b)
    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(OSError):
        s.set_passphrase(PW)
    monkeypatch.setattr(os, "rename", real)
    _assert_untouched(d, before, exp)
    assert s.protection() == "none"


def test_interrupted_swap_is_recovered_on_open(tmp_path):
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    kept = s.set_passphrase(PW, keep_backup=True)           # backup holds the old (keyfile) copy
    # crash simulation A: store dir missing, verified new dir present -> promoted
    new = tmp_path / ".s.rekey-new-20260101T000000"
    os.rename(d, new)
    (new / ".verified").write_bytes(b"1")
    assert not d.exists()
    check(SecureStore(d, passphrase=PW), exp)
    assert not (d / ".verified").exists()
    # crash simulation B: store dir missing, new dir NOT verified -> backup restored
    os.rename(d, tmp_path / ".s.rekey-new-20260101T000001")
    assert not d.exists()
    s3 = SecureStore(d)                                     # the keyfile backup is back
    assert s3.protection() == "none"
    check(s3, exp)
    assert kept is not None and not kept.exists()


# ------------------------------------------------------------------ keyring path (in-memory fake)
class FakeKeyring:
    def __init__(self):
        self.data = {}

    def get_password(self, svc, name):
        return self.data.get((svc, name))

    def set_password(self, svc, name, v):
        self.data[(svc, name)] = v

    def delete_password(self, svc, name):
        self.data.pop((svc, name), None)


def test_keyring_store_rekey_cycle(tmp_path, monkeypatch):
    fake = FakeKeyring()
    monkeypatch.setattr(S, "_keyring_backend", lambda: fake)
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    assert len(fake.data) == 1 and not (d / "store.key").exists()
    first = next(iter(fake.data.values()))
    s.set_passphrase(PW)
    assert fake.data == {}                                  # the plain key is gone once the passphrase is on
    check(SecureStore(d, passphrase=PW), exp)
    s.clear_passphrase(PW)
    assert len(fake.data) == 1 and next(iter(fake.data.values())) != first   # fresh key, not the old one
    check(SecureStore(d), exp)


def test_keyring_restored_when_clear_fails(tmp_path, monkeypatch):
    fake = FakeKeyring()
    monkeypatch.setattr(S, "_keyring_backend", lambda: fake)
    d = tmp_path / "s"
    s = SecureStore(d)
    exp = populate(s)
    s.set_passphrase(PW)
    fake.data[("Lingestra", SecureStore._keyring_name(d))] = "stale-dormant-value"
    before = snapshot(d)
    monkeypatch.setattr(SecureStore, "_rekey_verify", lambda *a, **k: (_ for _ in ()).throw(StoreError("verification failed")))
    with pytest.raises(StoreError):
        s.clear_passphrase(PW)
    assert fake.data[("Lingestra", SecureStore._keyring_name(d))] == "stale-dormant-value"
    assert snapshot(d) == before and siblings(d) == ["s"]
    check(SecureStore(d, passphrase=PW), exp)
