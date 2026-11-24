"""Encrypted-at-rest local storage for unknown-sign landmark windows.

Stores ONLY landmark arrays (float, frames x points x coords) and small
metadata. Image-like arrays are rejected. Key sources, in order:
  1. passphrase (scrypt, salt kept beside the data)
  2. OS keyring (if a backend works)
  3. 0600 keyfile in the store directory
The audit log is a hash chain: each record holds SHA-256 of the previous one.
Limitation: it is tamper-EVIDENT for edits/reordering/mid-deletion; truncating
the tail is not detectable without an external anchor.

Generic blobs (used by lingestra.library for sign-library edits and recorded signs):
  save_blob(namespace, key, obj, actor=None)  obj = JSON-able value OR a floating ndarray of
  landmarks (same image-like rejection as unknown windows). Encrypted with the same Fernet key,
  written atomically with 0600 perms under <store>/blobs/<namespace>/<key>.enc.
  load_blob(namespace, key) / list_blobs(namespace) / delete_blob(namespace, key, actor=None).
  Namespaces and keys must match [A-Za-z0-9_-]{1,64}. Every save/delete appends an audit record
  (action blob_save / blob_delete, id "<namespace>/<key>", actor); content is never logged.
  audit(action, id, actor, extra) lets callers add their own records (extra must not hold content).

App passphrase (optional, OFF by default; the store is freely accessible unless the user turns it on):
  protection.json {"mode": "none"|"passphrase", "version": 1} is a non-secret marker. Stores without a marker
  keep opening as before (a kdf_salt file means "passphrase", detected the same way as always).
  SecureStore.protection() -> "none"|"passphrase"; SecureStore.peek_protection(dir) reads it without opening.
  Opening a passphrase store without a passphrase raises StoreLocked, with a wrong one WrongPassphrase (both
  are StoreError subclasses and neither changes anything on disk).
  set_passphrase(new, old=None) / clear_passphrase(old) RE-KEY the whole store crash-safely: everything is
  re-encrypted into a sibling directory, verified by decrypting each file and comparing plaintext hashes, then
  swapped in; the previous directory is kept as <store>.rekey-backup-<time> until the swap succeeded and is
  then deleted (keep_backup=True keeps it). Usable from a worker thread (no Qt); progress(done, total).
"""
from __future__ import annotations

import base64
import functools
import glob
import hashlib
import hmac
import io
import shutil
import threading
import unicodedata
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_GENESIS = "0" * 64
_CHECK_PLAINTEXT = b"lingestra-key-check-v1"
MAX_ARRAY_BYTES = 20 * 1024 * 1024
MAX_POINTS = 600  # MediaPipe holistic has 543; a wider 2nd axis smells like an image


_AUDIT_LOCK = threading.Lock()


MIN_PASSPHRASE = 8
MAX_PASSPHRASE = 256
_MARKER = "protection.json"
_MODES = ("none", "passphrase")


class StoreError(Exception):
    pass


class StoreLocked(StoreError):
    """The store is protected by a passphrase and none was given."""


class WrongPassphrase(StoreError):
    """A passphrase was given but it does not unlock this store."""


class InvalidPassphrase(StoreError):
    """A NEW passphrase does not meet the rules (type, 8..256 characters)."""


def normalize_passphrase(p, check: bool = True) -> str:
    """NFC-normalise; with check=True also enforce MIN_PASSPHRASE..MAX_PASSPHRASE characters (after NFC)."""
    if not isinstance(p, str):
        raise InvalidPassphrase("the passphrase must be text")
    p = unicodedata.normalize("NFC", p)
    if check and not (MIN_PASSPHRASE <= len(p) <= MAX_PASSPHRASE):
        raise InvalidPassphrase(f"the passphrase must have {MIN_PASSPHRASE} to {MAX_PASSPHRASE} characters")
    return p


def _derive(passphrase: str, salt: bytes) -> bytes:
    raw = Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(passphrase.encode("utf-8"))
    return base64.urlsafe_b64encode(raw)


def _keyring_backend():
    """The keyring module if a real backend exists (and LINGESTRA_NO_KEYRING is not set), else None."""
    if os.environ.get("LINGESTRA_NO_KEYRING"):
        return None
    try:
        import keyring
        from keyring.backends import fail
        if isinstance(keyring.get_keyring(), fail.Keyring):
            return None
        return keyring
    except Exception:
        return None


def _keyring_get(name: str):
    kr = _keyring_backend()
    if kr is None:
        return None
    try:
        return kr.get_password("Lingestra", name)
    except Exception:
        return None


def _keyring_set(name: str, value: str) -> bool:
    kr = _keyring_backend()
    if kr is None:
        return False
    try:
        kr.set_password("Lingestra", name, value)
        return True
    except Exception:
        return False


def _keyring_delete(name: str):
    kr = _keyring_backend()
    if kr is not None:
        try:
            kr.delete_password("Lingestra", name)
        except Exception:
            pass


def _sync(fn):
    """Serialise store operations on one SecureStore instance (a re-key must not interleave with writes)."""
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        with self._lock:
            return fn(self, *a, **k)
    return wrapper


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _default_dir() -> Path:
    from lingestra.output.chat_sender import app_data_dir
    return app_data_dir() / "secure_store"


def _chmod(path: Path, mode: int):
    try:
        os.chmod(path, mode)
    except OSError:
        pass  # e.g. Windows: ACLs apply instead


def _atomic_write(path: Path, data: bytes, mode: int = 0o600):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _chmod(Path(tmp), mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _check_landmarks(a) -> np.ndarray:
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.floating):
        raise StoreError(f"landmark arrays must be floating point, got {a.dtype}")
    if a.ndim not in (2, 3):
        raise StoreError(f"unexpected landmark array ndim {a.ndim}")
    if a.ndim == 2 and a.shape[1] > MAX_POINTS * 4:
        raise StoreError(f"image-like shape {a.shape} rejected")
    if a.ndim == 3 and a.shape[2] not in (2, 3, 4):
        raise StoreError(f"image-like shape {a.shape} rejected")
    if a.ndim == 3 and a.shape[1] > MAX_POINTS:
        raise StoreError(f"image-like shape {a.shape} rejected")
    if a.nbytes > MAX_ARRAY_BYTES:
        raise StoreError("array too large for a landmark window")
    return a


class SecureStore:
    def __init__(self, directory=None, passphrase: str | None = None):
        self.dir = Path(directory) if directory else _default_dir()
        self._lock = threading.RLock()
        self._recover_interrupted_swap(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        _chmod(self.dir, 0o700)
        self.unknown_dir = self.dir / "unknown"
        self.unknown_dir.mkdir(exist_ok=True)
        _chmod(self.unknown_dir, 0o700)
        self.audit_path = self.dir / "audit.log"
        self._mode, self._key = self._open(passphrase)
        self._fernet = Fernet(self._key)

    # ---- protection marker
    @staticmethod
    def _read_marker(directory: Path):
        try:
            m = json.loads((directory / _MARKER).read_text(encoding="utf-8"))
            return m["mode"] if m.get("mode") in _MODES else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    @staticmethod
    def _write_marker(directory: Path, mode: str):
        _atomic_write(directory / _MARKER, json.dumps({"mode": mode, "version": 1}).encode("utf-8"))

    @classmethod
    def peek_protection(cls, directory=None) -> str:
        """'none' or 'passphrase' for a store directory, WITHOUT opening or creating anything
        (a missing directory is 'none': a new store starts unprotected). Lets the UI decide to ask first."""
        d = Path(directory) if directory else _default_dir()
        m = cls._read_marker(d)
        if m:
            return m
        return "passphrase" if (d / "kdf_salt").exists() and not cls._stray_salt(d) else "none"

    @staticmethod
    def _stray_salt(d: Path) -> bool:
        """Legacy quirk: an old failed attempt to open a keyfile store WITH a passphrase left a kdf_salt behind.
        True when kdf_salt exists but key_check decrypts with the store's own (keyring/keyfile) key."""
        check = d / "key_check"
        if not check.exists() or not (d / "kdf_salt").exists():
            return False
        key = SecureStore._existing_plain_key(d)
        if not key:
            return False
        try:
            return Fernet(key).decrypt(check.read_bytes()) == _CHECK_PLAINTEXT
        except (InvalidToken, ValueError):
            return False

    def protection(self) -> str:
        """'none' (key in the OS keyring / keyfile) or 'passphrase'."""
        return self._mode

    # ---- keys
    @staticmethod
    def _keyring_name(d: Path) -> str:
        return "store-" + hashlib.sha256(str(Path(d).resolve()).encode()).hexdigest()[:16]

    @staticmethod
    def _existing_plain_key(d: Path):
        """The non-passphrase key if one already exists (keyring, then keyfile). Never creates anything."""
        k = _keyring_get(SecureStore._keyring_name(d))
        if k:
            return k.encode()
        kf = d / "store.key"
        if kf.exists():
            try:
                return kf.read_bytes().strip()
            except OSError:
                return None
        return None

    def _open(self, passphrase):
        """Work out the mode, derive/obtain the key and verify it. Writes NOTHING unless the store is brand new."""
        d = self.dir
        check = d / "key_check"
        salt_path = d / "kdf_salt"
        marker = self._read_marker(d)
        has_check = check.exists()
        fresh = marker is None and not has_check and not salt_path.exists()
        if marker is not None:
            mode = marker
        elif salt_path.exists() and not self._stray_salt(d):
            mode = "passphrase"                      # legacy store created with a passphrase
        else:
            mode = "none"
        if fresh:
            return self._create(passphrase)
        if mode == "passphrase":
            if not passphrase:
                raise StoreLocked("this store is protected by a passphrase")
            if not salt_path.exists():
                raise StoreError("the passphrase salt of this store is missing")
            salt = salt_path.read_bytes()
            for cand in dict.fromkeys((normalize_passphrase(passphrase, check=False), passphrase)):
                key = _derive(cand, salt)       # NFC first; the raw text second (stores made before NFC existed)
                if self._key_ok(key, check, create=not has_check):
                    return "passphrase", key
            raise WrongPassphrase("wrong passphrase")
        # mode none
        if passphrase:
            raise WrongPassphrase("this store is not protected by a passphrase")
        key = self._existing_plain_key(d) if has_check else self._plain_key_create()
        if key is None:
            raise StoreError("the key of this store is missing (keyring entry or store.key)")
        if not self._key_ok(key, check, create=not has_check):
            raise StoreError("wrong key for this store")
        return "none", key

    def _create(self, passphrase):
        d = self.dir
        if passphrase:
            salt = os.urandom(16)
            key = _derive(normalize_passphrase(passphrase, check=False), salt)
            _atomic_write(d / "kdf_salt", salt)
            mode = "passphrase"
        else:
            key = self._plain_key_create()
            mode = "none"
        _atomic_write(d / "key_check", Fernet(key).encrypt(_CHECK_PLAINTEXT))
        self._write_marker(d, mode)
        return mode, key

    def _plain_key_create(self) -> bytes:
        key = self._keyring_key()
        if key:
            return key
        keyfile = self.dir / "store.key"
        if keyfile.exists():
            return keyfile.read_bytes().strip()
        key = Fernet.generate_key()
        _atomic_write(keyfile, key)
        return key

    def _keyring_key(self):
        """Key kept in the OS keyring, if a real backend exists; else None. Creates it when absent."""
        name = self._keyring_name(self.dir)
        k = _keyring_get(name)
        if not k and _keyring_backend() is not None:
            k = Fernet.generate_key().decode()
            if not _keyring_set(name, k):
                return None
        return k.encode() if k else None

    @staticmethod
    def _key_ok(key: bytes, check: Path, create: bool) -> bool:
        """A check blob makes a wrong passphrase/key fail immediately (written only when it does not exist yet)."""
        try:
            f = Fernet(key)
        except ValueError:
            return False
        if not check.exists():
            if create:
                _atomic_write(check, f.encrypt(_CHECK_PLAINTEXT))
            return create
        try:
            return f.decrypt(check.read_bytes()) == _CHECK_PLAINTEXT
        except InvalidToken:
            return False

    # ---- ids
    def _path(self, id_: str) -> Path:
        if not isinstance(id_, str) or not _ID_RE.match(id_):
            raise StoreError("invalid id")
        return self.unknown_dir / f"{id_}.enc"

    # ---- (de)serialisation
    def _write(self, id_: str, arr: np.ndarray, meta: dict):
        buf = io.BytesIO()
        np.savez(buf, arr=arr, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
        _atomic_write(self._path(id_), self._fernet.encrypt(buf.getvalue()))

    @_sync
    def save_unknown(self, landmarks_window, meta: dict) -> str:
        arr = _check_landmarks(landmarks_window)
        meta = dict(meta or {})
        meta.setdefault("created", time.time())
        meta.setdefault("label", None)
        id_ = uuid.uuid4().hex
        self._write(id_, arr, meta)
        self._audit("save", id_, "system", {})
        return id_

    @_sync
    def load_unknown(self, id):
        p = self._path(id)
        if not p.exists():
            raise StoreError("not found")
        try:
            data = self._fernet.decrypt(p.read_bytes())
        except InvalidToken:
            raise StoreError("decryption failed (corrupt or wrong key)")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arr = z["arr"]
            meta = json.loads(z["meta"].tobytes().decode("utf-8"))
        return arr, meta

    @_sync
    def list_unknown(self) -> list[dict]:
        out = []
        for p in sorted(self.unknown_dir.glob("*.enc")):
            try:
                _, meta = self.load_unknown(p.stem)
                out.append({"id": p.stem, **meta})
            except StoreError:
                continue
        return out

    @_sync
    def label_unknown(self, id, label: str, actor: str):
        arr, meta = self.load_unknown(id)
        old = meta.get("label")
        meta["label"] = label
        self._write(id, arr, meta)
        self._audit("label", id, actor, {"old": old, "new": label})

    @_sync
    def delete_unknown(self, id, actor: str = "user"):
        p = self._path(id)
        if not p.exists():
            raise StoreError("not found")
        p.unlink()
        self._audit("delete", id, actor, {})

    # ---- generic encrypted blobs
    def _blob_dir(self, namespace: str, create=False) -> Path:
        if not isinstance(namespace, str) or not _ID_RE.match(namespace):
            raise StoreError("invalid namespace")
        d = self.dir / "blobs" / namespace
        if create:
            d.mkdir(parents=True, exist_ok=True)
            _chmod(d.parent, 0o700)
            _chmod(d, 0o700)
        return d

    def _blob_path(self, namespace: str, key: str, create=False) -> Path:
        if not isinstance(key, str) or not _ID_RE.match(key):
            raise StoreError("invalid id")
        return self._blob_dir(namespace, create) / f"{key}.enc"

    @_sync
    def save_blob(self, namespace: str, key: str, obj, actor: str | None = None):
        p = self._blob_path(namespace, key, create=True)
        if isinstance(obj, np.ndarray):
            arr = _check_landmarks(obj)
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            payload = b"A" + buf.getvalue()
        else:
            try:
                payload = b"J" + json.dumps(obj, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError):
                raise StoreError("blob is not JSON serialisable")
        _atomic_write(p, self._fernet.encrypt(payload))
        self._audit("blob_save", f"{namespace}/{key}", actor or "system", {})

    @_sync
    def load_blob(self, namespace: str, key: str):
        p = self._blob_path(namespace, key)
        if not p.exists():
            raise StoreError("not found")
        try:
            data = self._fernet.decrypt(p.read_bytes())
        except InvalidToken:
            raise StoreError("decryption failed (corrupt or wrong key)")
        kind, body = data[:1], data[1:]
        if kind == b"A":
            return np.load(io.BytesIO(body), allow_pickle=False)
        if kind == b"J":
            return json.loads(body.decode("utf-8"))
        raise StoreError("unknown blob format")

    @_sync
    def list_blobs(self, namespace: str) -> list[str]:
        d = self._blob_dir(namespace)
        return sorted(p.stem for p in d.glob("*.enc")) if d.exists() else []

    @_sync
    def delete_blob(self, namespace: str, key: str, actor: str | None = None):
        p = self._blob_path(namespace, key)
        if not p.exists():
            raise StoreError("not found")
        p.unlink()
        self._audit("blob_delete", f"{namespace}/{key}", actor or "system", {})

    @_sync
    def audit(self, action: str, id_: str, actor: str, extra: dict | None = None):
        self._audit(action, id_, actor, extra or {})

    @_sync
    def read_audit(self) -> list[dict]:
        if not self.audit_path.exists():
            return []
        return [json.loads(l) for l in self.audit_path.read_text().splitlines() if l.strip()]

    # ---- settings (small encrypted JSON)
    @_sync
    def save_settings(self, settings: dict):
        _atomic_write(self.dir / "settings.enc", self._fernet.encrypt(json.dumps(settings).encode()))

    @_sync
    def load_settings(self) -> dict:
        p = self.dir / "settings.enc"
        if not p.exists():
            return {}
        try:
            return json.loads(self._fernet.decrypt(p.read_bytes()))
        except InvalidToken:
            raise StoreError("settings decryption failed")

    # ---- audit log
    @staticmethod
    def _hash(body: dict) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _last_hash(self, path=None) -> str:
        path = path or self.audit_path
        if not path.exists():
            return _GENESIS
        lines = path.read_text().splitlines()
        return json.loads(lines[-1])["hash"] if lines else _GENESIS

    def _audit(self, action: str, id_: str, actor: str, extra: dict):
        with _AUDIT_LOCK:
            self._audit_locked(action, id_, actor, extra)

    def _audit_locked(self, action: str, id_: str, actor: str, extra: dict, path=None):
        path = path or self.audit_path
        body = {"ts": time.time(), "action": action, "id": id_, "actor": actor,
                "extra": extra, "prev": self._last_hash(path)}
        rec = {**body, "hash": self._hash(body)}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _chmod(path, 0o600)

    @_sync
    def verify_audit(self, path=None) -> bool:
        path = path or self.audit_path
        if not path.exists():
            return True
        prev = _GENESIS
        try:
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                h = rec.pop("hash")
                if rec.get("prev") != prev or self._hash(rec) != h:
                    return False
                prev = h
        except (ValueError, KeyError, TypeError):
            return False
        return True

    # ---- re-keying (turn the app passphrase on / off / change it)
    def set_passphrase(self, new: str, old: str | None = None, *, progress=None, keep_backup: bool = False):
        """Protect the whole store with passphrase `new` (or change it). `old` is required when the store already
        has a passphrase. Returns None, or the Path of the old copy if it could not be deleted / keep_backup=True.
        Raises InvalidPassphrase (rules), WrongPassphrase (old), StoreError; the original is left untouched on failure.
        Blocking and CPU-heavy (scrypt + every file): call from a worker thread. progress(done, total) is called
        after each file is re-encrypted and again after each is verified; an exception raised by it aborts cleanly."""
        new = normalize_passphrase(new)
        with self._lock:
            self._check_old(old)
            return self._rekey("passphrase", new, progress, keep_backup)

    def clear_passphrase(self, old: str, *, progress=None, keep_backup: bool = False):
        """Remove the passphrase: re-key to a fresh random key kept in the OS keyring / 0600 keyfile. No-op (returns
        None) when the store is not passphrase-protected. Same failure semantics as set_passphrase."""
        with self._lock:
            if self._mode == "none":
                return None
            self._check_old(old)
            return self._rekey("none", None, progress, keep_backup)

    def _check_old(self, old):
        if self._mode != "passphrase":
            return
        if not old:
            raise WrongPassphrase("the current passphrase is required")
        salt = (self.dir / "kdf_salt").read_bytes()
        for cand in dict.fromkeys((normalize_passphrase(old, check=False), old)):
            if hmac.compare_digest(_derive(cand, salt), self._key):
                return
        raise WrongPassphrase("wrong passphrase")

    @staticmethod
    def _fsync_dir(d: Path):
        try:
            fd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    @staticmethod
    def _recover_interrupted_swap(d: Path):
        """A crash between the two renames of a re-key leaves no store directory: promote the verified new
        directory, else put the backup back. Only runs when the store directory is missing."""
        if d.exists() or not d.parent.exists():
            return
        esc = glob.escape(d.name)
        news = sorted(d.parent.glob(f".{esc}.rekey-new-*"))
        verified = [n for n in news if (n / ".verified").exists()]
        backups = sorted(d.parent.glob(f"{esc}.rekey-backup-*"))
        try:
            if verified:
                os.rename(verified[-1], d)
                try:
                    (d / ".verified").unlink()
                except OSError:
                    pass
            elif backups:
                os.rename(backups[-1], d)
        except OSError:
            pass

    def _plaintext_files(self) -> list[Path]:
        """Relative paths of every encrypted data file (unknown windows, blobs, settings)."""
        out = sorted(p.relative_to(self.dir) for p in (self.dir / "unknown").glob("*.enc"))
        blobs = self.dir / "blobs"
        if blobs.is_dir():
            for ns in sorted(blobs.iterdir()):
                if ns.is_dir():
                    out += sorted(p.relative_to(self.dir) for p in ns.glob("*.enc"))
        if (self.dir / "settings.enc").exists():
            out.append(Path("settings.enc"))
        return out

    def _rekey(self, target: str, new_pass, progress, keep_backup: bool):
        src, parent, name = self.dir, self.dir.parent, self.dir.name
        for stale in parent.glob(f".{glob.escape(name)}.rekey-new-*"):
            shutil.rmtree(stale, ignore_errors=True)            # leftovers of an earlier crash; never active
        stamp = time.strftime("%Y%m%dT%H%M%S")
        n = 0
        while True:
            tag = stamp + (f"-{n}" if n else "")
            new, backup = parent / f".{name}.rekey-new-{tag}", parent / f"{name}.rekey-backup-{tag}"
            if not new.exists() and not backup.exists():
                break
            n += 1
        files = self._plaintext_files()
        total = 2 * len(files)
        kname = self._keyring_name(src)
        prior_kr, kr_touched = _keyring_get(kname), False

        def tick(done):
            if progress is not None:
                progress(done, total)

        try:
            new.mkdir(mode=0o700)
            _chmod(new, 0o700)
            (new / "unknown").mkdir()
            _chmod(new / "unknown", 0o700)
            if target == "passphrase":
                salt = os.urandom(16)
                key = _derive(new_pass, salt)
                _atomic_write(new / "kdf_salt", salt)
            else:
                key = Fernet.generate_key()
                if _keyring_backend() is not None and _keyring_set(kname, key.decode()):
                    kr_touched = True
                elif _keyring_backend() is not None and prior_kr:
                    raise StoreError("could not update the OS keyring entry")
                else:
                    _atomic_write(new / "store.key", key)
            fern = Fernet(key)
            hashes: dict[str, str] = {}
            for i, rel in enumerate(files):
                try:
                    plain = self._fernet.decrypt((src / rel).read_bytes())
                except InvalidToken:
                    raise StoreError(f"a stored file could not be decrypted ({rel.name}); nothing was changed")
                hashes[rel.as_posix()] = _sha(plain)
                dst = new / rel
                if not dst.parent.exists():
                    dst.parent.mkdir(parents=True)
                    _chmod(dst.parent.parent, 0o700)
                    _chmod(dst.parent, 0o700)
                _atomic_write(dst, fern.encrypt(plain))
                tick(i + 1)
            _atomic_write(new / "key_check", fern.encrypt(_CHECK_PLAINTEXT))
            self._write_marker(new, target)
            old_chain_ok = self.verify_audit()
            if self.audit_path.exists():
                shutil.copyfile(self.audit_path, new / "audit.log")
                _chmod(new / "audit.log", 0o600)
            with _AUDIT_LOCK:
                self._audit_locked("rekey", "store", "system",
                                   {"from": self._mode, "to": target, "files": len(files)}, path=new / "audit.log")
            self._rekey_verify(new, target, new_pass, hashes, old_chain_ok, tick, len(files))
            _atomic_write(new / ".verified", b"1")
        except BaseException as ex:
            shutil.rmtree(new, ignore_errors=True)
            if kr_touched:                                       # the original is still passphrase-protected
                if prior_kr:
                    _keyring_set(kname, prior_kr)
                else:
                    _keyring_delete(kname)
            if isinstance(ex, (OSError, InvalidToken)):
                raise StoreError(f"re-keying failed, nothing was changed ({type(ex).__name__})") from ex
            raise

        # ---- swap (verified). From here on the backup is kept on any failure.
        os.rename(src, backup)
        try:
            os.rename(new, src)
        except BaseException:
            os.rename(backup, src)
            shutil.rmtree(new, ignore_errors=True)
            raise
        self._fsync_dir(parent)
        try:
            (src / ".verified").unlink()
            if Fernet(key).decrypt((src / "key_check").read_bytes()) != _CHECK_PLAINTEXT or self._read_marker(src) != target:
                raise StoreError("the re-keyed store failed its final check")
        except BaseException:
            try:
                failed = parent / f".{name}.rekey-failed-{tag}"
                os.rename(src, failed)
                os.rename(backup, src)
                shutil.rmtree(failed, ignore_errors=True)
                if kr_touched:
                    _keyring_set(kname, prior_kr) if prior_kr else _keyring_delete(kname)
            except OSError:
                pass
            raise
        self._key, self._fernet, self._mode = key, fern, target
        if keep_backup:
            return backup
        if target == "passphrase":
            _keyring_delete(kname)                                # the old plain key no longer opens anything
        try:
            shutil.rmtree(backup)
        except OSError:
            return backup
        return None

    def _rekey_verify(self, new: Path, target: str, new_pass, hashes, old_chain_ok, tick, nfiles):
        """Independently rebuild the key from what is ON DISK, decrypt every file and compare plaintext hashes."""
        if self._read_marker(new) != target:
            raise StoreError("verification failed: protection marker")
        if target == "passphrase":
            key = _derive(new_pass, (new / "kdf_salt").read_bytes())
        else:
            k = _keyring_get(self._keyring_name(self.dir))
            key = k.encode() if k else (new / "store.key").read_bytes().strip()
        fern = Fernet(key)
        try:
            if fern.decrypt((new / "key_check").read_bytes()) != _CHECK_PLAINTEXT:
                raise StoreError("verification failed: key check")
            on_disk = {p.relative_to(new).as_posix() for p in new.rglob("*.enc")}
            if on_disk != set(hashes):
                raise StoreError("verification failed: file list differs")
            for i, (rel, h) in enumerate(sorted(hashes.items())):
                if _sha(fern.decrypt((new / rel).read_bytes())) != h:
                    raise StoreError("verification failed: content differs")
                tick(nfiles + i + 1)
        except InvalidToken:
            raise StoreError("verification failed: cannot decrypt with the new key")
        if self.verify_audit(new / "audit.log") != old_chain_ok:
            raise StoreError("verification failed: audit chain")
