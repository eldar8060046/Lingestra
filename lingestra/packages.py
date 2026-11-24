"""Sign packages (`.lsign`): export and import signs with their landmark examples (Qt-free).

A package is a zip (no pickle) holding `manifest.json` and `takes/<n>.npy` (float32 landmark windows,
(frames, 67, 3)). With a passphrase the same zip bytes are wrapped in an authenticated container:
    b'LSGN\\x01' | u32 header length | JSON header (scrypt parameters, salt, chunk size) | AES-256-GCM chunks
Each chunk (1 MiB of plaintext) has its own nonce; the chunk index, a final flag and the header are
authenticated, so truncation, reordering, extension or header edits are detected.

Manifest: format 'lingestra-signs', format_version, n_pts 67, app, encrypted, tree (language > categories,
nested {name, children}) and signs [{uid, label, default_label, aliases, notes, path, source, active,
takes: [{file, fps, auto, sha256}]}]. `uid` is stable: 'esl:<dictionary id>' for a dictionary sign, else a
uuid4 hex kept in the library blob 'library/uids'.

Import never trusts ids from the file (new signs get 'u_<hex>'); everything is validated before the first
write; the library is changed by ONE batch call (SignLibrary.import_signs). Label text and notes are never
logged. Errors that a user can act on are PackageError.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import secrets
import stat
import struct
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from . import features as F
from .library import (LibraryError, MAX_LABEL, MAX_NOTES, OUT_FPS, _check_window, _clean_aliases, _clean_text,
                      norm_text)

FORMAT, FORMAT_VERSION, EXT = "lingestra-signs", 1, ".lsign"
APP = "lingestra"
MAGIC = b"LSGN\x01"
CHUNK = 1 << 20
SCRYPT = dict(n=2 ** 15, r=8, p=1)
MAX_SIGNS, MAX_TAKE_FILES, MAX_TAKES_PER_SIGN = 5000, 30000, 40
MAX_TOTAL_BYTES, MAX_FILE_BYTES, MAX_MANIFEST_BYTES = 2 << 30, 20 << 20, 32 << 20
MAX_RATIO, RATIO_MIN_SIZE = 250, 64 << 10
MAX_NODES, MAX_ABS = 5000, 1e4
WRONG = "wrong passphrase or damaged file"
_TAKE_RE = re.compile(r"^takes/[0-9]{1,6}\.npy$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_UID_RE = re.compile(r"^(esl:[A-Za-z0-9_-]{1,32}|[0-9a-f]{32})$")


class PackageError(ValueError):
    """A package cannot be created or read; the message is meant for the user."""


class PassphraseRequired(PackageError):
    pass


@dataclass
class ExportReport:
    path: str
    signs: int = 0
    takes: int = 0
    categories: int = 0
    size: int = 0                    # bytes of the file written
    encrypted: bool = False
    seconds: float = 0.0
    skipped: int = 0                 # signs left out (no usable example)
    warnings: list = field(default_factory=list)


@dataclass
class PackagePreview:
    encrypted: bool = False
    needs_passphrase: bool = False
    format_version: int = 0
    app: str = ""
    file_size: int = 0
    bytes_total: int = 0             # uncompressed size of the landmark files
    signs: int = 0
    takes: int = 0
    categories: int = 0              # distinct category nodes (without languages)
    languages: list = field(default_factory=list)
    # the following need the target library (inspect_package(..., lib=lib)); None without it
    new_signs: int | None = None
    duplicates: int | None = None
    dictionary_merges: int | None = None
    label_conflicts: int | None = None
    new_categories: int | None = None
    items: list = field(default_factory=list)    # [{label, path, status, takes}] for a list view (lib given)


@dataclass
class ImportReport:
    created: int = 0                 # new signs
    merged: int = 0                  # existing signs that got extra takes
    duplicates: int = 0              # signs already imported before (nothing new)
    dictionary_merges: int = 0
    conflicts: int = 0               # new signs whose label already existed locally
    skipped: int = 0                 # signs skipped by on_label_conflict='skip'
    takes_added: int = 0
    takes_skipped: int = 0           # takes already present (same hash)
    categories_created: int = 0
    changed_ids: list = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------- hashing / npy helpers
def npy_bytes(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr, dtype=np.float32), allow_pickle=False)
    return buf.getvalue()


def window_hash(arr) -> str:
    return hashlib.sha256(npy_bytes(arr)).hexdigest()


def parse_npy(data: bytes) -> np.ndarray:
    """Validate and decode one landmark file (header first, so a lying header cannot allocate memory)."""
    try:
        bio = io.BytesIO(data)
        ver = np.lib.format.read_magic(bio)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(bio)
        elif ver == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(bio)
        else:
            raise PackageError("unsupported landmark file")
        if dtype.kind != "f" or dtype.itemsize not in (2, 4, 8) or len(shape) != 3:
            raise PackageError("landmark files must hold floating point windows")
        if shape[1] != F.N_PTS or shape[2] != 3:
            raise PackageError(f"landmark window has {shape[1]} points, expected {F.N_PTS}")
        if not (1 <= shape[0] <= 3000):
            raise PackageError("landmark window has an unusable number of frames")
        if bio.tell() + int(np.prod(shape)) * dtype.itemsize != len(data):
            raise PackageError("landmark file has the wrong size")
        a = np.load(io.BytesIO(data), allow_pickle=False)
        a = _check_window(a)
    except PackageError:
        raise
    except (LibraryError, ValueError, EOFError, OSError, TypeError, MemoryError) as e:
        raise PackageError(f"invalid landmark file ({type(e).__name__})") from None
    if np.isinf(a).any() or bool((np.abs(np.nan_to_num(a)) > MAX_ABS).any()):
        raise PackageError("landmark values out of range")
    if np.isnan(a).all():
        raise PackageError("landmark window holds no data")
    return np.ascontiguousarray(a)


# ---------------------------------------------------------------- encryption container
def _pw(passphrase) -> bytes:
    import unicodedata
    if not isinstance(passphrase, str) or not passphrase:
        raise PackageError("the passphrase may not be empty")
    return unicodedata.normalize("NFKC", passphrase).encode("utf-8")


def _kdf(passphrase, salt, n, r, p) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(_pw(passphrase))


def _nonce(idx: int) -> bytes:
    return struct.pack(">IQ", 0, idx)


def _aad(head: bytes, idx: int, final: bool) -> bytes:
    return MAGIC + head + struct.pack(">QB", idx, 1 if final else 0)


def _encrypt_stream(src, dst, passphrase):
    salt = secrets.token_bytes(16)
    head = json.dumps(dict(cipher="aes-256-gcm", kdf="scrypt", salt=base64.b64encode(salt).decode(),
                           chunk=CHUNK, **SCRYPT), sort_keys=True, separators=(",", ":")).encode()
    aes = AESGCM(_kdf(passphrase, salt, **SCRYPT))
    dst.write(MAGIC + struct.pack(">I", len(head)) + head)
    cur, idx = src.read(CHUNK), 0
    while True:
        nxt = src.read(CHUNK) if len(cur) == CHUNK else b""
        final = not nxt
        dst.write(aes.encrypt(_nonce(idx), cur, _aad(head, idx, final)))
        if final:
            break
        cur, idx = nxt, idx + 1


def _decrypt_stream(f, passphrase, limit=MAX_TOTAL_BYTES) -> io.BytesIO:
    """`f` is positioned just after the magic. Raises PackageError(WRONG) on any authentication failure."""
    try:
        (hl,) = struct.unpack(">I", f.read(4))
        if not (2 <= hl <= 4096):
            raise PackageError(WRONG)
        head = f.read(hl)
        h = json.loads(head.decode("utf-8"))
        salt = base64.b64decode(h["salt"], validate=True)
        n, r, p, chunk = int(h["n"]), int(h["r"]), int(h["p"]), int(h["chunk"])
        if (h.get("cipher"), h.get("kdf")) != ("aes-256-gcm", "scrypt") or len(salt) < 16 \
                or not (2 ** 12 <= n <= 2 ** 17 and n & (n - 1) == 0 and 1 <= r <= 8 and 1 <= p <= 4
                        and 4096 <= chunk <= 16 << 20):
            raise PackageError(WRONG)
    except PackageError:
        raise
    except Exception:
        raise PackageError(WRONG) from None
    if passphrase is None:
        raise PassphraseRequired("this package is protected by a passphrase")
    aes = AESGCM(_kdf(passphrase, salt, n, r, p))
    out, idx = io.BytesIO(), 0
    cur = f.read(chunk + 16)
    if len(cur) < 16:
        raise PackageError(WRONG)
    while True:
        nxt = f.read(chunk + 16) if len(cur) == chunk + 16 else b""
        final = not nxt
        try:
            out.write(aes.decrypt(_nonce(idx), cur, _aad(head, idx, final)))
        except InvalidTag:
            raise PackageError(WRONG) from None
        if out.tell() > limit:
            raise PackageError("package too large")
        if final:
            break
        cur, idx = nxt, idx + 1
    out.seek(0)
    return out


def _open_source(path, passphrase):
    """-> (binary file object holding the zip, encrypted, file size). Raises PassphraseRequired when needed."""
    p = Path(path)
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            head = f.read(len(MAGIC))
            if head == MAGIC:
                if size > MAX_TOTAL_BYTES + (MAX_TOTAL_BYTES >> 10) + 8192:
                    raise PackageError("package too large")
                return _decrypt_stream(f, passphrase), True, size
        if head[:2] != b"PK":
            raise PackageError("this is not a Lingestra sign package")
        return open(p, "rb"), False, size
    except OSError as e:
        raise PackageError(f"cannot read the file ({e.strerror or type(e).__name__})") from None


# ---------------------------------------------------------------- reading a package
@dataclass
class _Take:
    file: str
    fps: float
    auto: bool
    sha: str


@dataclass
class _Sign:
    uid: str
    label: str
    default_label: str
    aliases: list
    notes: str
    path: tuple
    source: str
    active: object
    takes: list


class _Pkg:
    def __init__(self, zf, infos, signs, nodes, version, app, total):
        self.zf, self.infos, self.signs, self.nodes = zf, infos, signs, nodes
        self.version, self.app, self.total = version, app, total

    def close(self):
        try:
            self.zf.close()
        except Exception:
            pass

    def read(self, name, limit=MAX_FILE_BYTES) -> bytes:
        info = self.infos[name]
        try:
            with self.zf.open(info) as f:
                data = f.read(min(info.file_size, limit) + 1)
        except (zipfile.BadZipFile, OSError, EOFError, zlib_error) as e:
            raise PackageError(f"damaged file ({type(e).__name__})") from None
        if len(data) != info.file_size:
            raise PackageError("damaged file (size mismatch)")
        return data

    def take_array(self, t: _Take) -> np.ndarray:
        data = self.read(t.file)
        if hashlib.sha256(data).hexdigest() != t.sha:
            raise PackageError("damaged file (checksum mismatch)")
        return parse_npy(data)


try:
    from zlib import error as zlib_error
except ImportError:                                   # pragma: no cover
    zlib_error = OSError


def _check_zip(zf):
    infos, total = {}, 0
    lst = zf.infolist()
    if len(lst) > MAX_TAKE_FILES + 1:
        raise PackageError("package holds too many files")
    for i in lst:
        n = i.filename
        if n in infos:
            raise PackageError("package holds duplicate entries")
        if (not n or n.startswith("/") or "\\" in n or "\x00" in n or ":" in n or
                any(part in ("", ".", "..") for part in n.split("/"))):
            raise PackageError("package holds an unsafe file name")
        if n != "manifest.json" and not _TAKE_RE.match(n):
            raise PackageError("package holds an unexpected file")
        mode = i.external_attr >> 16
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise PackageError("package holds a link or special file")
        if i.flag_bits & 0x1:
            raise PackageError("zip-level encryption is not supported")
        if i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise PackageError("unsupported compression")
        limit = MAX_MANIFEST_BYTES if n == "manifest.json" else MAX_FILE_BYTES
        if i.file_size > limit:
            raise PackageError("package holds a file that is too large")
        if i.file_size >= RATIO_MIN_SIZE and i.file_size > MAX_RATIO * max(i.compress_size, 1):
            raise PackageError("package looks like a compression bomb")
        total += i.file_size
        infos[n] = i
    if total > MAX_TOTAL_BYTES:
        raise PackageError("package is too large (more than 2 GiB uncompressed)")
    if "manifest.json" not in infos:
        raise PackageError("this is not a Lingestra sign package (no manifest)")
    return infos, total


def _num(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (lo <= v <= hi):
        raise PackageError(f"manifest: bad {name}")
    return float(v)


def _name(v, what="category name"):
    from .taxonomy import clean_name
    try:
        return clean_name(v)
    except LibraryError:
        raise PackageError(f"manifest: invalid {what}") from None


def _path(v):
    from .taxonomy import MAX_LEVELS
    if not isinstance(v, list) or not (1 <= len(v) <= 1 + MAX_LEVELS):
        raise PackageError("manifest: bad category path")
    return tuple(_name(x) for x in v)


def _flatten_tree(tree) -> list:
    """Nested [{name, children}] -> list of node paths (every node), validated and bounded."""
    from .taxonomy import MAX_LEVELS
    out, stack = [], [((), tree)]
    if not isinstance(tree, list):
        raise PackageError("manifest: bad tree")
    while stack:
        base, nodes = stack.pop()
        if not isinstance(nodes, list):
            raise PackageError("manifest: bad tree")
        for n in nodes:
            if not isinstance(n, dict):
                raise PackageError("manifest: bad tree")
            p = base + (_name(n.get("name")),)
            if len(p) > 1 + MAX_LEVELS:
                raise PackageError("manifest: category tree too deep")
            out.append(p)
            if len(out) > MAX_NODES:
                raise PackageError("manifest: too many categories")
            if n.get("children"):
                stack.append((p, n["children"]))
    return out


def _parse(fobj) -> _Pkg:
    try:
        zf = zipfile.ZipFile(fobj)
    except (zipfile.BadZipFile, OSError, EOFError):
        raise PackageError("this is not a Lingestra sign package") from None
    try:
        infos, total = _check_zip(zf)
        pkg = _Pkg(zf, infos, [], [], 0, "", total)
        raw = pkg.read("manifest.json", MAX_MANIFEST_BYTES)

        def bad_const(c):
            raise ValueError(c)
        try:
            m = json.loads(raw.decode("utf-8"), parse_constant=bad_const)
        except (ValueError, RecursionError):
            raise PackageError("manifest is not valid") from None
        if not isinstance(m, dict) or m.get("format") != FORMAT:
            raise PackageError("this is not a Lingestra sign package")
        ver = m.get("format_version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver < 1:
            raise PackageError("manifest: bad format_version")
        if ver > FORMAT_VERSION:
            raise PackageError(f"this package uses a newer format (version {ver}); update Lingestra to open it")
        if m.get("n_pts") != F.N_PTS or isinstance(m.get("n_pts"), bool):
            raise PackageError(f"manifest: n_pts must be {F.N_PTS}")
        sl = m.get("signs")
        if not isinstance(sl, list):
            raise PackageError("manifest: bad sign list")
        if len(sl) > MAX_SIGNS:
            raise PackageError(f"package holds too many signs (max {MAX_SIGNS})")
        nodes = _flatten_tree(m.get("tree", []))
        signs, uids, files = [], set(), set()
        for s in sl:
            if not isinstance(s, dict):
                raise PackageError("manifest: bad sign")
            uid = s.get("uid")
            if not (isinstance(uid, str) and _UID_RE.match(uid)) or uid in uids:
                raise PackageError("manifest: bad or repeated sign id")
            uids.add(uid)
            try:
                label = _clean_text(s.get("label"), "label", MAX_LABEL)
                default = _clean_text(s.get("default_label") or label, "label", MAX_LABEL)
                notes = _clean_text(s.get("notes", ""), "notes", MAX_NOTES, multiline=True, allow_empty=True)
                al = s.get("aliases", [])
                if not isinstance(al, list):
                    raise LibraryError("aliases")
                aliases = _clean_aliases(al)
            except LibraryError:
                raise PackageError("manifest: a sign has invalid text") from None
            source = s.get("source", "recorded")
            if source not in ("dictionary", "recorded"):
                raise PackageError("manifest: bad source")
            act = s.get("active")
            if act is not None and not isinstance(act, bool):
                raise PackageError("manifest: bad active flag")
            tl = s.get("takes")
            if not isinstance(tl, list) or not (1 <= len(tl) <= MAX_TAKES_PER_SIGN):
                raise PackageError(f"manifest: a sign needs 1..{MAX_TAKES_PER_SIGN} takes")
            takes = []
            for t in tl:
                if not isinstance(t, dict):
                    raise PackageError("manifest: bad take")
                fn, sha = t.get("file"), t.get("sha256")
                if not (isinstance(fn, str) and _TAKE_RE.match(fn)) or fn not in infos or fn in files:
                    raise PackageError("manifest: bad or missing take file")
                if not (isinstance(sha, str) and _SHA_RE.match(sha)) or not isinstance(t.get("auto", False), bool):
                    raise PackageError("manifest: bad take")
                files.add(fn)
                takes.append(_Take(fn, _num(t.get("fps", OUT_FPS), "fps", 5, 120), bool(t.get("auto", False)), sha))
            signs.append(_Sign(uid, label, default, aliases, notes, _path(s.get("path")), source, act, takes))
        if len(files) > MAX_TAKE_FILES:
            raise PackageError("package holds too many take files")
        if set(infos) - files - {"manifest.json"}:
            raise PackageError("package holds files the manifest does not list")
        pkg.signs, pkg.nodes, pkg.version, pkg.app = signs, nodes, ver, str(m.get("app", ""))[:40]
        return pkg
    except BaseException:
        zf.close()
        raise


def _load(path, passphrase):
    src, enc, size = _open_source(path, passphrase)
    try:
        pkg = _parse(src)
    except BaseException:
        src.close()
        raise
    return pkg, enc, size


# ---------------------------------------------------------------- classification against a library
def _classify(lib, s, imported, by_label):
    """-> (status, targets): 'duplicate' | 'dictionary' | 'conflict' | 'new'."""
    t = imported.get(s.uid)
    if t is not None:
        return "duplicate", [t]
    if s.uid.startswith("esl:") and s.uid[4:] in lib._base:
        return "dictionary", [s.uid[4:]]
    ids = by_label.get(norm_text(s.label))
    if ids:
        return "conflict", ids
    return "new", []


def _by_label(lib) -> dict:
    out = {}
    for i in lib._order:
        e = lib._entries.get(i)
        if e is not None and not e.hidden:
            out.setdefault(norm_text(e.label), []).append(i)
    return out


def _count_new_nodes(lib, paths) -> int:
    """How many category/language nodes among `paths` (and their ancestors) do not exist yet."""
    tx, new, found = lib.taxonomy, set(), {}
    for p in paths:
        cur, ok = None, True
        for k, name in enumerate(p):
            key = p[:k + 1]
            if not ok:
                new.add(tuple(norm_text(x) for x in key))
                continue
            nxt = tx.find_child(cur, name)
            if nxt is None:
                ok = False
                new.add(tuple(norm_text(x) for x in key))
            cur = nxt
    return len(new)


def inspect_package(path, passphrase=None, lib=None) -> PackagePreview:
    """Read only the manifest and the file sizes (no writes). With `lib`, also classify every sign against
    that library (new / already imported / merged into a dictionary sign / same label)."""
    try:
        pkg, enc, size = _load(path, passphrase)
    except PassphraseRequired:
        return PackagePreview(encrypted=True, needs_passphrase=True, file_size=Path(path).stat().st_size)
    try:
        cats = {tuple(norm_text(x) for x in p) for p in pkg.nodes if len(p) > 1}
        for s in pkg.signs:
            for k in range(2, len(s.path) + 1):
                cats.add(tuple(norm_text(x) for x in s.path[:k]))
        langs = list(dict.fromkeys([p[0] for p in pkg.nodes] + [s.path[0] for s in pkg.signs]))
        pv = PackagePreview(encrypted=enc, format_version=pkg.version, app=pkg.app, file_size=size,
                            bytes_total=sum(pkg.infos[t.file].file_size for s in pkg.signs for t in s.takes),
                            signs=len(pkg.signs), takes=sum(len(s.takes) for s in pkg.signs),
                            categories=len(cats), languages=langs)
        if lib is not None:
            imported, by_label = lib.imported_map(), _by_label(lib)
            cnt = dict(new=0, duplicate=0, dictionary=0, conflict=0)
            for s in pkg.signs:
                st, _ = _classify(lib, s, imported, by_label)
                cnt[st] += 1
                pv.items.append(dict(label=s.label, path=list(s.path), status=st, takes=len(s.takes)))
            pv.new_signs, pv.duplicates = cnt["new"] + cnt["conflict"], cnt["duplicate"]
            pv.dictionary_merges, pv.label_conflicts = cnt["dictionary"], cnt["conflict"]
            paths = list(pkg.nodes) + [s.path for s in pkg.signs]
            pv.new_categories = _count_new_nodes(lib, paths)
        return pv
    finally:
        pkg.close()


# ---------------------------------------------------------------- import
def import_package(lib, path, *, passphrase=None, activate="keep", on_label_conflict="variant",
                   on_duplicate="skip", progress=None) -> ImportReport:
    """Import a package into `lib` in ONE batch. progress(stage, done, total): stage 'check' (takes verified)
    then 'import' (signs written). The caller refreshes templates once afterwards (report.changed_ids)."""
    if activate not in ("keep", "all", "none"):
        raise ValueError("activate must be keep, all or none")
    if on_label_conflict not in ("variant", "merge_takes", "skip"):
        raise ValueError("on_label_conflict must be variant, merge_takes or skip")
    if on_duplicate != "skip":
        raise ValueError("on_duplicate must be 'skip'")
    t0 = time.time()
    pkg, _enc, _size = _load(path, passphrase)
    try:
        # 1) validate every take (checksum, shape, values) before anything is written
        n_all = sum(len(s.takes) for s in pkg.signs)
        done = 0
        for s in pkg.signs:
            for t in s.takes:
                pkg.take_array(t)
                done += 1
                if progress and (done % 25 == 0 or done == n_all):
                    progress("check", done, n_all)
        # 2) plan against the library
        rep = ImportReport()
        imported, by_label = lib.imported_map(), _by_label(lib)
        local, planned, items = {}, {}, []

        def have(target, shas):
            """Hashes already present for `target` (loads its local takes only when a package take is unknown)."""
            if target not in local:
                local[target] = (set(lib.imported_hashes(target)), False)
            h, full = local[target]
            if not full and not all(x in h for x in shas):
                for n in lib.take_numbers(target):
                    try:
                        h.add(window_hash(lib._raw(target, n)[0]))
                    except Exception:
                        pass
                local[target] = (h, True)
            return h

        def loader(t):
            return lambda t=t: pkg.take_array(t)

        for s in pkg.signs:
            st, targets = _classify(lib, s, imported, by_label)
            if st == "conflict":
                if on_label_conflict == "skip":
                    rep.skipped += 1
                    continue
                if on_label_conflict == "merge_takes":
                    same = [i for i in targets if lib._entries[i].path == s.path]
                    targets, st = [(same or targets)[0]], "merge_conflict"
                else:
                    rep.conflicts += 1
                    st = "new"
            if st in ("duplicate", "dictionary", "merge_conflict"):
                tgt = targets[0]
                h = have(tgt, [t.sha for t in s.takes]) | planned.setdefault(tgt, set())
                keep = []
                for t in s.takes:
                    if t.sha in h:
                        rep.takes_skipped += 1
                    else:
                        h.add(t.sha)
                        planned[tgt].add(t.sha)
                        keep.append(dict(data=loader(t), fps=t.fps, auto=t.auto, sha=t.sha))
                if st == "duplicate":
                    rep.duplicates += 1
                elif st == "dictionary":
                    rep.dictionary_merges += 1
                if keep:
                    rep.merged += 1
                items.append(dict(op="merge", id=tgt, uid=s.uid, takes=keep))
            else:
                seen, keep = set(), []
                for t in s.takes:
                    if t.sha in seen:
                        rep.takes_skipped += 1
                        continue
                    seen.add(t.sha)
                    keep.append(dict(data=loader(t), fps=t.fps, auto=t.auto, sha=t.sha))
                it = dict(op="new", uid=s.uid, label=s.label, default_label=s.default_label, notes=s.notes,
                          aliases=s.aliases, path=s.path, active=s.active, takes=keep)
                if s.uid.startswith("esl:"):
                    it["origin_uid"] = s.uid
                items.append(it)
                rep.created += 1
        # 3) one batch
        try:
            res = lib.import_signs(items, activate=activate, extra_paths=pkg.nodes,
                                   progress=(lambda d, n: progress("import", d, n)) if progress else None)
        except LibraryError as e:
            raise PackageError(f"import failed, nothing was changed ({e})") from None
        rep.takes_added = res["takes_added"]
        rep.categories_created = res["nodes_created"]
        rep.changed_ids = res["changed"]
        rep.seconds = time.time() - t0
        return rep
    finally:
        pkg.close()


# ---------------------------------------------------------------- export
def _select(lib, sign_ids, node_id, everything) -> list:
    if (sign_ids is not None) + (node_id is not None) + bool(everything) != 1:
        raise PackageError("choose exactly one of: signs, a category, everything")
    if sign_ids is not None:
        ids = [sign_ids] if isinstance(sign_ids, str) else list(sign_ids)
        ids = list(dict.fromkeys(ids))
        for i in ids:
            if i not in lib._entries:
                raise PackageError("an unknown sign was selected")
        return ids
    if everything:
        return [i for i in lib._order if not lib._entries[i].hidden]
    try:
        want = set(lib.taxonomy.signs_in(node_id, recursive=True))
    except LibraryError:
        raise PackageError("unknown category") from None
    return [i for i in lib._order if i in want and not lib._entries[i].hidden]


def _tree_for(lib, ids, node_id, everything) -> list:
    tx = lib.taxonomy
    keep = set()

    def add_with_ancestors(nid):
        while nid is not None and nid not in keep:
            keep.add(nid)
            nid = tx.node(nid)["parent"]
    if everything:
        keep = set(tx._nodes)
    else:
        for i in ids:
            add_with_ancestors(lib._entries[i].node_id)
        if node_id is not None:
            from .taxonomy import subtree_ids
            add_with_ancestors(node_id)
            keep |= set(subtree_ids(tx._nodes, node_id))

    def prune(nodes):
        return [dict(name=n["name"], children=prune(n["children"])) for n in nodes if n["id"] in keep]
    return prune(tx.tree())


def _count_tree(tree) -> int:
    return sum(1 + _count_tree(n["children"]) for n in tree)


def _finalize(tmp, target: Path, overwrite: bool):
    os.chmod(tmp, 0o600)
    if overwrite:
        os.replace(tmp, target)
        return
    try:
        os.link(tmp, target)                           # atomic and fails when the target exists
    except FileExistsError:
        raise PackageError("a file with this name already exists") from None
    except OSError:
        if target.exists():
            raise PackageError("a file with this name already exists") from None
        os.replace(tmp, target)
        return
    os.unlink(tmp)


def export_package(lib, path, *, sign_ids=None, node_id=None, everything=False, passphrase=None,
                   include_dictionary=True, overwrite=False, progress=None) -> ExportReport:
    """Write signs (explicit ids, a category sub-tree or everything) to `path` as a .lsign package.
    Dictionary signs carry their landmark animation as take 0 unless include_dictionary=False (then only
    dictionary signs with user takes are written, with those takes). Never overwrites a file unless
    overwrite=True. progress(stage='export', done, total)."""
    t0 = time.time()
    target = Path(path)
    if passphrase is not None:
        _pw(passphrase)
    if target.exists() and not overwrite:
        raise PackageError("a file with this name already exists")
    if not target.parent.is_dir():
        raise PackageError("the folder does not exist")
    ids = _select(lib, sign_ids, node_id, everything)
    uids = lib.uids_for(ids)
    rep = ExportReport(path=str(target), encrypted=passphrase is not None)
    fd, tmp1 = tempfile.mkstemp(dir=target.parent, prefix=".lsign_", suffix=".tmp")
    os.close(fd)
    tmp2 = None
    try:
        signs, n_files = [], 0
        with zipfile.ZipFile(tmp1, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for k, i in enumerate(ids):
                e = lib._entries[i]
                nums = lib.take_numbers(i)
                if i in lib._base and i not in lib._recorded and not include_dictionary:
                    nums = [n for n in nums if f"{i}_t{n}" in lib._take_keys]
                if len(nums) > MAX_TAKES_PER_SIGN:
                    rep.warnings.append(f"a sign had more than {MAX_TAKES_PER_SIGN} examples; the first ones were kept")
                    nums = nums[:MAX_TAKES_PER_SIGN]
                auto = lib._auto.get(i, {})
                takes = []
                for n in nums:
                    try:
                        raw, fps = lib._raw(i, n)
                        a = _check_window(raw)
                        if np.isnan(a).all():
                            raise LibraryError("empty")
                    except (KeyError, LibraryError):
                        rep.warnings.append("an example without usable data was left out")
                        continue
                    data = npy_bytes(a)
                    name = f"takes/{n_files}.npy"
                    n_files += 1
                    zi = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    zi.external_attr = 0o600 << 16
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(zi, data, compresslevel=4)
                    takes.append(dict(file=name, fps=float(fps), auto=str(n) in auto, sha256=hashlib.sha256(data).hexdigest()))
                if not takes:
                    rep.skipped += 1
                    continue
                if len(signs) >= MAX_SIGNS or n_files > MAX_TAKE_FILES:
                    raise PackageError("too many signs for one package; export a category at a time")
                signs.append(dict(uid=uids[i], label=e.label, default_label=e.default_label, aliases=list(e.aliases),
                                  notes=e.notes, path=list(e.path or (e.category,)), source=e.source,
                                  active=bool(lib.is_active(i)), takes=takes))
                rep.takes += len(takes)
                if progress:
                    progress("export", k + 1, len(ids))
            if not signs:
                raise PackageError("nothing to export")
            tree = _tree_for(lib, [i for i in ids], node_id, everything)
            man = dict(format=FORMAT, format_version=FORMAT_VERSION, n_pts=F.N_PTS, app=APP,
                       encrypted=passphrase is not None, created=int(time.time()), tree=tree, signs=signs)
            zi = zipfile.ZipInfo("manifest.json", (1980, 1, 1, 0, 0, 0))
            zi.external_attr = 0o600 << 16
            zf.writestr(zi, json.dumps(man, ensure_ascii=False).encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        rep.signs, rep.categories = len(signs), _count_tree(tree)
        out = tmp1
        if passphrase is not None:
            fd, tmp2 = tempfile.mkstemp(dir=target.parent, prefix=".lsign_", suffix=".tmp")
            with os.fdopen(fd, "wb") as dst, open(tmp1, "rb") as src:
                _encrypt_stream(src, dst, passphrase)
                dst.flush()
                os.fsync(dst.fileno())
            out = tmp2
        else:
            with open(tmp1, "rb") as f:
                os.fsync(f.fileno())
        rep.size = os.path.getsize(out)
        _finalize(out, target, overwrite)
        if out == tmp1:
            tmp1 = None
        else:
            tmp2 = None
        lib.store.audit("library_package_export", "export", "signer-admin",
                        {"signs": rep.signs, "takes": rep.takes, "encrypted": rep.encrypted})
        rep.seconds = time.time() - t0
        return rep
    finally:
        for t in (tmp1, tmp2):
            if t:
                try:
                    os.unlink(t)
                except OSError:
                    pass
