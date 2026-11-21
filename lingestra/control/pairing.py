"""Pairing codes and tokens for the browser extension. Qt-free, injectable clock, GUI-thread use only.

The code (6 digits, 5 minutes, single use) is shown in Settings; a valid code is exchanged for a token whose
SHA-256 hash is the only thing kept. Neither the code nor a raw token is ever logged or persisted."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

CODE_TTL_S = 300.0
MAX_FAILURES = 5
LOCKOUT_S = 60.0
MAX_TOKENS = 20                      # oldest paired browser is dropped beyond this


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class PairingManager:
    def __init__(self, clock=time.monotonic, hashes=None):
        self._clock = clock
        self._code: str | None = None
        self._code_until = 0.0
        self._failures = 0
        self._locked_until = 0.0
        self._hashes: list[str] = []
        self.import_hashes(hashes)

    # ---- pairing code
    def new_code(self) -> str:
        self._code = f"{secrets.randbelow(1_000_000):06d}"
        self._code_until = self._clock() + CODE_TTL_S
        return self._code

    def current_code(self) -> str | None:
        """The code to show the user; None when there is none or it expired."""
        if self._code is not None and self._clock() >= self._code_until:
            self._code = None
        return self._code

    def clear_code(self) -> None:
        self._code = None

    # ---- lockout
    def locked(self) -> bool:
        if self._locked_until and self._clock() >= self._locked_until:
            self._locked_until, self._failures = 0.0, 0
        return self._clock() < self._locked_until

    def _fail(self) -> None:
        self._failures += 1
        if self._failures >= MAX_FAILURES:
            self._locked_until = self._clock() + LOCKOUT_S
            self._failures = 0

    def check_code(self, code: str) -> bool:
        """True (and the code is used up) only for the live code. Every miss counts towards the lockout."""
        if self.locked():
            return False
        live = self.current_code()
        ok = live is not None and isinstance(code, str) and hmac.compare_digest(
            code.encode("utf-8"), live.encode("utf-8"))
        if ok:
            self._code = None
            self._failures = 0
            return True
        self._fail()
        return False

    # ---- tokens
    def issue_token(self) -> str:
        token = secrets.token_urlsafe(32)
        self._hashes.append(_hash(token))
        del self._hashes[:-MAX_TOKENS]
        return token

    def verify_token(self, token: str) -> bool:
        if self.locked():
            return False
        ok = False
        if isinstance(token, str) and token:
            h = _hash(token)
            for known in self._hashes:                  # no early exit: same work whichever one matches
                ok |= hmac.compare_digest(h, known)
        if ok:
            self._failures = 0
        else:
            self._fail()
        return ok

    def forget_all(self) -> None:
        self._hashes.clear()

    def has_tokens(self) -> bool:
        return bool(self._hashes)

    def export_hashes(self) -> list[str]:
        return list(self._hashes)

    def import_hashes(self, hashes) -> None:
        """Replace the known hashes (only well-formed 64-char hex strings are kept)."""
        out = []
        for h in hashes or ():
            if isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h) and h not in out:
                out.append(h)
        self._hashes = out[-MAX_TOKENS:]
