"""One place that decides where a finished message goes. Phase 1 has a single backend (the clipboard
ChatSender); the router exists so another way of delivering (a browser extension) can be added later
without touching the worker. Qt-free. Message text is never logged here."""
from __future__ import annotations

import logging

from .chat_sender import SendResult
from .message import format_message

log = logging.getLogger(__name__)


class DeliveryRouter:
    """Named backends with `deliver(text) -> SendResult`. send() formats the text, delivers it through the
    selected backend and, if that fails (ok=False or an exception), tries the fallback backend."""

    def __init__(self, backends: dict | None = None, default: str = "clipboard", fallback: str | None = None):
        self.backends = dict(backends or {})
        self.default, self.fallback = default, fallback

    def register(self, name: str, backend) -> None:
        self.backends[name] = backend

    def _deliver(self, name: str, text: str, submit: bool = False) -> SendResult:
        be = self.backends.get(name)
        if be is None:
            return SendResult(False, "none", f"no delivery backend {name!r}")
        if submit and getattr(be, "supports_submit", False):      # only a backend that says so may press Send
            return be.deliver(text, submit=True)
        return be.deliver(text)

    def send(self, text: str, meta=None, meta_mode: str = "off", backend: str | None = None,
             submit: bool = False) -> SendResult:
        """Without a fallback an exception reaches the caller unchanged (same as calling the backend directly).
        `submit` (opt-in) is passed to the selected backend only; the fallback never submits."""
        submit = submit is True and bool(str(text).strip())
        text = format_message(text, meta, meta_mode)
        name = backend or self.default
        fb = self.fallback if self.fallback and self.fallback != name else None
        try:
            res = self._deliver(name, text, submit)
        except Exception as e:
            if fb is None:
                raise
            log.info("delivery via %s failed (%s); trying %s", name, type(e).__name__, fb)
            return self._deliver(fb, text)
        if not res.ok and fb is not None:
            log.info("delivery via %s did not work; trying %s", name, fb)
            return self._deliver(fb, text)
        return res


class ChatSenderBackend:
    """The clipboard backend: wraps a ChatSender (its public API stays as it is)."""

    def __init__(self, sender):
        self.sender = sender

    def deliver(self, text: str) -> SendResult:
        return self.sender.send(text)
