"""Optional footer for a finished message: how sure the recogniser was and how fast it answered.

Pure text formatting (no Qt, no I/O). Off by default; with 'off' the message is sent exactly as written.
Only numbers are added - never anything from the message itself is logged or stored here."""
from __future__ import annotations

from dataclasses import dataclass

META_MODES = ("off", "newline", "inline")


@dataclass
class MessageMeta:
    confidence_mean: float | None   # 0..1, mean over the words of the message
    confidence_min: float | None    # 0..1, the least sure word
    latency_ms: float | None        # mean processing time per word (events without a measurement are ignored)
    words: int


def build_meta(word_events) -> MessageMeta | None:
    """Meta for the sign events that make up one message (None when there are none)."""
    evs = [e for e in (word_events or ()) if e is not None]
    if not evs:
        return None
    conf = [float(e.confidence) for e in evs if getattr(e, "confidence", None) is not None]
    lat = [float(e.latency_ms) for e in evs if (getattr(e, "latency_ms", None) or 0) > 0]
    return MessageMeta(sum(conf) / len(conf) if conf else None, min(conf) if conf else None,
                       sum(lat) / len(lat) if lat else None, len(evs))


def footer(meta: MessageMeta | None) -> str:
    """'(confidence 87%, latency 140 ms)'; a part without a value is left out; '' when nothing is known."""
    if meta is None:
        return ""
    parts = []
    if meta.confidence_mean is not None:
        parts.append(f"confidence {round(meta.confidence_mean * 100):d}%")
    if meta.latency_ms is not None:
        parts.append(f"latency {round(meta.latency_ms):d} ms")
    return f"({', '.join(parts)})" if parts else ""


def format_message(text: str, meta: MessageMeta | None, mode: str = "off") -> str:
    """'off' (or an unknown mode, no meta, empty text) -> text unchanged; 'newline' / 'inline' add the footer."""
    if mode not in ("newline", "inline") or meta is None or not (text or "").strip():
        return text
    f = footer(meta)
    if not f:
        return text
    return f"{text}\n{f}" if mode == "newline" else f"{text} {f}"
