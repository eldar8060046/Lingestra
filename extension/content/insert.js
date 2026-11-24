/* Lingestra InsertionEngine: pure, dependency-free. Inserts text into an editable field following
 * docs/extension_protocol.md ("Insertion rules"). Exposes window.__lingestraInsert and module.exports.
 * Presses Enter / Send ONLY when the caller passes opts.submit === true (the user's opt-in "Press Send for me
 * after typing"), after a verified insertion, for non-empty text, never in password fields. Never logs the text. */
(function (root, factory) {
  const api = factory(root);
  try { root.__lingestraInsert = api; } catch (e) { /* frozen global: ignore */ }
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function (win) {
  "use strict";

  const METHODS = ["input-event", "exec-command", "paste-event", "value-setter"];
  const TEXT_TYPES = new Set(["text", "search", "email", "url", "tel"]);
  const SETTLE_MS = 30;

  // ---- classification -------------------------------------------------------------------------
  function classify(el) {
    if (!el || el.nodeType !== 1) return null;
    const tag = el.tagName;
    if (tag === "INPUT") {
      if (el.disabled || el.readOnly) return null;
      const type = (el.type || "text").toLowerCase();
      if (type === "password") return "password";
      return TEXT_TYPES.has(type) ? "input" : null;
    }
    if (tag === "TEXTAREA") return el.disabled || el.readOnly ? null : "textarea";
    if (el.isContentEditable) return "contenteditable";
    return null;
  }

  // Outermost element of a contenteditable region (the editing host).
  function editingHost(el) {
    let host = el;
    while (host.parentElement && host.parentElement.isContentEditable) host = host.parentElement;
    return host;
  }

  // document.activeElement, descending into open shadow roots.
  function deepActiveElement(doc) {
    let a = (doc || win.document).activeElement;
    while (a && a.shadowRoot && a.shadowRoot.activeElement) a = a.shadowRoot.activeElement;
    return a;
  }

  // ---- helpers --------------------------------------------------------------------------------
  const norm = (s) => String(s).replace(/ /g, " ");
  const count = (hay, needle) => (needle ? hay.split(needle).length - 1 : 0);
  const settle = () => new Promise((r) => setTimeout(r, SETTLE_MS));
  const winOf = (el) => (el.ownerDocument && el.ownerDocument.defaultView) || win;

  function normalizeText(text, kind) {
    if (kind === "textarea" || kind === "contenteditable") return text.replace(/\r\n?/g, "\n");
    // single-line: any run of newlines (with surrounding blanks) becomes one space
    return text.replace(/[ \t]*(?:\r\n|\r|\n)+[ \t]*/g, " ");
  }

  function setNative(el, value) {
    const w = winOf(el);
    const proto = el.tagName === "TEXTAREA" ? w.HTMLTextAreaElement.prototype : w.HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
  }

  function focusEl(el) {
    if (deepActiveElement(el.ownerDocument) !== el) {
      try { el.focus({ preventScroll: true }); } catch (e) { /* ignore */ }
    }
  }

  function selectionFor(host) {
    const root = host.getRootNode && host.getRootNode();
    return (root && typeof root.getSelection === "function" && root.getSelection()) || winOf(host).getSelection();
  }

  // Selection range inside the editing host; the caret goes to the end if the selection is elsewhere.
  function ensureRange(host) {
    const sel = selectionFor(host);
    if (sel.rangeCount) {
      const r = sel.getRangeAt(0);
      if (host.contains(r.startContainer) && host.contains(r.endContainer)) return r;
    }
    const r = host.ownerDocument.createRange();
    r.selectNodeContents(host);
    r.collapse(false);
    sel.removeAllRanges();
    sel.addRange(r);
    return r;
  }

  // Focus the editing host. If it had to be focused first, the browser puts the caret at the start; the
  // user's text is usually at the end of a chat box, so move it there. Otherwise keep the user's caret.
  function focusAndRange(host) {
    const wasActive = deepActiveElement(host.ownerDocument) === host;
    focusEl(host);
    if (!wasActive) {
      const sel = selectionFor(host);
      const r = host.ownerDocument.createRange();
      r.selectNodeContents(host);
      r.collapse(false);
      sel.removeAllRanges();
      sel.addRange(r);
      return r;
    }
    return ensureRange(host);
  }

  function makePaste(el, text) {
    const w = winOf(el);
    const dt = new w.DataTransfer();
    dt.setData("text/plain", text);
    return new w.ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true, composed: true });
  }

  // ---- snapshots and verification ---------------------------------------------------------------
  function snapshot(el, kind) {
    if (kind === "contenteditable") {
      const host = editingHost(el);
      const sel = selectionFor(host);
      const inside = sel.rangeCount && host.contains(sel.getRangeAt(0).startContainer);
      return { text: norm(host.textContent || ""), range: inside ? sel.getRangeAt(0).cloneRange() : null };
    }
    return { value: el.value, s: el.selectionStart, e: el.selectionEnd };
  }

  function restore(el, kind, snap) {
    if (kind === "contenteditable") {
      const host = editingHost(el);
      if (snap.range) {
        const sel = selectionFor(host);
        sel.removeAllRanges();
        try { sel.addRange(snap.range); } catch (e) { /* range detached: ensureRange will recover */ }
      }
      return;
    }
    if (el.value !== snap.value) setNative(el, snap.value);
    try { el.setSelectionRange(snap.s, snap.e); } catch (e) { /* ignore */ }
  }

  function verify(el, kind, text, snap) {
    if (kind === "contenteditable") {
      const after = norm(editingHost(el).textContent || "");
      const need = new Map();
      for (const piece of norm(text).split("\n")) if (piece) need.set(piece, (need.get(piece) || 0) + 1);
      if (!need.size) return true;
      for (const [piece, n] of need) {
        if (count(after, piece) - count(snap.text, piece) < n) return false;
      }
      return true;
    }
    const v = el.value;
    return v.slice(snap.s, snap.s + text.length) === text || count(v, text) > count(snap.value, text);
  }

  // ---- insertion methods (return false when they know they cannot have worked) ----------------------
  const FIELD = {
    "input-event"(el, text, snap) {
      const w = winOf(el);
      focusEl(el);
      const before = new w.InputEvent("beforeinput", { inputType: "insertText", data: text, bubbles: true, cancelable: true, composed: true });
      if (!el.dispatchEvent(before)) return false; // the page refused the edit
      setNative(el, snap.value.slice(0, snap.s) + text + snap.value.slice(snap.e));
      const caret = snap.s + text.length;
      el.setSelectionRange(caret, caret);
      el.dispatchEvent(new w.InputEvent("input", { inputType: "insertText", data: text, bubbles: true, composed: true }));
      return true;
    },
    "exec-command"(el, text, snap) {
      focusEl(el);
      el.setSelectionRange(snap.s, snap.e);
      return el.ownerDocument.execCommand("insertText", false, text);
    },
    "paste-event"(el, text, snap) {
      focusEl(el);
      el.setSelectionRange(snap.s, snap.e);
      el.dispatchEvent(makePaste(el, text));
      return true;
    },
    "value-setter"(el, text, snap) {
      const w = winOf(el);
      el.value = snap.value.slice(0, snap.s) + text + snap.value.slice(snap.e); // instance setter, as page code sees it
      const caret = snap.s + text.length;
      try { el.setSelectionRange(caret, caret); } catch (e) { /* ignore */ }
      el.dispatchEvent(new w.Event("input", { bubbles: true }));
      return true;
    },
  };

  const EDITABLE = {
    "input-event"(host, text) {
      const w = winOf(host);
      focusAndRange(host);
      const lines = text.split("\n");
      for (let i = 0; i < lines.length; i++) {
        if (lines[i]) {
          const ev = new w.InputEvent("beforeinput", { inputType: "insertText", data: lines[i], bubbles: true, cancelable: true, composed: true });
          if (host.dispatchEvent(ev)) return false; // not handled by page code: nothing was changed
        }
        if (i < lines.length - 1) {
          const ev = new w.InputEvent("beforeinput", { inputType: "insertLineBreak", bubbles: true, cancelable: true, composed: true });
          if (host.dispatchEvent(ev)) return false;
        }
      }
      return true;
    },
    "exec-command"(host, text) {
      const doc = host.ownerDocument;
      focusAndRange(host);
      const lines = text.split("\n");
      for (let i = 0; i < lines.length; i++) {
        if (lines[i] && !doc.execCommand("insertText", false, lines[i])) return false;
        if (i < lines.length - 1 && !doc.execCommand("insertLineBreak")) {
          if (!doc.execCommand("insertHTML", false, "<br>")) return false;
        }
      }
      return true;
    },
    "paste-event"(host, text) {
      focusAndRange(host);
      host.dispatchEvent(makePaste(host, text));
      return true;
    },
    "value-setter"(host, text) {
      const w = winOf(host);
      const doc = host.ownerDocument;
      const range = focusAndRange(host);
      range.deleteContents();
      const frag = doc.createDocumentFragment();
      const lines = text.split("\n");
      lines.forEach((line, i) => {
        if (line) frag.appendChild(doc.createTextNode(line));
        if (i < lines.length - 1) frag.appendChild(doc.createElement("br"));
      });
      const last = frag.lastChild;
      range.insertNode(frag);
      if (last) {
        const after = doc.createRange();
        after.setStartAfter(last);
        after.collapse(true);
        const sel = selectionFor(host);
        sel.removeAllRanges();
        sel.addRange(after);
      }
      host.dispatchEvent(new w.InputEvent("input", { inputType: "insertText", data: text, bubbles: true, composed: true }));
      return true;
    },
  };

  // ---- submit (opt-in) -------------------------------------------------------------------------------------
  const KEY_WAIT_MS = 150;          // how long the page gets to clear the field after Enter
  const KEY_HANDLED_WAIT_MS = 700;  // ... when the page called preventDefault on Enter (it is handling it)
  const CLICK_WAIT_MS = 400;        // how long after clicking / requestSubmit
  const ENABLE_WAIT_MS = 300;       // a found send control may still be disabled for a moment
  const SEND_LABEL = /(?:^|[^a-z])(?:send|senden|envoyer|enviar|invia|gönder|отправ)/i;
  const MAX_UP = 5;                 // ancestors searched for a send control
  let submitting = false;           // one submit at a time: a message is never sent twice

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function waitUntil(fn, ms) {
    const end = Date.now() + ms;
    for (;;) {
      if (fn()) return true;
      if (Date.now() >= end) return false;
      await sleep(25);
    }
  }

  const fieldText = (el, kind) => (kind === "contenteditable" ? norm(editingHost(el).textContent || "") : String(el.value));

  // Dispatch keydown / keypress / keyup for a plain Enter on el. True if the page called preventDefault.
  function pressEnter(el) {
    const w = winOf(el);
    let handled = false;
    for (const type of ["keydown", "keypress", "keyup"]) {
      const ev = new w.KeyboardEvent(type, {
        key: "Enter", code: "Enter", keyCode: 13, which: 13, charCode: type === "keypress" ? 13 : 0,
        bubbles: true, cancelable: true, composed: true,
      });
      for (const prop of ["keyCode", "which"]) {
        if (ev[prop] !== 13) { try { Object.defineProperty(ev, prop, { get: () => 13 }); } catch (e) { /* ignore */ } }
      }
      if (!el.dispatchEvent(ev)) handled = true;
    }
    return handled;
  }

  function isUsable(b, field) {
    if (b === field || field.contains(b) || b.contains(field)) return false;
    if (b.disabled || b.getAttribute("aria-disabled") === "true") return false;
    return b.getClientRects().length > 0;
  }
  const isDisabled = (b) => !!(b.disabled || b.getAttribute("aria-disabled") === "true");

  // The nearest send control around the field, or null. Per container (field's parent, then outwards, at most
  // MAX_UP levels, stopping after the enclosing <form>): first a button/[role=button] whose aria-label, title or
  // short text says "send", then a button/input of type submit.
  function findSendControl(field, { includeDisabled }) {
    let box = field.parentElement;
    for (let i = 0; i < MAX_UP && box && box !== field.ownerDocument.documentElement; i++) {
      const cands = Array.from(box.querySelectorAll('button, [role="button"], input[type="submit"]'));
      const ok = (b) => (includeDisabled ? b !== field && !field.contains(b) && !b.contains(field) && b.getClientRects().length > 0
                                         : isUsable(b, field));
      const labelled = cands.find((b) => ok(b) && b.tagName !== "INPUT" && SEND_LABEL.test(
        [b.getAttribute("aria-label"), b.getAttribute("title"), (b.textContent || "").trim().length <= 20 ? b.textContent : ""]
          .filter(Boolean).join(" ")));
      if (labelled) return labelled;
      const submit = cands.find((b) => ok(b) && (b.type || "").toLowerCase() === "submit");
      if (submit) return submit;
      if (box.tagName === "FORM") break;
      box = box.parentElement;
    }
    return null;
  }

  // The control for a site preset's send-button selectors (tried before the generic search), or null. Same usability
  // rules as the generic search; invalid selectors are skipped.
  function findPresetControl(field, selectors, { includeDisabled }) {
    for (const sel of selectors || []) {
      let list;
      try { list = field.ownerDocument.querySelectorAll(sel); } catch (e) { continue; }
      for (const b of list) {
        if (b === field || field.contains(b) || b.contains(field) || b.getClientRects().length === 0) continue;
        if (includeDisabled || !isDisabled(b)) return b;
      }
    }
    return null;
  }

  const findControl = (field, selectors, o) => findPresetControl(field, selectors, o) || findSendControl(field, o);

  // Press Send for an already verified insertion. Resolves true only if the inserted text left the field.
  async function submitMessage(el, kind, body, sendSelectors) {
    if (submitting) return false;
    submitting = true;
    try {
      const needle = norm(body).split("\n").reduce((a, b) => (b.length > a.length ? b : a), "");
      if (!needle) return false;
      const before = count(fieldText(el, kind), needle);
      if (before === 0) return false;
      const cleared = () => !el.isConnected || count(fieldText(el, kind), needle) < before;

      focusEl(el);
      const handled = pressEnter(el);                                   // (a) Enter, full key sequence
      if (await waitUntil(cleared, handled ? KEY_HANDLED_WAIT_MS : KEY_WAIT_MS)) return true;

      let ctl = findControl(el, sendSelectors, { includeDisabled: false }); // (b) click the send control (preset's first)
      if (!ctl && findControl(el, sendSelectors, { includeDisabled: true })) {
        await waitUntil(() => { ctl = findControl(el, sendSelectors, { includeDisabled: false }); return !!ctl; }, ENABLE_WAIT_MS);
      }
      if (ctl && !isDisabled(ctl)) {
        ctl.click();
        return await waitUntil(cleared, CLICK_WAIT_MS);
      }
      const form = kind === "input" && el.form;                         // last resort for a single-line input
      if (form && typeof form.requestSubmit === "function") {
        try { form.requestSubmit(); } catch (e) { return false; }
        return await waitUntil(cleared, CLICK_WAIT_MS);
      }
      return false;
    } finally {
      submitting = false;
    }
  }

  const fail = (error, method) => ({ ok: false, method: method || "none", verified: false, error });

  /* insert(text, opts): opts.target (Element, default the focused editable), opts.allowPassword (bool),
   * opts.methods (array subset/order of METHODS, for tests), opts.submit (bool, default false: press Send after a
   * verified insertion), opts.sendSelectors (array of CSS selectors of a site preset's send button, tried before the
   * generic search). Resolves {ok, method, verified, error?}, plus `submitted` only when opts.submit is true. */
  async function insert(text, opts) {
    opts = opts || {};
    if (typeof text !== "string") return fail("bad_text");
    let el = opts.target || deepActiveElement();
    let kind = classify(el);
    if (!kind) return fail("no_target");
    if (kind === "password" && !opts.allowPassword) return fail("password_not_allowed");
    if (kind === "contenteditable") el = editingHost(el);
    const body = normalizeText(text, kind);
    const wantSubmit = opts.submit === true;
    if (!body) return wantSubmit ? { ok: true, method: "none", verified: true, submitted: false } : { ok: true, method: "none", verified: true };

    const order = (opts.methods || METHODS).filter((m) => METHODS.includes(m));
    const impl = kind === "contenteditable" ? EDITABLE : FIELD;
    for (const method of order) {
      const snap = snapshot(el, kind);
      try {
        restore(el, kind, snap);
        impl[method](el, body, snap, kind);
      } catch (e) {
        /* this method is unusable here: fall through to verification (which will fail) */
      }
      await settle();
      if (verify(el, kind, body, snap)) {
        const res = { ok: true, method, verified: true };
        if (wantSubmit) {
          // only after verification, never in a password field, never for blank text
          res.submitted = kind !== "password" && body.trim() !== "" ? await submitMessage(el, kind, body, opts.sendSelectors) : false;
        }
        return res;
      }
      try { restore(el, kind, snap); } catch (e) { /* ignore */ }
    }
    return fail("not_verified");
  }

  return { insert, classify, editingHost, deepActiveElement, METHODS, version: 1 };
});
