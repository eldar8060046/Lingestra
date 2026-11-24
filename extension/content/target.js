/* Lingestra TargetResolver: decides which element is the "target": the pinned box, else the preset chat box of a
 * known site, else the editable field the user last focused (docs/extension_protocol.md, "Phase 4 additions").
 * Needs content/insert.js (classify / editingHost) loaded first and content/presets.js. Frame ids are added by the
 * background script from the message sender, so iframes need no extra work here. */
(function () {
  "use strict";
  const I = window.__lingestraInsert;
  const P = window.__lingestraPresets;
  let last = null;

  // Editable element for a node: the node itself, its contenteditable host, or the editable inside a
  // role=textbox wrapper.
  function fromNode(node) {
    if (!node || node.nodeType !== 1) return null;
    let kind = I.classify(node);
    if (kind) return { el: kind === "contenteditable" ? I.editingHost(node) : node, kind };
    const box = node.closest && node.closest('[role="textbox"]');
    if (box) {
      kind = I.classify(box);
      if (kind) return { el: kind === "contenteditable" ? I.editingHost(box) : box, kind };
      const inner = box.querySelector('input, textarea, [contenteditable]:not([contenteditable="false"])');
      kind = I.classify(inner);
      if (kind) return { el: kind === "contenteditable" ? I.editingHost(inner) : inner, kind };
    }
    return null;
  }

  // The innermost target of an event, looking through open shadow roots. Focus that lands inside Lingestra's own
  // mini dashboard (content/panel.js, host in window.__lingestraPanelHost) is never a target.
  function fromEvent(ev) {
    const path = typeof ev.composedPath === "function" ? ev.composedPath() : [];
    const panel = window.__lingestraPanelHost;
    if (panel && (ev.target === panel || path.includes(panel))) return null;
    return fromNode(path[0] || ev.target);
  }

  function remember(el) { last = el; }
  function forget() { last = null; }

  // Last focused editable of this frame (if still on the page), else whatever is focused right now.
  function current() {
    if (last && last.isConnected) {
      const kind = I.classify(last);
      if (kind) return { el: last, kind };
    }
    last = null;
    return fromNode(I.deepActiveElement(document));
  }

  // ---- pinned box: a robust selector per origin (never page text) ------------------------------------------------
  const MAX_SELECTOR = 500;
  const DATA_ATTRS = ["data-testid", "data-tid", "data-test", "data-test-id", "data-qa", "data-cy", "data-automation-id", "data-id", "data-name"];
  const esc = (s) => (window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/[^\w-]/g, "\\$&"));
  const q = (v) => '"' + String(v).replace(/["\\]/g, "\\$&") + '"';
  const looksGenerated = (v) => v.length > 60 || /\d{4,}/.test(v) || /[0-9a-f]{8,}/i.test(v) || /^:.*:$/.test(v);

  // True if sel matches exactly one element of doc (and, when el is given, that one is el).
  function matchesOnly(doc, sel, el) {
    try { const all = doc.querySelectorAll(sel); return all.length === 1 && (!el || all[0] === el); } catch (e) { return false; }
  }

  // Selector candidates for el, best first: id, data-* attributes, aria-label / name / role, then a structural path.
  function selectorFor(el) {
    if (!el || el.nodeType !== 1 || !el.isConnected) return null;
    const doc = el.ownerDocument;
    if (el.getRootNode() !== doc) return null; // inside a shadow root: a document selector cannot reach it
    const tag = el.tagName.toLowerCase();
    const ok = (sel) => sel.length <= MAX_SELECTOR && matchesOnly(doc, sel, el);
    const id = el.getAttribute("id");
    if (id && !looksGenerated(id) && ok(tag + "#" + esc(id))) return tag + "#" + esc(id);
    const attrs = [];
    for (const name of DATA_ATTRS) { const v = el.getAttribute(name); if (v && !looksGenerated(v)) attrs.push([name, v]); }
    for (const a of el.attributes) {
      if (a.name.startsWith("data-") && !DATA_ATTRS.includes(a.name) && a.value && !looksGenerated(a.value)) attrs.push([a.name, a.value]);
    }
    for (const name of ["aria-label", "name", "role"]) { const v = el.getAttribute(name); if (v && !looksGenerated(v)) attrs.push([name, v]); }
    const one = (a) => "[" + a[0] + "=" + q(a[1]) + "]";
    for (const a of attrs) if (ok(tag + one(a))) return tag + one(a);
    for (let i = 0; i < attrs.length; i++) {
      for (let j = i + 1; j < attrs.length; j++) if (ok(tag + one(attrs[i]) + one(attrs[j]))) return tag + one(attrs[i]) + one(attrs[j]);
    }
    // last resort: structural path up to the nearest ancestor with a usable id (or <body>)
    const parts = [];
    for (let n = el; n && n.nodeType === 1 && n !== doc.documentElement; n = n.parentElement) {
      const nid = n.getAttribute("id");
      if (n !== el && nid && !looksGenerated(nid) && matchesOnly(doc, "#" + esc(nid))) { parts.unshift("#" + esc(nid)); break; }
      if (n === doc.body) { parts.unshift("body"); break; }
      const t = n.tagName.toLowerCase();
      const same = n.parentElement ? Array.from(n.parentElement.children).filter((c) => c.tagName === n.tagName) : [n];
      parts.unshift(same.length > 1 ? t + ":nth-of-type(" + (same.indexOf(n) + 1) + ")" : t);
    }
    const path = parts.join(" > ");
    return ok(path) ? path : null;
  }

  // The pinned element for a stored selector, as { el, kind }, or null (invalid selector, not on the page, not editable).
  // Only the top frame looks: the selector was built from its document.
  function queryPinned(sel) {
    if (typeof sel !== "string" || !sel || window !== window.top) return null;
    let el;
    try { el = document.querySelector(sel); } catch (e) { return null; }
    const kind = I.classify(el);
    return kind ? { el: kind === "contenteditable" ? I.editingHost(el) : el, kind } : null;
  }

  // Priority resolution (protocol "Target priority"). opts: { pinned: stored selector|null, presetOn: bool (default true) }.
  // -> { el, kind, via: "pinned"|"preset"|"focus", preset?: display name } or null.
  function resolve(opts) {
    opts = opts || {};
    const pin = queryPinned(opts.pinned);
    if (pin) return { ...pin, via: "pinned" };
    const preset = opts.presetOn === false || !P ? null : P.forHost(location.hostname);
    const box = preset ? P.findChatBox(preset, document, I.classify) : null;
    if (box) { const kind = I.classify(box); return { el: kind === "contenteditable" ? I.editingHost(box) : box, kind, via: "preset", preset: preset.name }; }
    const cur = current();
    return cur ? { ...cur, via: "focus" } : null;
  }

  window.__lingestraTarget = { fromNode, fromEvent, remember, forget, current, selectorFor, queryPinned, resolve };
})();
