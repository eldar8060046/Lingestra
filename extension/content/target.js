/* Lingestra TargetResolver: decides which element is the "target" (the editable field the user last
 * focused). Needs content/insert.js (classify / editingHost) loaded first. Frame ids are added by the
 * background script from the message sender, so iframes need no extra work here. */
(function () {
  "use strict";
  const I = window.__lingestraInsert;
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

  window.__lingestraTarget = { fromNode, fromEvent, remember, forget, current };
})();
