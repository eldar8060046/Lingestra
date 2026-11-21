/* Lingestra content script. Does nothing on a site until the user enables its origin in the popup
 * (chrome.storage.local.enabledOrigins). While disabled the only thing alive is a storage watcher. */
(function () {
  "use strict";
  const api = globalThis.browser ?? globalThis.chrome;
  const I = window.__lingestraInsert;
  const T = window.__lingestraTarget;
  if (!api || !I || !T || window.__lingestraContentLoaded) return;
  window.__lingestraContentLoaded = true;

  const origin = location.origin; // "null" for opaque origins: never enabled
  let enabled = false;
  let passwordAllowed = false;

  function report(found) {
    if (!found) return;
    T.remember(found.el);
    try {
      const p = api.runtime.sendMessage({ type: "lingestra:focus", kind: found.kind, origin });
      if (p && p.catch) p.catch(() => {});
    } catch (e) { /* extension reloaded: ignore */ }
  }

  // T.fromEvent returns null for focus inside the mini dashboard, so clicking its buttons never changes the target.
  function onFocusIn(ev) { report(T.fromEvent(ev)); }

  function onPageHide() {
    try {
      const p = api.runtime.sendMessage({ type: "lingestra:gone" });
      if (p && p.catch) p.catch(() => {});
    } catch (e) { /* ignore */ }
  }

  function onMessage(msg, sender, sendResponse) {
    if (!msg || msg.type !== "lingestra:insert" || typeof msg.text !== "string") return;
    const found = T.current();
    if (!found) {
      sendResponse({ ok: false, method: "none", verified: false, error: "no_target" });
      return;
    }
    // submit only on the user's explicit opt-in (msg.submit === true); this script is alive only on an enabled site
    I.insert(msg.text, { target: found.el, allowPassword: passwordAllowed, submit: enabled && msg.submit === true }).then(
      (res) => sendResponse(res),
      () => sendResponse({ ok: false, method: "none", verified: false, error: "insert_failed" })
    );
    return true; // async response
  }

  function enable() {
    if (enabled) return;
    enabled = true;
    document.addEventListener("focusin", onFocusIn, true);
    window.addEventListener("pagehide", onPageHide);
    api.runtime.onMessage.addListener(onMessage);
    report(T.fromNode(I.deepActiveElement(document))); // a field may already be focused
  }

  function disable() {
    if (!enabled) return;
    enabled = false;
    document.removeEventListener("focusin", onFocusIn, true);
    window.removeEventListener("pagehide", onPageHide);
    api.runtime.onMessage.removeListener(onMessage);
    T.forget();
  }

  function apply(items) {
    passwordAllowed = !!(items.passwordOrigins && items.passwordOrigins[origin]);
    if (origin !== "null" && items.enabledOrigins && items.enabledOrigins[origin]) enable();
    else disable();
  }

  const load = () => api.storage.local.get(["enabledOrigins", "passwordOrigins"]).then(apply, () => {});
  api.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && (changes.enabledOrigins || changes.passwordOrigins)) load();
  });
  load();
})();
