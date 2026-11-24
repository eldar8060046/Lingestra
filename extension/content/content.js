/* Lingestra content script. Does nothing on a site until the user enables its origin in the popup
 * (chrome.storage.local.enabledOrigins). While disabled the only thing alive is a storage watcher.
 * Target = pinned box > preset chat box > last focused field (target.js resolves, docs/extension_protocol.md "Phase 4"). */
(function () {
  "use strict";
  const api = globalThis.browser ?? globalThis.chrome;
  const I = window.__lingestraInsert;
  const T = window.__lingestraTarget;
  const P = window.__lingestraPresets;
  if (!api || !I || !T || window.__lingestraContentLoaded) return;
  window.__lingestraContentLoaded = true;

  const origin = location.origin; // "null" for opaque origins: never enabled
  let enabled = false;
  let passwordAllowed = false;
  let pinned = null;          // stored selector of this origin's pinned box (pinnedBoxes[origin])
  let presetOn = true;        // per-origin preset switch (presetOff[origin] absent)
  let reportedKey = null;     // what this frame last told the background (null: nothing / cleared)
  let watcher = null, watchTimer = 0;
  const WATCH_MS = 500;       // a page that changes a lot is re-checked at most this often

  const presetHere = () => (P ? P.forHost(location.hostname) : null);
  const resolveOpts = () => ({ pinned, presetOn });

  function send(msg) {
    try {
      const p = api.runtime.sendMessage(msg);
      if (p && p.catch) p.catch(() => {});
    } catch (e) { /* extension reloaded: ignore */ }
  }

  // Tell the background where the next insert would go (the priority target of this frame).
  function reportTarget(found) {
    reportedKey = [found.kind, found.via, found.preset || ""].join("|");
    send({ type: "lingestra:focus", kind: found.kind, origin, via: found.via, ...(found.preset ? { preset: found.preset } : {}) });
  }

  // Re-resolve after the pin, the preset switch or the page changed. Reports only a change; a frame that reported a
  // target that is gone now says so. A hidden tab never takes the target over unless it is a plain focused field.
  function sync() {
    if (!enabled) return;
    const found = T.resolve(resolveOpts());
    if (found) {
      if (document.visibilityState !== "visible" && found.via !== "focus") return;
      const key = [found.kind, found.via, found.preset || ""].join("|");
      if (key !== reportedKey) reportTarget(found);
    } else if (reportedKey !== null) {
      reportedKey = null;
      send({ type: "lingestra:gone" });
    }
  }

  // A pinned box or a preset can appear later (chat panel opened): watch the page, but only where one could match.
  function watchPage() {
    const want = enabled && (pinned || (presetOn && presetHere()));
    if (!want) {
      if (watcher) { watcher.disconnect(); watcher = null; }
      clearTimeout(watchTimer);
      watchTimer = 0;
      return;
    }
    if (watcher || !document.documentElement) return;
    watcher = new MutationObserver(() => {
      if (!watchTimer) watchTimer = setTimeout(() => { watchTimer = 0; sync(); }, WATCH_MS);
    });
    watcher.observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ["hidden", "style", "class"] });
  }

  // T.fromEvent returns null for focus inside the mini dashboard, so clicking its buttons never changes the target.
  function onFocusIn(ev) {
    const found = T.fromEvent(ev);
    if (!found) return;
    T.remember(found.el);
    const top = T.resolve(resolveOpts()); // a pin or preset outranks the field that was just focused
    if (top) reportTarget(top);
  }

  // Coming back to a tab with a pin or a preset makes its box the target again; plain tabs behave as before.
  function onVisibility() {
    if (document.visibilityState === "visible" && (pinned || (presetOn && presetHere()))) reportedKey = null;
    sync();
  }

  function onPageHide() {
    try {
      const p = api.runtime.sendMessage({ type: "lingestra:gone" });
      if (p && p.catch) p.catch(() => {});
    } catch (e) { /* ignore */ }
  }

  function onMessage(msg, sender, sendResponse) {
    if (!msg || msg.type !== "lingestra:insert" || typeof msg.text !== "string") return;
    const found = T.resolve(resolveOpts());
    if (!found) {
      sendResponse({ ok: false, method: "none", verified: false, error: "no_target" });
      return;
    }
    // submit only on the user's explicit opt-in (msg.submit === true); this script is alive only on an enabled site
    // the preset's send button is only meant for its own chat box (preset or pinned), never for some other focused field
    const preset = presetOn && found.via !== "focus" ? presetHere() : null;
    I.insert(msg.text, {
      target: found.el, allowPassword: passwordAllowed, submit: enabled && msg.submit === true,
      ...(preset ? { sendSelectors: preset.send } : {}),
    }).then(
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
    const active = T.fromNode(I.deepActiveElement(document)); // a field may already be focused
    if (active) T.remember(active.el);
    sync();
    watchPage();
    document.addEventListener("visibilitychange", onVisibility);
  }

  function disable() {
    if (!enabled) return;
    enabled = false;
    document.removeEventListener("focusin", onFocusIn, true);
    window.removeEventListener("pagehide", onPageHide);
    document.removeEventListener("visibilitychange", onVisibility);
    api.runtime.onMessage.removeListener(onMessage);
    T.forget();
    reportedKey = null;
    watchPage();
  }

  function apply(items) {
    passwordAllowed = !!(items.passwordOrigins && items.passwordOrigins[origin]);
    const pin = items.pinnedBoxes && items.pinnedBoxes[origin];
    pinned = typeof pin === "string" && pin ? pin : null;
    presetOn = !(items.presetOff && items.presetOff[origin]);
    if (origin !== "null" && items.enabledOrigins && items.enabledOrigins[origin]) {
      if (enabled) { sync(); watchPage(); } // the pin or the preset switch changed: where would an insert go now?
      else enable();
    } else disable();
  }

  const KEYS = ["enabledOrigins", "passwordOrigins", "pinnedBoxes", "presetOff"];
  const load = () => api.storage.local.get(KEYS).then(apply, () => {});
  api.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && KEYS.some((k) => changes[k])) load();
  });
  load();
})();
