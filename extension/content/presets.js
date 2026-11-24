/* Lingestra site presets: a built-in table of known web-call sites with the CSS selectors of their chat box and
 * send button (docs/extension_protocol.md, "Phase 4 additions"). Pure data plus small lookups, no side effects.
 * Loaded by the content scripts and by the popup (to show the preset switch only where a preset exists).
 *
 * UNVERIFIED: these selectors are best-effort, written from knowledge of the sites' current pages. They could not be
 * tested against the live sites (Meet, Teams and Zoom change their markup often). Attribute selectors are preferred
 * over generated class names. A preset that does not match simply falls through to the last focused field, so a wrong
 * selector never breaks anything; it is only a missed convenience. Update the lists below when a site changes. */
(function (root, factory) {
  const api = factory(root);
  try { root.__lingestraPresets = api; } catch (e) { /* frozen global: ignore */ }
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function (win) {
  "use strict";

  // hosts: "name" matches exactly that host, "*.name" matches its subdomains (not the bare name).
  const PRESETS = [
    {
      id: "meet",
      name: "Google Meet",
      hosts: ["meet.google.com"],
      input: [
        'textarea[aria-label="Send a message"]',
        'textarea[aria-label^="Send a message" i]',
        'textarea[name="chatTextInput"]',
        'textarea[aria-label*="message" i]',
      ],
      send: [
        'button[aria-label="Send a message"]',
        'button[aria-label^="Send" i]',
        'button[jsname="SoqoBf"]',
      ],
    },
    {
      id: "teams",
      name: "Microsoft Teams",
      hosts: ["teams.microsoft.com", "teams.live.com", "*.teams.microsoft.com"],
      input: [
        '[data-tid="ckeditor"][contenteditable="true"]',
        '[data-tid="ckeditor-replyConversation"][contenteditable="true"]',
        'div[role="textbox"][contenteditable="true"][aria-label*="message" i]',
        'div[role="textbox"][contenteditable="true"][data-tid*="message" i]',
      ],
      send: [
        'button[data-tid="newMessageCommands-send"]',
        'button[data-tid*="send" i]',
        'button[aria-label^="Send" i]',
        'button[name="send"]',
      ],
    },
    {
      id: "zoom",
      name: "Zoom",
      hosts: ["*.zoom.us"],
      input: [
        'textarea[aria-label*="message" i]',
        'div[role="textbox"][contenteditable="true"][aria-label*="message" i]',
        'div[role="textbox"][contenteditable="true"][aria-label*="chat" i]',
        'textarea[placeholder*="Type message" i]',
        'textarea[class*="chat" i]',
      ],
      send: [
        'button[aria-label^="Send" i]',
        'button[aria-label*="send message" i]',
        'button[class*="chat" i][class*="send" i]',
      ],
    },
  ];

  function hostMatches(pattern, host) {
    host = String(host || "").toLowerCase();
    if (pattern.startsWith("*.")) return host.endsWith(pattern.slice(1)) && host.length > pattern.length - 1;
    return host === pattern;
  }

  // The preset for a hostname (location.hostname), or null.
  function forHost(host) {
    for (const p of PRESETS) if (p.hosts.some((pat) => hostMatches(pat, host))) return p;
    return null;
  }

  function visible(el) {
    if (!el || !el.isConnected || el.getClientRects().length === 0) return false;
    const w = (el.ownerDocument && el.ownerDocument.defaultView) || win;
    const cs = w.getComputedStyle(el);
    return cs.visibility !== "hidden" && cs.display !== "none";
  }

  // First element, in selector order, that matches `selectors`, is visible and is an editable field according to
  // `classify` (the insertion engine's classify). Invalid selectors are skipped. Returns the element or null.
  function findChatBox(preset, doc, classify) {
    if (!preset) return null;
    for (const sel of preset.input) {
      let list;
      try { list = doc.querySelectorAll(sel); } catch (e) { continue; }
      for (const el of list) if (visible(el) && classify(el) && classify(el) !== "password") return el;
    }
    return null;
  }

  return { PRESETS, forHost, findChatBox, visible, version: 1 };
});
