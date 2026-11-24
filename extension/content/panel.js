/* Lingestra mini dashboard (content script, TOP frame only). An always-on-top, draggable panel in a closed shadow
 * root with the controls of the desktop app and an optional camera preview, so the app can stay in the background
 * during a web call. It exists only on a site the user enabled, only while the extension is paired and only until
 * the user hides it for that site; otherwise the only thing alive is a storage watcher.
 * It never presses Enter or sends a chat message: it only forwards the app's existing cmd/set messages through the
 * background (docs/extension_protocol.md, "Phase 3 additions"). "Pin a box" (Phase 4) lets the user pick one editable
 * field of the page; its selector is stored per origin (pinnedBoxes) and never leaves the extension. Camera frames are painted, never stored or logged. */
(function () {
  "use strict";
  const api = globalThis.browser ?? globalThis.chrome;
  if (!api || window !== window.top || window.__lingestraPanelLoaded) return;
  if (location.protocol !== "http:" && location.protocol !== "https:") return;
  window.__lingestraPanelLoaded = true;

  const origin = location.origin;
  const PORT_NAME = "lingestra-panel";
  const MARGIN = 16;
  const STATUS_TEXT = { ready: "Ready", listening: "Listening", unsure: "Not sure yet", sending: "Sending" };
  const KIND_TEXT = { input: "a text box", textarea: "a text box", contenteditable: "a chat box", password: "a password box" };
  const PICK_EVENTS = ["pointerdown", "pointerup", "mousedown", "mouseup", "click", "dblclick", "auxclick", "contextmenu", "touchstart", "touchend"];
  const PICK_HELP = "Click the box you want Lingestra to type into. Press Esc to cancel.";
  const POLICY = [["off", "Don't copy"], ["auto", "Copy automatically"], ["manual", "Only when I press Send now"]];
  const DELIVERY = [["clipboard", "Clipboard"], ["browser", "Browser chat box"]];
  const META = [["off", "Off"], ["newline", "On a new line"], ["inline", "On the same line"]];

  let active = false;
  let host = null, root = null, ui = null, port = null, portTimer = null, portDelay = 1000;
  let snap = null;            // last snapshot from the background: { paired, connected, app, target }
  let collapsed = false;
  let pos = null;             // { x, y } of the top-left corner, or null for the default bottom-right
  let userPreview = false;    // the "Show my camera" switch (never remembered across page loads)
  let lastWant = null;
  let observer = null, hostObserver = null, layoutFrame = 0, sugKey = "";
  let canvasW = 0, canvasH = 0;
  // pinned box (Phase 4): the stored selector of this origin, whether password typing is allowed here, the pick mode
  let pinSel = null, passwordOn = false, picking = null, pinMsg = "";
  // browser camera (content/camera.js): the capture controller exists only once the camera is wanted
  let capture = null;
  let camSuppress = false;    // the user turned it off / it failed: stay off until the background drops the ownership
  let pageGone = false;       // between pagehide and a fresh snapshot (bfcache restore)
  let camMsg = "";
  const REFUSED = {
    other_tab: "The camera is already shared from another tab. Turn it off there first.",
    not_allowed: "Turn on 'Let the browser provide the camera' in Lingestra > Settings first.",
    offline: "Not connected to Lingestra.",
  };
  const CAM_ERRORS = {
    NotAllowedError: "The browser did not give this page the camera. Allow the camera for this site in the address bar, then try again.",
    SecurityError: "The browser did not give this page the camera. Allow the camera for this site in the address bar, then try again.",
    NotFoundError: "No camera was found on this computer.",
    NotReadableError: "The camera is in use by another program or could not be started.",
    AbortError: "The camera is in use by another program or could not be started.",
    insecure: "This page is not secure (https), so the browser will not share the camera here.",
    ended: "The camera stopped.",
  };

  // ---- DOM helpers -----------------------------------------------------------------------------------------
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else el.setAttribute(k, v);
    }
    for (const kid of kids) if (kid) el.append(kid);
    return el;
  }

  const CSS = `
    :host { all: initial; }
    * { box-sizing: border-box; }
    .panel { position: fixed; width: 300px; max-width: calc(100vw - 16px); max-height: calc(100vh - 16px); overflow-y: auto;
      background: #0f1419; color: #f5f7fa; font: 16px/1.35 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      border: 2px solid #9fb3c8; border-radius: 12px; box-shadow: 0 6px 24px rgba(0,0,0,.55); padding: 0 0 8px; }
    .head { display: flex; align-items: center; gap: 6px; padding: 6px 8px; position: sticky; top: 0; background: #1b2530;
      border-radius: 10px 10px 0 0; }
    .grip { flex: 1; text-align: left; cursor: grab; touch-action: none; user-select: none; }
    .grip.dragging { cursor: grabbing; }
    .body { padding: 4px 12px 0; }
    p { margin: 4px 0; }
    .small { font-size: 14px; color: #d3dce6; }
    h2 { font-size: 14px; font-weight: 700; margin: 12px 0 4px; color: #ffd23f; text-transform: none; }
    button, select { font: inherit; color: #fff; background: #1f2933; border: 2px solid #9fb3c8; border-radius: 8px;
      min-height: 44px; padding: 6px 10px; cursor: pointer; }
    button:hover, select:hover { background: #2b3a48; }
    button:focus-visible, select:focus-visible { outline: 3px solid #ffd23f; outline-offset: 2px; }
    button[disabled], select[disabled] { opacity: .6; cursor: not-allowed; }
    .icon { min-width: 44px; padding: 4px 8px; font-weight: 700; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0; }
    .row > button { flex: 1 1 40%; }
    .row > button.wide { flex: 1 1 100%; }
    .pinrow { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0; }
    .pinrow > button { flex: 1 1 40%; }
    .more-btn { width: 100%; text-align: left; }
    .primary { background: #ffd23f; color: #111; border-color: #ffd23f; font-weight: 700; }
    .primary:hover { background: #ffe17a; }
    .pick { background: #1d4ed8; border-color: #8fb0ff; font-weight: 700; }
    .pick:hover { background: #2a5fe6; }
    .pickbox { position: fixed; pointer-events: none; border: 3px solid #ffd23f; border-radius: 4px; background: rgba(255,210,63,.18);
      box-shadow: 0 0 0 2px #0f1419; z-index: 1; }
    select { width: 100%; background: #1f2933; }
    label { display: block; font-weight: 600; margin: 8px 0 2px; }
    .dot { display: inline-block; width: 12px; height: 12px; border-radius: 50%; background: #ff6b6b; margin-right: 8px; vertical-align: -1px; }
    .dot.on { background: #3ddc84; }
    .dot.live, .dot.rec { background: #ff4d4d; box-shadow: 0 0 0 3px rgba(255,77,77,.35); }
    .camchip { display: inline-flex; align-items: center; font-size: 13px; font-weight: 700; color: #fff; background: #5c1a1a;
      border: 1px solid #ff6b6b; border-radius: 10px; padding: 2px 8px 2px 6px; white-space: nowrap; }
    .camchip .dot { margin-right: 6px; }
    .cammsg { color: #ffb4b4; }
    .sentence { background: #000; border: 1px solid #5d7185; border-radius: 8px; padding: 8px 10px; min-height: 44px;
      word-break: break-word; font-size: 18px; }
    .sentence.empty { color: #aab8c6; font-size: 16px; }
    .switch, .mswitch { display: flex; align-items: center; gap: 10px; width: 100%; text-align: left; }
    .switch .box, .mswitch .box { flex: none; width: 44px; height: 24px; border-radius: 12px; background: #4b5968; position: relative; border: 2px solid #9fb3c8; }
    .switch .box::after, .mswitch .box::after { content: ""; position: absolute; top: 2px; left: 2px; width: 16px; height: 16px; border-radius: 50%; background: #fff; }
    .switch[aria-checked="true"] .box, .mswitch[aria-checked="true"] .box { background: #1d8f4e; }
    .switch[aria-checked="true"] .box::after, .mswitch[aria-checked="true"] .box::after { left: 22px; }
    canvas.flip { transform: scaleX(-1); }
    canvas { display: block; width: 100%; max-width: 360px; height: auto; border-radius: 8px; background: #000; margin-top: 6px; }
    [hidden] { display: none !important; }
    @media (prefers-reduced-motion: no-preference) { button, select { transition: background-color .12s; } }
    @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; scroll-behavior: auto !important; } }
  `;

  // The host sits directly under <html>, so no page ancestor (transform, overflow, contain) can clip or move it.
  // Inline !important beats any page rule, including a hostile `* { display: none !important }` on body content.
  const HOST_STYLE = [
    ["all", "initial"], ["display", "block"], ["position", "fixed"], ["inset", "0 auto auto 0"], ["width", "0"], ["height", "0"],
    ["margin", "0"], ["padding", "0"], ["border", "0"], ["overflow", "visible"], ["z-index", "2147483647"],
    ["visibility", "visible"], ["opacity", "1"], ["pointer-events", "auto"], ["transform", "none"], ["filter", "none"],
    ["clip-path", "none"], ["mask", "none"], ["contain", "none"], ["isolation", "isolate"],
  ];
  let hostStyleAttr = "";

  function styleHost() {
    for (const [k, v] of HOST_STYLE) host.style.setProperty(k, v, "important");
    host.removeAttribute("hidden");
    hostStyleAttr = host.getAttribute("style");
  }

  function build() {
    host = document.createElement("lingestra-panel");
    styleHost();
    root = host.attachShadow({ mode: "closed" });
    const style = document.createElement("style");
    style.textContent = CSS;

    const grip = h("button", { type: "button", class: "grip", "aria-label": "Lingestra. Drag to move the panel, or use the arrow keys.", text: "Lingestra" });
    const collapse = h("button", { type: "button", class: "icon", "aria-label": "Collapse the Lingestra panel", "aria-expanded": "true", text: "−" });
    const close = h("button", { type: "button", class: "icon", "aria-label": "Hide the Lingestra panel on this site", text: "×" });
    const camChip = h("span", { class: "camchip", role: "status", hidden: "" }, h("span", { class: "dot rec", "aria-hidden": "true" }), h("span", { text: "Camera on" }));
    const head = h("div", { class: "head" }, grip, camChip, collapse, close);

    const dot = h("span", { class: "dot", "aria-hidden": "true" });
    const connText = h("span", { text: "Not connected to Lingestra" });
    const conn = h("p", { class: "conn", role: "status" }, dot, connText);
    const target = h("p", { class: "small target" });
    const offline = h("p", { class: "small offline", text: "Open Lingestra and switch on Browser connection in its Settings." });

    const sentence = h("div", { class: "sentence empty", "aria-label": "Sentence so far", text: "Nothing yet" });
    const appStatus = h("p", { class: "small appstatus" });
    const sugBox = h("div", { class: "sugs", hidden: "" });
    const sugTitle = h("h2", { text: "Which word did you mean?" });
    const sugRow = h("div", { class: "row" });
    const sugAct = h("div", { class: "row" },
      cmdButton("Skip", "skip"), cmdButton("Try again", "retry"));
    sugBox.append(sugTitle, sugRow, sugAct);

    const actions = h("div", { class: "row" },
      cmdButton("Send now", "send_now", "primary wide"), cmdButton("Undo last word", "undo_last_word"), cmdButton("Clear", "clear"));

    const sel = {};
    const selects = [];
    for (const [key, label, opts] of [["send_policy", "Pasting mode", POLICY], ["delivery", "Put the text in", DELIVERY], ["meta_mode", "Extra information", META]]) {
      const id = "lg-" + key;
      const s = h("select", { id });
      for (const [v, t] of opts) s.append(h("option", { value: v, text: t }));
      s.addEventListener("change", () => post({ type: "set", key, value: s.value }));
      sel[key] = s;
      selects.push(h("label", { for: id, text: label }), s);
    }
    const submit = switchButton("Press Send for me after typing");
    submit.addEventListener("click", () => post({ type: "set", key: "submit", value: submit.getAttribute("aria-checked") !== "true" }));
    const submitHint = h("p", { class: "small", text: "Only with Browser chat box. Others in the call see the message at once." });

    const camTitle = h("h2", { text: "Camera" });
    const cam = switchButton("Show my camera");
    cam.addEventListener("click", () => setPreview(!userPreview));
    const camNote = h("p", { class: "small camnote", hidden: "", text: "Turn on 'Allow the browser panel to show my camera' in Lingestra > Settings" });
    const live = h("p", { class: "live", role: "status", hidden: "" }, h("span", { class: "dot live", "aria-hidden": "true" }), h("span", { text: "Camera preview on" }));
    const canvas = h("canvas", { "aria-label": "Your camera preview", hidden: "" });

    // The app's Mirror setting. Its own class (not `.switch`) so the settings switches keep their positions.
    const mirror = switchButton("Mirror my camera (like a mirror)", "mswitch");
    mirror.setAttribute("aria-label", "Mirror my camera (like a mirror)");
    mirror.hidden = true;
    mirror.addEventListener("click", () => post({ type: "set", key: "mirror", value: mirror.getAttribute("aria-checked") !== "true" }));

    const bcam = switchButton("Use the browser's camera for Lingestra");
    bcam.addEventListener("click", onBrowserCameraClick);
    const bcamNote = h("p", { class: "small bcamnote", hidden: "", text: "Turn on 'Let the browser provide the camera' in Lingestra > Settings" });
    const bcamStatus = h("p", { class: "small bcamstatus", role: "status", hidden: "" });
    const camMsgEl = h("p", { class: "small cammsg", role: "alert", hidden: "" });

    const moreBtn = h("button", { type: "button", class: "more-btn", "aria-expanded": "false", text: "Settings and camera \u25be" });
    const more = h("div", { class: "more", hidden: "" },
      ...selects, h("div", { class: "row" }, submit), submitHint, camTitle, cam, camNote, bcam, bcamNote, bcamStatus, camMsgEl);
    moreBtn.addEventListener("click", () => {
      const open = more.hidden;
      more.hidden = !open;
      moreBtn.setAttribute("aria-expanded", open ? "true" : "false");
      moreBtn.textContent = open ? "Settings and camera \u25b4" : "Settings and camera \u25be";
      layoutSoon();
    });

    // Pinned box: always shown (the pick works even while the app is not connected). Own classes, no `.row`/`.switch`.
    const pinText = h("p", { class: "small pinstate" });
    const pinBtn = h("button", { type: "button", class: "pinbtn", text: "Pin a box" });
    const unpinBtn = h("button", { type: "button", class: "unpinbtn", text: "Unpin", hidden: "" });
    const pinNote = h("p", { class: "small pinnote", role: "status", hidden: "" });
    pinBtn.addEventListener("click", () => (picking ? stopPick() : startPick()));
    unpinBtn.addEventListener("click", () => { stopPick(); pinMsg = "Unpinned."; savePref("pinnedBoxes", null); });
    const pin = h("div", { class: "pin" }, pinText, h("div", { class: "pinrow" }, pinBtn, unpinBtn), pinNote);

    const body = h("div", { class: "body" }, conn, target, offline, pin,
      h("div", { class: "ctl" },
        h("h2", { text: "Sentence so far" }), sentence, appStatus, sugBox, actions, live, canvas, mirror,
        h("div", { class: "row" }, moreBtn), more));
    const panel = h("div", { class: "panel", role: "region", "aria-label": "Lingestra mini dashboard" }, head, body);

    // Controls must not take focus away from the chat box the user is typing in (selects need it to open).
    panel.addEventListener("mousedown", (ev) => { if (!(ev.target instanceof Element) || !ev.target.closest("select")) ev.preventDefault(); });
    panel.addEventListener("keydown", (ev) => ev.stopPropagation()); // page shortcuts must not fire while a panel control has focus

    collapse.addEventListener("click", () => setCollapsed(!collapsed, true));
    close.addEventListener("click", hideForSite);
    wireDrag(grip, panel);

    root.append(style, panel);
    ui = { panel, grip, collapse, body, more, moreBtn, dot, connText, target, offline, ctl: body.querySelector(".ctl"), sentence, appStatus, sugBox, sugRow,
      pinText, pinBtn, unpinBtn, pinNote, sel, submit, cam, camNote, live, canvas, mirror, camChip, bcam, bcamNote, bcamStatus, camMsgEl };
    window.__lingestraPanelHost = host; // the target tracker ignores focus that lands inside the panel
    window.__lingestraPanel = { host, root, ui, state: () => ({ active, collapsed, pos, userPreview, snap }), camera: () => (capture ? capture.info() : null) }; // isolated world only
  }

  function cmdButton(text, name, cls) {
    const b = h("button", { type: "button", text, ...(cls ? { class: cls } : {}) });
    b.addEventListener("click", () => post({ type: "cmd", name }));
    return b;
  }

  function switchButton(text, cls = "switch") {
    return h("button", { type: "button", class: cls, role: "switch", "aria-checked": "false" }, h("span", { class: "box", "aria-hidden": "true" }), h("span", { text }));
  }

  // ---- background link ----------------------------------------------------------------------------------------
  function post(msg) { postOk(msg); }

  function postOk(msg) {
    try { if (port) { port.postMessage(msg); return true; } } catch (e) { /* port closing: the reconnect timer handles it */ }
    return false;
  }

  function openPort() {
    clearTimeout(portTimer);
    if (!active || port) return;
    try {
      port = api.runtime.connect({ name: PORT_NAME });
    } catch (e) { return; } // extension was reloaded: this script is orphaned
    const mine = port;
    mine.onMessage.addListener((msg) => {
      if (!msg || mine !== port) return;
      if (msg.type === "snapshot") {
        const prevSource = snap && snap.app ? snap.app.camera_source : null;
        snap = msg; portDelay = 1000;
        if (msg.app && prevSource && msg.app.camera_source !== prevSource) lastWant = null; // the app forgot our preview request
        if (msg.camera_role !== "owner") camSuppress = false;
        render(); syncPreview(); syncCamera();
      }
      else if (msg.type === "frame" && typeof msg.b64 === "string") paint(msg.b64);
      else if (msg.type === "cam_ack") { if (capture) capture.ack(); }
      else if (msg.type === "camera_refused") { showCamMsg(REFUSED[msg.reason] || "The camera could not be shared."); render(); }
    });
    mine.onDisconnect.addListener(() => {
      if (mine !== port) return;
      port = null;
      lastWant = null; // the background lost its record of what this panel wants
      if (capture) capture.stop(); // ... and of the camera owner: never keep a camera open without it
      if (snap) snap = { ...snap, camera_role: "none" };
      if (active) { portTimer = setTimeout(openPort, portDelay); portDelay = Math.min(portDelay * 2, 10000); }
    });
    post({ type: "hello" });
    syncPreview();
  }

  function closePort() {
    clearTimeout(portTimer);
    const p = port;
    port = null;
    if (p) { try { p.disconnect(); } catch (e) { /* ignore */ } }
  }

  // ---- state -> UI ----------------------------------------------------------------------------------------------
  function targetText() {
    const t = snap && snap.target;
    if (!t) return "Click a text box on this page first";
    if (t.via === "pinned") return `Typing into your pinned box on ${location.host}`;
    if (t.via === "preset" && t.preset) return `Typing into the ${t.preset} chat box`;
    return `Typing into ${KIND_TEXT[t.kind] || "a field"} on ${location.host}`;
  }

  function renderPin() {
    if (!ui) return;
    const T = window.__lingestraTarget;
    ui.pinText.textContent = !pinSel ? "No box pinned. Lingestra types into the box you last clicked."
      : T && T.queryPinned(pinSel) ? "A box is pinned on this site." : "A box is pinned on this site, but it is not on this page right now.";
    ui.unpinBtn.hidden = !pinSel;
    ui.pinBtn.textContent = picking ? "Cancel" : "Pin a box";
    ui.pinBtn.setAttribute("aria-pressed", picking ? "true" : "false");
    ui.pinNote.textContent = picking ? (pinMsg || PICK_HELP) : pinMsg;
    ui.pinNote.hidden = !ui.pinNote.textContent;
  }

  function render() {
    if (!ui) return;
    const app = snap && snap.connected ? snap.app : null;
    ui.dot.classList.toggle("on", !!(snap && snap.connected));
    ui.connText.textContent = snap && snap.connected ? "Connected to Lingestra" : "Not connected to Lingestra";
    ui.target.textContent = snap && snap.connected ? targetText() : "";
    ui.target.hidden = !(snap && snap.connected);
    renderPin();
    ui.offline.hidden = !!app;
    ui.ctl.hidden = !app;
    ui.camChip.hidden = !(capture && capture.live());
    if (!app) { if (userPreview) setPreview(false); layoutSoon(); return; }

    const text = typeof app.partial === "string" ? app.partial : "";
    ui.sentence.textContent = text || "Nothing yet";
    ui.sentence.classList.toggle("empty", !text);
    ui.appStatus.textContent = "Lingestra: " + (STATUS_TEXT[app.status] || "Ready");

    const sugs = Array.isArray(app.suggestions) ? app.suggestions.filter((s) => s && typeof s.label === "string") : [];
    const key = JSON.stringify(sugs.map((s) => [s.label, s.confidence]));
    ui.sugBox.hidden = !sugs.length;
    if (key !== sugKey) {
      sugKey = key;
      ui.sugRow.replaceChildren(...sugs.map((s) => {
        const pct = Number.isFinite(s.confidence) ? ` (${Math.round(s.confidence * 100)}%)` : "";
        const b = h("button", { type: "button", class: "pick wide", text: s.label + pct, "aria-label": `Use the word ${s.label}${pct ? ", " + Math.round(s.confidence * 100) + " percent sure" : ""}` });
        b.addEventListener("click", () => post({ type: "cmd", name: "pick", label: s.label }));
        return b;
      }));
    }

    for (const k of ["send_policy", "delivery", "meta_mode"]) {
      const s = ui.sel[k];
      if (root.activeElement !== s && app[k] && s.value !== app[k]) s.value = app[k];
    }
    ui.submit.setAttribute("aria-checked", app.submit === true ? "true" : "false");

    // Browser camera: the switch mirrors state.camera_source; the preview then comes from this tab's own camera.
    const role = snap.camera_role || "none";
    const browser = app.camera_source === "browser";
    const bAllowed = app.browser_camera_allowed === true;
    const bOn = (browser && role !== "other") || role === "owner";
    ui.bcam.setAttribute("aria-checked", bOn ? "true" : "false");
    ui.bcam.disabled = !bAllowed && !bOn;
    ui.bcamNote.hidden = bAllowed || bOn;
    ui.bcamStatus.hidden = !(bOn || (browser && role === "other"));
    ui.bcamStatus.textContent = bOn ? (browser && app.camera_stream === true ? "Browser camera on - Lingestra is using it" : "Waiting for the camera...")
      : "The camera is shared from another tab.";

    const allowed = browser ? role === "owner" : app.preview_allowed === true; // local preview needs no permission from the app
    if (!allowed && userPreview && !browser) setPreview(false); // in browser mode the choice is kept for when the camera is back to local
    ui.cam.disabled = !allowed;
    ui.cam.setAttribute("aria-checked", userPreview ? "true" : "false");
    ui.camNote.hidden = allowed || browser;
    ui.live.hidden = !(app.preview === true) || browser;
    ui.canvas.hidden = !(userPreview && (!browser || role === "owner"));
    // Mirror (the app's setting, state.mirror). Local mode: the app already mirrors the frames it sends, so no flip here.
    // Browser mode: the camera frames are raw (un-mirrored for recognition), so only what is DISPLAYED is flipped.
    ui.mirror.hidden = ui.canvas.hidden;
    ui.mirror.setAttribute("aria-checked", app.mirror === true ? "true" : "false");
    ui.canvas.classList.toggle("flip", browser && app.mirror === true);
    layoutSoon();
  }

  // ---- pick mode: choose the box to pin -------------------------------------------------------------------------
  // While picking, the editable field under the pointer is outlined and the next click chooses it. The click (and the
  // events around it) are swallowed in the capture phase so the page never reacts. Esc cancels. Events that land on the
  // panel itself are left alone so its Cancel button works.
  function startPick() {
    if (picking || !ui) return;
    const overlay = h("div", { class: "pickbox", hidden: "" });
    root.append(overlay);
    const st = { overlay, found: null };
    const fromPanel = (ev) => ev.composedPath().includes(host);
    const pickable = (ev) => { const n = ev.composedPath()[0]; return n && n.nodeType === 1 ? window.__lingestraTarget.fromNode(n) : null; };
    const place = () => {
      const f = st.found;
      if (!f || !f.el.isConnected) { overlay.hidden = true; return; }
      const r = f.el.getBoundingClientRect();
      Object.assign(overlay.style, { left: r.left - 3 + "px", top: r.top - 3 + "px", width: r.width + "px", height: r.height + "px" });
      overlay.hidden = false;
    };
    const onMove = (ev) => { st.found = fromPanel(ev) ? null : pickable(ev); place(); };
    const onKey = (ev) => {
      if (ev.key !== "Escape") return;
      ev.preventDefault(); ev.stopImmediatePropagation();
      stopPick();
    };
    const onSwallow = (ev) => {
      if (fromPanel(ev)) return;
      ev.preventDefault(); ev.stopImmediatePropagation();
      if (ev.type === "click") choosePick(pickable(ev));
    };
    const on = [["pointermove", onMove], ["mousemove", onMove], ["keydown", onKey], ["scroll", place], ["resize", place],
      ...PICK_EVENTS.map((t) => [t, onSwallow])];
    for (const [t, fn] of on) window.addEventListener(t, fn, { capture: true, passive: false });
    picking = { overlay, off: () => { for (const [t, fn] of on) window.removeEventListener(t, fn, { capture: true }); } };
    pinMsg = "";
    renderPin();
  }

  function stopPick() {
    if (!picking) return;
    picking.off();
    picking.overlay.remove();
    picking = null;
    renderPin();
  }

  function choosePick(found) {
    const T = window.__lingestraTarget;
    if (!found) { pinMsg = "That is not a text box. Click a box you can type in, or press Esc."; renderPin(); return; }
    if (found.kind === "password" && !passwordOn) {
      pinMsg = "Password boxes can only be pinned after you allow typing into password fields on this site (Lingestra icon).";
      renderPin();
      return;
    }
    const sel = T.selectorFor(found.el);
    if (!sel) { pinMsg = "This box cannot be pinned (it is inside a protected part of the page)."; renderPin(); return; }
    pinMsg = "Pinned. Lingestra will type into this box.";
    savePref("pinnedBoxes", sel); // the storage watcher updates pinSel and the display
    stopPick();
  }

  // ---- camera preview -----------------------------------------------------------------------------------------------
  function wantPreview() {
    const app = snap && snap.connected ? snap.app : null;
    const fs = document.fullscreenElement;
    return !!(active && userPreview && !collapsed && document.visibilityState === "visible" && app && app.preview_allowed === true
      && app.camera_source !== "browser" // in browser mode the panel shows its own camera: the app is never asked for frames
      && (!fs || fs === document.documentElement));
  }

  function syncPreview() {
    const want = wantPreview();
    if (want === lastWant) return;
    if (!port) return;
    lastWant = want;
    post({ type: "preview", on: want });
    if (!want) clearCanvas();
  }

  function setPreview(on) {
    userPreview = !!on;
    if (!userPreview) clearCanvas();
    if (ui) { ui.cam.setAttribute("aria-checked", userPreview ? "true" : "false"); ui.canvas.hidden = !userPreview; ui.mirror.hidden = ui.canvas.hidden; }
    syncPreview();
    layoutSoon();
  }

  function clearCanvas() {
    if (!ui) return;
    const ctx = ui.canvas.getContext("2d");
    ctx.clearRect(0, 0, ui.canvas.width, ui.canvas.height);
    canvasW = canvasH = 0;
  }

  // ---- browser camera ------------------------------------------------------------------------------------------------
  function showCamMsg(text) {
    camMsg = text || "";
    if (ui) { ui.camMsgEl.textContent = camMsg; ui.camMsgEl.hidden = !camMsg; }
  }

  // Capture only while: panel alive, app says browser mode and allows it, and the background made THIS tab the owner.
  // Collapsing the panel or hiding the tab does not stop it.
  function wantCamera() {
    const app = snap && snap.connected ? snap.app : null;
    return !!(active && !pageGone && !camSuppress && port && app && app.camera_source === "browser" && app.browser_camera_allowed === true
      && snap.camera_role === "owner" && window.__lingestraCamera);
  }

  function syncCamera() {
    if (wantCamera()) {
      if (!capture) capture = window.__lingestraCamera.create({
        root, post: postOk,
        previewCanvas: () => (ui && userPreview && !collapsed && snap && snap.app && snap.app.camera_source === "browser" ? ui.canvas : null),
        onError: onCameraError, onChange: () => render(),
      });
      capture.start();
    } else if (capture && capture.running()) capture.stop();
  }

  function onCameraError(name) {
    showCamMsg(CAM_ERRORS[name] || "The camera could not be started.");
    camSuppress = true;
    if (snap) snap = { ...snap, camera_role: "none" };
    post({ type: "camera", on: false }); // the background tells the app `local`
    render();
  }

  function onBrowserCameraClick() {
    const app = snap && snap.connected ? snap.app : null;
    if (!app || !ui) return;
    const on = ui.bcam.getAttribute("aria-checked") === "true";
    showCamMsg("");
    if (on) { // off: release the camera right away, then tell the background (-> `set camera_source local`)
      camSuppress = true;
      if (capture) capture.stop();
      post({ type: "camera", on: false });
    } else if (app.browser_camera_allowed === true) {
      camSuppress = false;
      post({ type: "camera", on: true });
    }
    render();
  }

  // Frames come as base64 JPEG over the port (ports carry JSON only). Decoding with createImageBitmap and drawing on a
  // canvas needs no URL and is not subject to the page's CSP. The background sends the next frame only after frame_done.
  function paint(b64) {
    const done = () => post({ type: "frame_done" });
    if (!wantPreview() || !ui) { done(); return; }
    let bytes;
    try {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    } catch (e) { done(); return; }
    createImageBitmap(new Blob([bytes], { type: "image/jpeg" })).then((bmp) => {
      try {
        if (wantPreview() && bmp.width <= 640 && bmp.height <= 640) {
          const c = ui.canvas;
          if (c.width !== bmp.width || c.height !== bmp.height) { c.width = bmp.width; c.height = bmp.height; }
          c.getContext("2d").drawImage(bmp, 0, 0);
          canvasW = bmp.width; canvasH = bmp.height;
          window.__lingestraPanel.frames = (window.__lingestraPanel.frames || 0) + 1;
        }
      } finally { bmp.close(); }
    }).catch(() => {}).then(done);
  }

  // ---- position, collapse, drag ---------------------------------------------------------------------------------
  const viewW = () => document.documentElement.clientWidth || window.innerWidth;
  const viewH = () => document.documentElement.clientHeight || window.innerHeight;

  function clamp(x, y) {
    const r = ui.panel.getBoundingClientRect();
    return { x: Math.min(Math.max(0, x), Math.max(0, viewW() - r.width)), y: Math.min(Math.max(0, y), Math.max(0, viewH() - r.height)) };
  }

  function layout() {
    layoutFrame = 0;
    if (!ui) return;
    const s = ui.panel.style;
    if (pos && Number.isFinite(pos.x) && Number.isFinite(pos.y)) {
      s.right = s.bottom = "auto";
      const c = clamp(pos.x, pos.y);
      s.left = c.x + "px"; s.top = c.y + "px";
    } else {
      s.left = s.top = "auto";
      s.right = s.bottom = MARGIN + "px";
    }
  }

  function layoutSoon() { if (!layoutFrame) layoutFrame = requestAnimationFrame(layout); }

  function savePref(key, value) {
    api.storage.local.get(key).then((items) => {
      const map = { ...(items[key] || {}) };
      if (value === null || value === false) delete map[origin]; else map[origin] = value;
      return api.storage.local.set({ [key]: map });
    }).catch(() => {});
  }

  function setCollapsed(on, save) {
    collapsed = on;
    ui.body.hidden = on;
    ui.collapse.setAttribute("aria-expanded", on ? "false" : "true");
    ui.collapse.setAttribute("aria-label", on ? "Expand the Lingestra panel" : "Collapse the Lingestra panel");
    ui.collapse.textContent = on ? "+" : "−";
    if (on && userPreview) setPreview(false); // closing the panel turns the camera switch off for good
    syncPreview();
    layout();
    if (save) savePref("panelCollapsed", on ? true : null);
  }

  function hideForSite() {
    setPreview(false);
    savePref("panelHidden", true); // the storage watcher removes the panel
    stop();
  }

  function wireDrag(grip, panel) {
    let start = null;
    grip.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const r = panel.getBoundingClientRect();
      start = { px: ev.clientX, py: ev.clientY, x: r.left, y: r.top, id: ev.pointerId };
      try { grip.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
      grip.classList.add("dragging");
    });
    grip.addEventListener("pointermove", (ev) => {
      if (!start || ev.pointerId !== start.id) return;
      pos = clamp(start.x + ev.clientX - start.px, start.y + ev.clientY - start.py);
      layout();
    });
    const end = (ev) => {
      if (!start || ev.pointerId !== start.id) return;
      start = null;
      grip.classList.remove("dragging");
      try { grip.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
      if (pos) savePref("panelPos", { x: Math.round(pos.x), y: Math.round(pos.y) });
    };
    grip.addEventListener("pointerup", end);
    grip.addEventListener("pointercancel", end);
    grip.addEventListener("keydown", (ev) => {
      const step = ev.shiftKey ? 64 : 16;
      const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[ev.key];
      if (!d) return;
      ev.preventDefault();
      const r = panel.getBoundingClientRect();
      pos = clamp(r.left + d[0], r.top + d[1]);
      layout();
      savePref("panelPos", { x: Math.round(pos.x), y: Math.round(pos.y) });
    });
  }

  // ---- lifecycle ----------------------------------------------------------------------------------------------------
  function attach() {
    const parent = document.documentElement;
    if (parent && host && !host.isConnected) parent.appendChild(host);
  }

  function start() {
    if (active) return;
    active = true;
    build();
    attach();
    setCollapsed(collapsed, false);
    render();
    layout();
    // Minimal-cost watchers: direct children of <html> only (SPA frameworks replacing body/head), and the host's own attributes.
    observer = new MutationObserver(() => { if (host && !host.isConnected) attach(); });
    observer.observe(document.documentElement, { childList: true });
    hostObserver = new MutationObserver(() => { if (host && (host.getAttribute("style") !== hostStyleAttr || host.hasAttribute("hidden"))) styleHost(); });
    hostObserver.observe(host, { attributes: true });
    window.addEventListener("resize", layoutSoon);
    window.addEventListener("pageshow", attach);
    window.addEventListener("popstate", attach);
    window.addEventListener("hashchange", attach);
    document.addEventListener("visibilitychange", onVisibility);
    document.addEventListener("fullscreenchange", syncPreview);
    window.addEventListener("pagehide", onPageHide);
    window.addEventListener("pageshow", onPageShow);
    openPort();
  }

  // Leaving the page releases the camera at once (the background also drops the ownership when the port closes).
  function onPageHide() { pageGone = true; if (capture) capture.stop(); }
  function onPageShow() { pageGone = false; }

  function onVisibility() { syncPreview(); if (document.visibilityState === "visible") attach(); }

  function stop() {
    if (!active) return;
    stopPick();
    userPreview = false;
    syncPreview(); // tell the background first: no camera for a panel that is gone
    const camOwner = !!(snap && snap.camera_role === "owner");
    const camLive = !!(capture && capture.running());
    if (capture) { capture.stop(); capture = null; }
    if (camOwner || camLive) post({ type: "camera", on: false }); // hiding the panel switches the browser camera off (-> `local`)
    camSuppress = false; camMsg = "";
    active = false;
    closePort();
    if (observer) observer.disconnect();
    if (hostObserver) hostObserver.disconnect();
    observer = hostObserver = null;
    window.removeEventListener("resize", layoutSoon);
    window.removeEventListener("pageshow", attach);
    window.removeEventListener("popstate", attach);
    window.removeEventListener("hashchange", attach);
    document.removeEventListener("visibilitychange", onVisibility);
    document.removeEventListener("fullscreenchange", syncPreview);
    window.removeEventListener("pagehide", onPageHide);
    window.removeEventListener("pageshow", onPageShow);
    if (layoutFrame) cancelAnimationFrame(layoutFrame);
    layoutFrame = 0;
    if (host) host.remove();
    host = root = ui = null;
    snap = null; sugKey = ""; lastWant = null;
    delete window.__lingestraPanelHost;
    delete window.__lingestraPanel;
  }

  function apply(items) {
    const enabled = origin !== "null" && !!(items.enabledOrigins && items.enabledOrigins[origin]);
    const shown = enabled && items.pairedFlag === true && !(items.panelHidden && items.panelHidden[origin]);
    collapsed = !!(items.panelCollapsed && items.panelCollapsed[origin]);
    const p = items.panelPos && items.panelPos[origin];
    pos = p && Number.isFinite(p.x) && Number.isFinite(p.y) ? { x: p.x, y: p.y } : null;
    if (shown) {
      if (!active) start();
      else if (ui) { if (collapsed !== (ui.body.hidden === true)) setCollapsed(collapsed, false); layout(); }
    } else stop();
  }

  const KEYS = ["enabledOrigins", "pairedFlag", "panelHidden", "panelPos", "panelCollapsed"];
  const load = () => api.storage.local.get(KEYS).then(apply, () => {});
  // pin state is read separately so a pin change never re-runs the position / visibility logic of apply()
  const PIN_KEYS = ["pinnedBoxes", "passwordOrigins"];
  const loadPin = () => api.storage.local.get(PIN_KEYS).then((items) => {
    const pin = items.pinnedBoxes && items.pinnedBoxes[origin];
    pinSel = typeof pin === "string" && pin ? pin : null;
    passwordOn = !!(items.passwordOrigins && items.passwordOrigins[origin]);
    renderPin();
  }, () => {});
  api.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (KEYS.some((k) => changes[k])) load();
    if (PIN_KEYS.some((k) => changes[k])) loadPin();
  });
  load();
  loadPin();
})();
