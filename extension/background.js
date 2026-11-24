/* Lingestra background (MV3 service worker, ES module). Talks to the desktop app over ws://127.0.0.1,
 * remembers the last focused editable target, forwards `insert` to that tab/frame and answers with `ack`.
 * Message text, tokens and codes are never logged. Protocol: docs/extension_protocol.md. */
const api = globalThis.browser ?? globalThis.chrome;
const session = api.storage.session ?? api.storage.local; // memory-only where available
const DEFAULT_PORT = 47615;
const KEEPALIVE = "lingestra-keepalive";
const CODE_TTL_MS = 5 * 60 * 1000;
const KINDS = new Set(["input", "textarea", "contenteditable", "password"]);
const COMMANDS = new Set(["undo_last_word", "clear", "send_now", "pick", "skip", "retry"]);
const SETTINGS = {
  delivery: new Set(["clipboard", "browser"]),
  meta_mode: new Set(["off", "newline", "inline"]),
  send_policy: new Set(["off", "auto", "manual"]),
};
const BOOL_SETTINGS = new Set(["submit", "mirror"]); // "Press Send for me after typing" / "Mirror my camera" (JSON booleans)
const PANEL_PORT = "lingestra-panel";
const MAX_FRAME_BYTES = 256 * 1024; // the app sends at most 128 KiB; anything bigger is dropped
const FRAME_BUSY_MS = 1500;          // a panel that never answers a frame is not waited for longer than this
const CAM_MAX_BYTES = 256 * 1024;    // one camera JPEG going to the app (protocol: at most 256 KiB)
const CAM_MAX_B64 = Math.ceil(CAM_MAX_BYTES / 3) * 4 + 8;
const CAM_BUFFER_LIMIT = 128 * 1024; // a frame is dropped (not queued) while the socket still holds this much unsent data
const CAM_CLAIM_MS = 2500;           // the app must confirm `camera_source browser` within this time, else the claim lapses

let ws = null;
let backoff = 1000;
let nextAttemptAt = 0;
let reconnectTimer = null;
let pingTimer = null;
let connecting = false;

// ---- status for the popup (storage.session.status) ------------------------------------------------
let statusChain = Promise.resolve();
function setStatus(patch) {
  statusChain = statusChain.then(async () => {
    const { status } = await session.get("status");
    const base = { connected: false, paired: false, error: null, app: null };
    await session.set({ status: { ...base, ...status, ...patch } });
    await broadcastPanels();
  }).catch(() => {});
  return statusChain;
}

// ---- socket ---------------------------------------------------------------------------------------
const send = (obj) => {
  if (ws && ws.readyState === 1) { ws.send(JSON.stringify(obj)); return true; }
  return false;
};

function detectBrowser() {
  const ua = (globalThis.navigator && navigator.userAgent) || "";
  if (/Firefox\//.test(ua)) return "firefox";
  if (/Edg\//.test(ua)) return "edge";
  if (globalThis.navigator && navigator.brave) return "brave";
  return /Chrome\//.test(ua) ? "chrome" : "other";
}

function scheduleReconnect() {
  const delay = Math.min(backoff, 30000) * (0.8 + Math.random() * 0.4);
  backoff = Math.min(backoff * 2, 30000);
  nextAttemptAt = Date.now() + delay;
  clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(connect, delay);
}

function stopPing() { clearInterval(pingTimer); pingTimer = null; }

async function connect() {
  if (connecting || (ws && (ws.readyState === 0 || ws.readyState === 1))) return;
  connecting = true;
  try { await connectNow(); } finally { connecting = false; }
}

async function connectNow() {
  const { token, port } = await api.storage.local.get(["token", "port"]);
  const got = await session.get("pendingCode");
  let pending = got.pendingCode;
  if (pending && Date.now() - pending.at > CODE_TTL_MS) {
    pending = null;
    await session.remove("pendingCode");
    await setStatus({ error: "The pairing code expired. Enter a new code." });
  }
  await mirrorPaired();
  await setStatus({ paired: !!token });
  if (!token && !pending) { await setStatus({ connected: false }); return; } // idle until paired
  const portNum = Number.isInteger(port) && port >= 1024 && port <= 65535 ? port : DEFAULT_PORT;
  let sock;
  try { sock = new WebSocket(`ws://127.0.0.1:${portNum}`); } catch (e) { scheduleReconnect(); return; }
  sock.binaryType = "arraybuffer"; // camera preview frames arrive as binary messages
  ws = sock;
  sock.onopen = () => {
    const hello = { type: "hello", v: 1, browser: detectBrowser() };
    if (pending) hello.code = pending.code; else hello.token = token;
    sock.send(JSON.stringify(hello));
  };
  sock.onmessage = (ev) => {
    if (typeof ev.data === "string") handleFrame(ev.data).catch(() => {});
    else if (ev.data instanceof ArrayBuffer) handlePreviewFrame(ev.data); // anything else binary is ignored
  };
  sock.onerror = () => {}; // onclose follows
  sock.onclose = () => {
    if (ws !== sock) return;
    ws = null;
    stopPing();
    lastPreviewSent = null;
    resetCamera(); // the camera is released: no capture without a connection
    setStatus({ connected: false, app: null });
    scheduleReconnect();
  };
}

function closeSocket() {
  clearTimeout(reconnectTimer);
  stopPing();
  const s = ws;
  ws = null;
  resetCamera();
  if (s) { try { s.close(); } catch (e) { /* ignore */ } }
}

async function handleFrame(raw) {
  let msg;
  try { msg = JSON.parse(raw); } catch (e) { return; }
  if (!msg || typeof msg.type !== "string") return;
  switch (msg.type) {
    case "paired":
      if (typeof msg.token === "string" && msg.token) {
        await api.storage.local.set({ token: msg.token });
        await session.remove("pendingCode");
        await setStatus({ paired: true });
      }
      break;
    case "welcome": {
      backoff = 1000;
      await setStatus({ connected: true, paired: true, error: null });
      clearInterval(pingTimer);
      pingTimer = setInterval(() => send({ type: "ping" }), 20000); // traffic keeps the worker alive
      lastPreviewSent = null;
      syncPreview(); // a panel that is already asking for the camera asks again after a reconnect
      const { target } = await session.get("target");
      send(targetMsg(target));
      break;
    }
    case "error": {
      const text = {
        bad_code: "The code was not accepted. Check the code in Lingestra and try again.",
        bad_token: "This browser is no longer paired. Enter a new code.",
        locked: "Too many wrong codes. Wait a minute and try again.",
        bad_frame: "Lingestra could not read a message from the browser.",
      }[msg.code] || "Lingestra reported an error.";
      if (msg.code === "bad_code" || msg.code === "locked") await session.remove("pendingCode");
      if (msg.code === "bad_token") { await api.storage.local.remove("token"); await setStatus({ paired: false }); }
      await setStatus({ error: text });
      break;
    }
    case "insert":
      await handleInsert(msg);
      break;
    case "state":
      noteCameraState(msg);
      await setStatus({
        app: {
          delivery: msg.delivery, meta_mode: msg.meta_mode, send_policy: msg.send_policy, submit: msg.submit === true,
          status: msg.status,
          partial: typeof msg.partial === "string" ? msg.partial : "",
          suggestions: Array.isArray(msg.suggestions) ? msg.suggestions.slice(0, 8) : [],
          preview_allowed: msg.preview_allowed === true,
          preview: msg.preview === true,
          camera_source: msg.camera_source === "browser" ? "browser" : "local",
          browser_camera_allowed: msg.browser_camera_allowed === true,
          camera_stream: msg.camera_stream === true,
          mirror: msg.mirror === true, // the app's Mirror setting; the panel flips what it DISPLAYS from the browser camera with it
        },
      });
      break;
    default:
      break; // unknown types are ignored (forward compatible)
  }
}

// ---- target tracking ------------------------------------------------------------------------------
// `via` (pinned | preset | focus) and `preset` (display name) are the optional Phase 4 fields of the protocol's `target`.
const VIAS = new Set(["pinned", "preset", "focus"]);
function targetMsg(t) {
  if (!t) return { type: "target", origin: "", kind: "none", site_enabled: false };
  return {
    type: "target", origin: t.origin, kind: t.kind, site_enabled: true,
    ...(t.via ? { via: t.via } : {}), ...(t.via === "preset" && t.preset ? { preset: t.preset } : {}),
  };
}

async function setTarget(t) {
  await session.set({ target: t });
  send(targetMsg(t));
  broadcastPanels();
}

async function clearTarget() {
  const { target } = await session.get("target");
  if (!target) return;
  await session.remove("target");
  send(targetMsg(null));
  broadcastPanels();
}

async function handleInsert(msg) {
  if (!Number.isInteger(msg.id) || typeof msg.text !== "string") return;
  const ack = (res) => send({
    type: "ack", id: msg.id, ok: !!res.ok, method: res.method || "none", verified: !!res.verified,
    ...(msg.submit === true && typeof res.submitted === "boolean" ? { submitted: res.submitted } : {}),
    ...(res.error ? { error: String(res.error) } : {}),
  });
  const { target } = await session.get("target");
  if (!target) return ack({ ok: false, error: "no_target" });
  try {
    const res = await api.tabs.sendMessage(target.tabId, { type: "lingestra:insert", text: msg.text, submit: msg.submit === true }, { frameId: target.frameId });
    ack(res || { ok: false, error: "no_target" });
  } catch (e) {
    await clearTarget(); // tab or frame is gone, or the site was disabled
    ack({ ok: false, error: "no_target" });
  }
}

function originOf(sender, fallback) {
  try { return new URL(sender.url).origin; } catch (e) { return typeof fallback === "string" ? fallback.slice(0, 300) : ""; }
}

// Shared by the popup and the in-page panel: the same validation, then one message to the app.
function forwardCmd(msg) {
  if (!COMMANDS.has(msg.name)) return { ok: false };
  return { ok: send({ type: "cmd", name: msg.name, ...(typeof msg.label === "string" ? { label: msg.label } : {}) }) };
}

function forwardSet(msg) {
  if (BOOL_SETTINGS.has(msg.key)) return typeof msg.value === "boolean" ? { ok: send({ type: "set", key: msg.key, value: msg.value }) } : { ok: false };
  if (!SETTINGS[msg.key] || !SETTINGS[msg.key].has(msg.value)) return { ok: false };
  return { ok: send({ type: "set", key: msg.key, value: msg.value }) };
}

// ---- in-page mini dashboard (content/panel.js) over a runtime port ---------------------------------------
// panels: port -> { origin, wantPreview, busyUntil }. Only the TOP frame of an enabled, paired site opens a port.
// Frames are never stored or logged: each one is relayed once, as base64 (ports carry JSON only), to the panels
// that currently ask for the camera (visible tab, expanded panel, toggle on) and dropped while that panel is still
// painting the previous one.
const panels = new Map();
let lastPreviewSent = null;

// ---- browser camera (content/camera.js in ONE tab) ---------------------------------------------------------------
// cameraOwner: the single panel (tab) the user turned the switch on in: { port, tabId, confirmed, timer }, memory only.
// appCamera mirrors the app's last `state` so frames are relayed only while it says browser mode and allows it.
// Camera frames go to the app only from the owner's port and only while ws.bufferedAmount is small; they are never
// stored or logged.
let cameraOwner = null;
let appCamera = { source: "local", allowed: false };

const cameraRole = (port) => (!cameraOwner ? "none" : cameraOwner.port === port ? "owner" : "other");

function clearCameraOwner() {
  const had = cameraOwner;
  if (had) clearTimeout(had.timer);
  cameraOwner = null;
  return had;
}

function resetCamera() {
  clearCameraOwner();
  appCamera = { source: "local", allowed: false };
}

function noteCameraState(msg) {
  const before = appCamera.source;
  const after = msg.camera_source === "browser" ? "browser" : "local";
  appCamera = { source: msg.camera_source === "browser" ? "browser" : "local", allowed: msg.browser_camera_allowed === true };
  if (after === "local" && before !== "local") { // the app restarts its worker on a camera change and forgets our preview request: ask again
    lastPreviewSent = null;
    syncPreview();
  }
  if (!cameraOwner) return;
  if (appCamera.source === "browser" && appCamera.allowed) { cameraOwner.confirmed = true; clearTimeout(cameraOwner.timer); }
  else if (cameraOwner.confirmed || !appCamera.allowed) clearCameraOwner(); // switched back to local (or no longer allowed)
}

// The panel of `port` stops being the capture owner (switch off, panel closed, site disabled). The app is told `local`.
function releaseCamera(port) {
  if (!cameraOwner || cameraOwner.port !== port) return false;
  clearCameraOwner();
  send({ type: "set", key: "camera_source", value: "local" });
  broadcastPanels();
  return true;
}

function handleCamera(port, meta, on) {
  const refuse = (reason) => { try { port.postMessage({ type: "camera_refused", reason }); } catch (e) { /* closing */ } };
  if (!on) {
    if (cameraOwner && cameraOwner.port !== port) return; // somebody else's capture: not this tab's to stop
    if (!cameraOwner && appCamera.source !== "browser") return;
    clearCameraOwner();
    send({ type: "set", key: "camera_source", value: "local" });
    broadcastPanels();
    return;
  }
  if (!ws || ws.readyState !== 1 || !appCamera.allowed) return refuse("not_allowed");
  if (cameraOwner && cameraOwner.port !== port) return refuse("other_tab");
  if (!send({ type: "set", key: "camera_source", value: "browser" })) return refuse("offline");
  if (!cameraOwner) {
    const claim = { port, tabId: meta.tabId, confirmed: false, timer: 0 };
    claim.timer = setTimeout(() => { // the app never confirmed (refused): give the claim up
      if (cameraOwner === claim && !claim.confirmed) { clearCameraOwner(); broadcastPanels(); }
    }, CAM_CLAIM_MS);
    cameraOwner = claim;
  }
  broadcastPanels();
}

// One camera JPEG (base64 over the port, ports carry JSON only) -> one binary WebSocket message. Always answers with an
// ack so the panel keeps exactly one frame in flight; `sent:false` means it was dropped (never queued).
function relayCameraFrame(port, b64) {
  const ack = (sent) => { try { port.postMessage({ type: "cam_ack", sent }); } catch (e) { /* closing */ } };
  if (!cameraOwner || cameraOwner.port !== port || appCamera.source !== "browser" || !appCamera.allowed) return ack(false);
  if (typeof b64 !== "string" || b64.length > CAM_MAX_B64 || !ws || ws.readyState !== 1 || ws.bufferedAmount > CAM_BUFFER_LIMIT) return ack(false);
  let bin;
  try { bin = atob(b64); } catch (e) { return ack(false); }
  if (bin.length < 4 || bin.length > CAM_MAX_BYTES || bin.charCodeAt(0) !== 0xff || bin.charCodeAt(1) !== 0xd8) return ack(false);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  try { ws.send(bytes.buffer); ack(true); } catch (e) { ack(false); }
}

async function panelAllowed(port) {
  const meta = panels.get(port);
  if (!meta) return false;
  const { enabledOrigins, pairedFlag } = await api.storage.local.get(["enabledOrigins", "pairedFlag"]);
  return !!(pairedFlag && enabledOrigins && enabledOrigins[meta.origin]);
}

async function panelSnapshot() {
  const { status, target } = await session.get(["status", "target"]);
  const st = status || {};
  return {
    type: "snapshot", paired: !!st.paired, connected: !!st.connected, app: st.app || null,
    target: target ? { kind: target.kind, origin: target.origin, via: target.via || "focus", preset: target.preset || "" } : null,
  };
}

async function broadcastPanels(only) {
  if (!panels.size) return;
  const snap = await panelSnapshot();
  for (const port of only ? [only] : panels.keys()) { try { port.postMessage({ ...snap, camera_role: cameraRole(port) }); } catch (e) { /* closing */ } }
}

function syncPreview() {
  let want = false;
  for (const meta of panels.values()) if (meta.wantPreview) want = true;
  if (appCamera.source === "browser") want = false; // browser mode: the panel shows its own camera, the app is never asked for frames
  if (want === lastPreviewSent || !ws || ws.readyState !== 1) return;
  if (want || lastPreviewSent !== null) { // never send an unsolicited `preview false` before anything was asked
    if (send({ type: "set", key: "preview", value: want })) lastPreviewSent = want;
  }
}

function toBase64(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x4000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x4000));
  return btoa(bin);
}

function handlePreviewFrame(buf) {
  const now = Date.now();
  let targets = null;
  for (const [port, meta] of panels) {
    if (meta.wantPreview && now >= meta.busyUntil) (targets = targets || []).push([port, meta]);
  }
  if (!targets) return; // nobody wants it (or all are still painting): drop
  if (buf.byteLength < 4 || buf.byteLength > MAX_FRAME_BYTES) return;
  const bytes = new Uint8Array(buf);
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return; // not a JPEG: ignore
  const b64 = toBase64(bytes);
  for (const [port, meta] of targets) {
    meta.busyUntil = now + FRAME_BUSY_MS;
    try { port.postMessage({ type: "frame", b64 }); } catch (e) { meta.busyUntil = 0; }
  }
}

api.runtime.onConnect.addListener((port) => {
  const sender = port.sender || {};
  const fromPopup = typeof sender.url === "string" && sender.url.startsWith(api.runtime.getURL("popup/"));
  if (port.name !== PANEL_PORT || sender.id !== api.runtime.id || !sender.tab || sender.frameId !== 0 || fromPopup) {
    try { port.disconnect(); } catch (e) { /* ignore */ }
    return;
  }
  panels.set(port, { origin: originOf(sender, ""), wantPreview: false, busyUntil: 0, tabId: sender.tab.id });
  port.onMessage.addListener(async (msg) => {
    if (msg && msg.type === "cam_frame") { relayCameraFrame(port, msg.b64); return; } // hot path: no storage read per frame
    // "camera off" only ever releases, so it needs no permission check, and it must be handled before an immediately
    // following disconnect (panel hidden) removes the port from `panels`.
    if (msg && msg.type === "camera" && msg.on !== true && panels.has(port)) { handleCamera(port, panels.get(port), false); return; }
    if (!msg || typeof msg.type !== "string" || !(await panelAllowed(port))) return;
    const meta = panels.get(port);
    if (!meta) return;
    switch (msg.type) {
      case "hello": await broadcastPanels(port); break;
      case "cmd": forwardCmd(msg); break;
      case "set": forwardSet(msg); break;
      case "preview": // the panel says whether it wants the camera right now (toggle on, expanded, tab visible)
        meta.wantPreview = msg.on === true;
        meta.busyUntil = 0;
        syncPreview();
        break;
      case "frame_done": meta.busyUntil = 0; break;
      case "camera": handleCamera(port, meta, msg.on === true); break;
      default: break;
    }
  });
  port.onDisconnect.addListener(() => {
    panels.delete(port);
    syncPreview();
    // Tab closed or navigated away: the capture is gone. The app is NOT switched back by us (protocol: no automatic
    // fallback); it waits, and the user switches back in Lingestra or with the panel's switch.
    if (cameraOwner && cameraOwner.port === port) { clearCameraOwner(); broadcastPanels(); }
  });
});

// Non-secret mirror of "is a token stored" so content scripts need not read the token itself.
async function mirrorPaired() {
  const { token, pairedFlag } = await api.storage.local.get(["token", "pairedFlag"]);
  if (!!token !== !!pairedFlag) await api.storage.local.set({ pairedFlag: !!token });
}

// ---- messages from content scripts and the popup ------------------------------------------------------
async function onMessage(msg, sender) {
  // A content script has sender.tab and a web-page url. The popup page is also a tab when opened as one
  // (pinned/detached popup, Firefox), so tell it apart by its own extension url, not by sender.tab alone.
  const fromPopup = typeof sender.url === "string" && sender.url.startsWith(api.runtime.getURL("popup/"));
  if (sender.tab && !fromPopup) { // content script
    if (msg.type === "lingestra:focus" && KINDS.has(msg.kind) && typeof sender.frameId === "number") {
      const via = VIAS.has(msg.via) ? msg.via : undefined; // absent (old content script) means a plain focused field
      const preset = via === "preset" && typeof msg.preset === "string" && msg.preset ? msg.preset.slice(0, 60) : undefined;
      await setTarget({ tabId: sender.tab.id, frameId: sender.frameId, origin: originOf(sender, msg.origin), kind: msg.kind, via, preset });
    } else if (msg.type === "lingestra:gone") {
      const { target } = await session.get("target");
      if (target && target.tabId === sender.tab.id && target.frameId === sender.frameId) await clearTarget();
    }
    return { ok: true };
  }
  switch (msg.type) { // popup
    case "popup:pair": {
      if (!/^\d{6}$/.test(String(msg.code))) return { ok: false };
      closeSocket();
      await api.storage.local.remove("token");
      await session.set({ pendingCode: { code: String(msg.code), at: Date.now() } });
      await setStatus({ connected: false, paired: false, error: null, app: null });
      backoff = 1000;
      await connect();
      return { ok: true };
    }
    case "popup:forget":
      closeSocket();
      await api.storage.local.remove("token");
      await session.remove(["pendingCode", "target"]);
      await setStatus({ connected: false, paired: false, error: null, app: null });
      return { ok: true };
    case "popup:reconnect":
      backoff = 1000;
      closeSocket();
      await connect();
      return { ok: true };
    case "popup:cmd":
      return forwardCmd(msg);
    case "popup:set":
      return forwardSet(msg);
    default:
      return { ok: false };
  }
}

api.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string" || sender.id !== api.runtime.id) return;
  onMessage(msg, sender).then(sendResponse, () => sendResponse({ ok: false }));
  return true;
});

api.tabs.onRemoved.addListener(async (tabId) => {
  if (cameraOwner && cameraOwner.tabId === tabId) { clearCameraOwner(); broadcastPanels(); }
  const { target } = await session.get("target");
  if (target && target.tabId === tabId) await clearTarget();
});

api.storage.onChanged.addListener(async (changes, area) => {
  if (area !== "local") return;
  if (changes.enabledOrigins) {
    const { target } = await session.get("target");
    const on = changes.enabledOrigins.newValue || {};
    if (target && !on[target.origin]) await clearTarget();
  }
  if (changes.token) await mirrorPaired();
  if (changes.enabledOrigins) { // a panel on a site that was just disabled stops asking for the camera
    const on = changes.enabledOrigins.newValue || {};
    for (const [port, meta] of panels) if (!on[meta.origin]) { meta.wantPreview = false; releaseCamera(port); }
    syncPreview();
  }
  if (changes.port) { backoff = 1000; closeSocket(); await connect(); }
});

// ---- keep-alive: alarms wake the worker; an open socket with traffic keeps it running ---------------------
api.alarms.create(KEEPALIVE, { periodInMinutes: 0.5 }); // Chrome < 120 rounds this up to 1 minute
api.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== KEEPALIVE) return;
  if (ws && ws.readyState === 1) send({ type: "ping" });
  else if (Date.now() >= nextAttemptAt) connect();
});

connect();
