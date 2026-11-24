/* Lingestra popup: pairing, status, per-site switches. No frameworks, no network, no inline script. */
const api = globalThis.browser ?? globalThis.chrome;
const session = api.storage.session ?? api.storage.local;
const $ = (id) => document.getElementById(id);
const sendBg = (msg) => api.runtime.sendMessage(msg).catch(() => ({ ok: false }));

let origin = null; // http(s) origin of the active tab, else null

// The built-in preset (content/presets.js) of an origin's host, or null.
function presetOf(o) {
  try { return globalThis.__lingestraPresets ? globalThis.__lingestraPresets.forHost(new URL(o).hostname) : null; } catch (e) { return null; }
}

async function activeOrigin() {
  try {
    const [tab] = await api.tabs.query({ active: true, currentWindow: true });
    const u = new URL(tab.url);
    return u.protocol === "http:" || u.protocol === "https:" ? u.origin : null;
  } catch (e) { return null; }
}

async function render() {
  const local = await api.storage.local.get(["token", "enabledOrigins", "passwordOrigins", "port", "panelHidden", "presetOff", "pinnedBoxes"]);
  const { status = {}, pendingCode } = await session.get(["status", "pendingCode"]);
  const paired = !!local.token;
  const connected = !!status.connected;

  const st = $("status");
  st.classList.toggle("ok", connected);
  st.textContent = connected ? "Connected to Lingestra"
    : paired ? "Not connected. Is Lingestra running with Browser connection switched on?"
    : pendingCode ? "Connecting with your code..." : "Not paired yet.";
  $("error").hidden = !status.error;
  $("error").textContent = status.error || "";

  $("pair-section").hidden = paired;
  $("forget").hidden = !(paired || pendingCode);
  if (document.activeElement !== $("port")) $("port").value = local.port || "";

  const enabled = !!(origin && (local.enabledOrigins || {})[origin]);
  $("origin").textContent = origin || "This page cannot be used (browser pages are not supported).";
  $("enable").disabled = !origin;
  $("enable").checked = enabled;
  $("password").disabled = !enabled;
  $("password").checked = enabled && !!(local.passwordOrigins || {})[origin];

  $("panel-show").disabled = !enabled;
  $("panel-show").checked = enabled && !(local.panelHidden || {})[origin]; // on by default once the site is enabled
  $("reset-pos").disabled = !enabled;

  // Chat box: the preset switch only where the site has a preset; Unpin only where a box is pinned (picking is done in the page panel).
  const preset = origin ? presetOf(origin) : null;
  const pinned = !!(origin && (local.pinnedBoxes || {})[origin]);
  $("preset-block").hidden = !preset;
  if (preset) {
    $("preset-label").textContent = `Use the built-in ${preset.name} chat box`;
    $("preset-on").disabled = !enabled;
    $("preset-on").checked = !(local.presetOff || {})[origin]; // on by default
  }
  $("pin-block").hidden = !pinned;
  $("preset-section").hidden = !(preset || pinned);

  const app = status.app;
  $("control-section").hidden = !(connected && app);
  if (connected && app) {
    $("app-status").textContent = "Lingestra is " + (app.status || "ready") + ".";
    $("camera-mode").textContent = app.camera_source === "browser"
      ? (app.camera_stream ? "Camera: the browser's camera (Lingestra is using it)." : "Camera: the browser's camera (waiting for it...).")
      : "Camera: Lingestra's own camera.";
    for (const key of ["delivery", "meta_mode", "send_policy"]) {
      if (document.activeElement !== $(key) && app[key]) $(key).value = app[key];
    }
    if (document.activeElement !== $("submit")) $("submit").checked = app.submit === true;
    const box = $("suggestions");
    box.replaceChildren(...(app.suggestions || []).map((s) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = String(s.label);
      b.addEventListener("click", () => sendBg({ type: "popup:cmd", name: "pick", label: String(s.label) }));
      return b;
    }));
  }
}

async function setOriginFlag(key, value) {
  const items = await api.storage.local.get(key);
  const map = { ...(items[key] || {}) };
  if (value) map[origin] = true; else delete map[origin];
  await api.storage.local.set({ [key]: map });
}

$("enable").addEventListener("change", async (e) => {
  if (!origin) return;
  await setOriginFlag("enabledOrigins", e.target.checked);
  if (!e.target.checked) await setOriginFlag("passwordOrigins", false);
  render();
});

$("password").addEventListener("change", async (e) => {
  if (!origin) return;
  if (!e.target.checked) { await setOriginFlag("passwordOrigins", false); render(); return; }
  e.target.checked = false; // only becomes true after the confirmation
  $("confirm-origin").textContent = origin;
  $("confirm").showModal();
});

$("panel-show").addEventListener("change", async (e) => {
  if (!origin) return;
  await setOriginFlag("panelHidden", !e.target.checked);
  render();
});

$("preset-on").addEventListener("change", async (e) => {
  if (!origin) return;
  await setOriginFlag("presetOff", !e.target.checked);
  render();
});

$("unpin").addEventListener("click", async () => {
  if (!origin) return;
  await setOriginFlag("pinnedBoxes", false); // removes this origin's pinned box
  render();
});

$("reset-pos").addEventListener("click", async () => {
  if (!origin) return;
  await setOriginFlag("panelPos", false); // the panel goes back to the bottom-right corner
});

$("confirm").addEventListener("close", async () => {
  if ($("confirm").returnValue === "allow" && origin) await setOriginFlag("passwordOrigins", true);
  render();
});

$("pair").addEventListener("click", async () => {
  const code = $("code").value.trim();
  if (!/^\d{6}$/.test(code)) {
    await session.set({ status: { ...((await session.get("status")).status || {}), error: "Enter the 6 digits shown in Lingestra." } });
    return;
  }
  $("code").value = "";
  await sendBg({ type: "popup:pair", code });
  render();
});
$("code").addEventListener("keydown", (e) => { if (e.key === "Enter") $("pair").click(); });

$("forget").addEventListener("click", async () => { await sendBg({ type: "popup:forget" }); render(); });

$("save-port").addEventListener("click", async () => {
  const n = Number($("port").value);
  if (Number.isInteger(n) && n >= 1024 && n <= 65535) await api.storage.local.set({ port: n });
  else await api.storage.local.remove("port");
});

for (const key of ["delivery", "meta_mode", "send_policy"]) {
  $(key).addEventListener("change", (e) => sendBg({ type: "popup:set", key, value: e.target.value }));
}
$("submit").addEventListener("change", (e) => sendBg({ type: "popup:set", key: "submit", value: e.target.checked === true }));
for (const b of document.querySelectorAll("[data-cmd]")) {
  b.addEventListener("click", () => sendBg({ type: "popup:cmd", name: b.dataset.cmd }));
}

api.storage.onChanged.addListener(() => render());
activeOrigin().then((o) => { origin = o; render(); });
