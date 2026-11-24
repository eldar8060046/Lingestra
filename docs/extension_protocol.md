# Lingestra browser-extension protocol (v1)

Contract between the desktop app (`lingestra/control/`) and the browser extension (`extension/`).
Both sides must follow this file exactly. JSON text frames over one WebSocket.

## Transport and security
- Server: the desktop app, `QWebSocketServer`, bound to **127.0.0.1 only**, default port **47615** (configurable). **Off by default**; the user switches it on in Settings > "Browser connection".
- Handshake: the server accepts a connection only if the HTTP `Origin` header starts with `chrome-extension://` or `moz-extension://`. Anything else (no Origin, `http(s)://` pages) is closed immediately with no reply.
- Max frame size 64 KiB. Unknown `type` values are ignored (forward compatible). Message text is never logged.
- The first frame from the client must be `hello`; anything else closes the connection.
- Pairing: the app shows a 6-digit **pairing code** (from `secrets`, valid 5 minutes, single use, compared with `hmac.compare_digest`). After 5 failed attempts the server refuses new `hello`s for 60 s. On success the server mints a 32-byte url-safe **token**, stores only its SHA-256 hash, and sends it once. The extension keeps it in `chrome.storage.local`. The user can "Forget all browsers" in Settings (drops every token).
- Only one authenticated extension connection at a time; a new one replaces the old.

## Client -> app
| type | fields | meaning |
|---|---|---|
| `hello` | `v:1`, `browser:"chrome"\|"edge"\|"brave"\|"firefox"\|"other"`, and either `code:"123456"` (first pairing) or `token:"..."` | authenticate |
| `ack` | `id:int`, `ok:bool`, `method:"input-event"\|"exec-command"\|"paste-event"\|"value-setter"\|"none"`, `verified:bool`, `submitted?:bool`, `error?:string` | result of an `insert`. `submitted` is present only when the `insert` asked for `submit:true`: `true` only if the field was cleared afterwards, else `false` (the text was still inserted, `ok:true`) |
| `cmd` | `name`, optional `label` | `undo_last_word`, `clear`, `send_now`, `pick` (needs `label`), `skip`, `retry` |
| `set` | `key`, `value` | `delivery` (`"clipboard"\|"browser"`), `meta_mode` (`"off"\|"newline"\|"inline"`), `send_policy` (`"off"\|"auto"\|"manual"`), `submit` (`true`\|`false`, a JSON boolean: "Press Send for me after typing", default `false`), `mirror` (`true`\|`false`, a JSON boolean, see "Mirror" below) |
| `target` | `origin`, `kind:"input"\|"textarea"\|"contenteditable"\|"password"\|"none"`, `site_enabled:bool`, `via?:"pinned"\|"preset"\|"focus"`, `preset?:string` | where the next insert would go (for the app's status line). `via` (Phase 4) says why: `pinned` = the user's pinned box, `preset` = the built-in chat box of a known site (`preset` then holds its display name, e.g. `"Google Meet"`), `focus` = the last focused field. Both new fields are optional; an old client that omits them means `focus`. |

## App -> client
| type | fields | meaning |
|---|---|---|
| `paired` | `token` | reply to a valid `code` hello; sent once |
| `welcome` | `v:1`, `app:"Lingestra"` | reply to a valid hello (also after `paired`) |
| `error` | `code:"bad_code"\|"bad_token"\|"locked"\|"bad_frame"`, `message` | then the server closes |
| `insert` | `id:int`, `text:string`, `submit?:bool` (default `false`; sent only as `true`) | insert this text into the target field. `text` is **already formatted** by the app (metadata footer included; a footer on a new line is a `"\n"` inside `text`) |
| `state` | `delivery`, `meta_mode`, `send_policy`, `submit:bool`, `mirror:bool`, `partial:string` (sentence so far), `suggestions:[{label,confidence}]`, `status:"ready"\|"listening"\|"unsure"\|"sending"` | pushed on every change, and once after `welcome` |

## Insertion rules (extension side)
1. Target = the editable field the user last focused in an **enabled site** tab (per-origin "Enable on this site"). No target -> `ack {ok:false, error:"no_target"}` and the app falls back to the clipboard.
2. `password` inputs need a stored per-origin confirmation ("Allow typing into password fields on this site"); otherwise `ack {ok:false, error:"password_not_allowed"}`.
3. `input`/`textarea`: insert at the caret / replace the selection; newlines become a single space (single-line) or stay (`textarea`). `contenteditable`: `"\n"` becomes a line break (Shift+Enter semantics, never a send).
4. Never submit unless the `insert` carries `submit:true` (the explicit, opt-in user setting "Press Send for me after typing", default off). Even then: only after a **verified** insertion, never in `password` fields, never when the target is not on an enabled site (the content script is inert there), and never for empty text. Enter is never pressed anywhere else.
   Submit algorithm (after a verified insertion, `submit:true`, non-empty text, non-password target): (a) dispatch `keydown` / `keypress` / `keyup` for Enter (`key:"Enter"`, `code:"Enter"`, `keyCode`/`which` 13, bubbles, cancelable, no modifiers) on the field; (b) wait 150 ms (up to 700 ms when the page called `preventDefault` on the keydown, i.e. it handled it); if the inserted text is still in the field, click the nearest enabled send control (searching outwards through at most 5 ancestors, stopping after the enclosing `form`: a `button`/`[role=button]` whose `aria-label`/`title`/short text looks like "send", else a `button[type=submit]`/`input[type=submit]`); for a single-line `input` with no such control, `form.requestSubmit()` as the last fallback; (c) `submitted:true` only if the inserted text left the field (or the field was removed from the page), else `submitted:false` with `ok:true`. At most one submit attempt runs at a time, and the fallback is skipped once the field was cleared, so a message is never sent twice.
5. After inserting, read the field back; `verified:true` only if the new text is present. If the first method fails verification, try the next fallback once (input-event -> exec-command -> paste-event -> value-setter).

## App-side rules
- `insert` waits up to 2.5 s for its `ack`; `ok:false`, a timeout or no connection -> the router falls back to the clipboard backend.
- `delivery:"browser"` selects the extension backend; `"clipboard"` is today's behaviour. The setting is persisted in the settings store.
- `submit` (setting `submit_after_typing`, persisted, default `false`) is passed as `insert.submit:true` only to the extension backend and only when `delivery:"browser"`. If the extension is not connected, refuses, or times out and the router falls back to the clipboard, nothing is submitted. The clipboard backend ignores it.

## Phase 3 additions: in-page panel and optional camera preview
- `set` key `preview` (bool, extension -> app): the panel asks for camera preview frames. The app honours it **only** if the user turned on "Allow the browser panel to show my camera" in Settings (`allow_preview`, persisted, **default OFF**); otherwise it keeps `preview:false`.
- `state` gains `preview_allowed:bool` (the app-side switch) and `preview:bool` (frames are being streamed right now).
- **Frames** are app -> client **binary** WebSocket messages, each one a complete JPEG (starts with `FF D8`): at most 360 px wide, quality about 65, at most 30 frames per second (`PREVIEW_MAX_FPS`; the real rate is the camera's, never queued, always the newest frame), at most 128 KiB, mirrored exactly like the app's own preview (respects the Mirror setting), no landmarks drawn. A frame is skipped (never queued) while the socket still has unsent data (back-pressure). Streaming starts only when `allowed && requested`, and stops on `set preview false`, app switch turned off, disconnect, or the camera stopping. The app sends nothing else in binary; the client ignores binary messages it does not understand and never sends binary.
- Frames never leave 127.0.0.1, are never stored, logged or forwarded anywhere except to the panel's `<img>`/canvas in the page the user enabled; the panel shows a clear "camera preview is on" indicator.
- The in-page panel (content script, shadow DOM, top frame only, enabled sites only) uses the existing `cmd`/`set`/`state` messages; it adds no other message types. The background relays `state` and frames to the panel and the panel's commands to the app.

## Phase 3b additions: the browser owns the camera (camera sharing)
Why: a webcam can be opened by one program at a time on Linux. With this mode the **browser** opens the camera (Chrome lets Meet and the extension share it) and streams frames to the app; the app does NOT open the physical camera, so nothing else on the computer is blocked.
- App-side authority: setting `allow_browser_camera` (Settings tick "Let the browser provide the camera", persisted, **default OFF**) and setting `camera_source` (`"local"` default | `"browser"`, persisted). The app only switches to `"browser"` if `allow_browser_camera` is on and a client is connected; otherwise it stays `"local"` and corrects the client with a `state`.
- `set` key `camera_source` (`"local"|"browser"`, extension -> app): the panel's "Use the browser's camera" switch. The app answers with a `state` (forced, even if unchanged).
- `state` gains `camera_source`, `browser_camera_allowed:bool` (the app tick), `camera_stream:bool` (browser frames are arriving now, i.e. last frame < 2 s ago).
- **Client -> app binary frames** (new; before this the client never sent binary): each binary message is one complete JPEG (starts with `FF D8`) of the raw, **un-mirrored** camera image, at most 640x480 and 256 KiB, quality about 70, target 30 fps. The server raises its incoming binary limit to 256 KiB (text frames stay capped at 64 KiB). Binary frames are ignored unless `camera_source == "browser"`, the client is authenticated, and the bytes start with `FF D8`. Frames are decoded in memory, never stored or logged.
- The client captures only while `state.camera_source == "browser"`, from the top-frame panel of ONE tab (the background picks the tab where the user turned the switch on; a second tab is refused). Closing/hiding the panel, closing the tab, forgetting the computer, disconnecting or `state.camera_source == "local"` stops the capture and releases the camera.
- In browser mode the app **stops sending preview frames** (app -> panel) because the panel shows its own local video directly.
- No automatic fallback: if browser frames stop (tab closed, browser gone) the app keeps `camera_source:"browser"`, shows "Waiting for the browser camera..." and does NOT reopen the physical camera. Only the user switches back (Settings or the panel's switch).

## Mirror: "Mirror my camera (like a mirror)"
One setting, one source of truth: the app's existing **Mirror** setting (Settings tick "Mirror my camera", persisted, default `true`).
- `set` key `mirror` (strict JSON boolean, extension -> app) changes that setting exactly like ticking it in Settings: it is persisted the same way, applies to the app's own preview and to the preview frames the app streams to the panel in **local** camera mode, and moves the Settings tick without a signal loop. Anything but a boolean is ignored. The app always answers with a `state`.
- `state` carries `mirror:bool` (the app's current value), pushed on every change from either side, so the app window and the panel always agree.
- Who flips what: in **local** mode the app already mirrors the frames it sends (see Phase 3), so the panel shows them as they are and must NOT flip again. In **browser**-camera mode (Phase 3b) the frames the browser sends to the app are always raw and un-mirrored (recognition needs the real, unflipped hands), so the panel applies the flip itself to what it DISPLAYS only (CSS `scaleX(-1)` on the preview canvas) while `state.mirror` is `true`. The panel's switch is shown whenever the preview or the browser camera is showing.

## Phase 4 additions: site presets and pinned box
Extension-side feature; the app only learns about it through the optional `target.via` / `target.preset` fields above. No other new message types.
- **Target priority** (per enabled site, resolved at insert time): 1) the **pinned box** of that origin, if one is stored and still found in the page; 2) the **preset chat box** of a known site (Google Meet `meet.google.com`, Microsoft Teams `teams.microsoft.com` / `teams.live.com` / `*.teams.microsoft.com`, Zoom web client `*.zoom.us`), if the site's preset switch is on and its box is found and visible; 3) the field the user last focused (Phase 2 behaviour). If none exists: `ack {ok:false, error:"no_target"}` and the app falls back to the clipboard, as before.
- **Presets** are a built-in table (`extension/content/presets.js`): per site an id, a display name, host patterns, ordered CSS selectors for the chat input and for the send button. The selectors are best-effort (those sites change their pages); a preset that no longer matches silently falls through to priority 3. The preset switch is per origin, default ON, shown in the popup only for sites that have a preset. The send-button selectors are tried first by the Phase 2 submit algorithm, then its generic heuristics.
- **Pinned box**: the panel's "Pin a box" button starts a pick mode (the element under the pointer is outlined, one click chooses it, Esc cancels; the click is swallowed so the page does not react). Only editable fields can be picked (`input` text-like, `textarea`, `contenteditable`; a `password` field only if "Allow typing into password fields on this site" is already on). A selector for it is stored per origin in `chrome.storage.local` (`pinnedBoxes[origin]`; id / aria-label / role / name / data-attribute based, structural path as a last resort; no page text is stored). "Unpin" removes it. The pin is only used on enabled sites and never leaves the extension.
- Rules 2-5 under "Insertion rules" (password confirmation, no auto-submit unless `submit:true`, read-back verification) apply unchanged to preset and pinned targets.
