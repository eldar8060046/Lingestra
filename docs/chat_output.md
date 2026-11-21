# How text reaches the meeting chat

Lingestra never joins a meeting. The signer is already in the call with their own account. Lingestra only gets the finished sentence into the signer's chat box.

## The default: clipboard

1. The sentence is copied to the clipboard (pyperclip, with fallbacks: wl-copy / xclip / xsel on Linux, pbcopy on macOS, clip on Windows).
2. Optional countdown (`countdown_s`) so the signer can click into the chat box.
3. Lingestra presses Ctrl+V (Cmd+V on macOS) and then Enter in whatever window is focused.
4. If it cannot press keys (Wayland, macOS without Accessibility permission, no display), it stops after step 1 and says "copied; press Ctrl/Cmd+V". This still counts as success.

Risk: keystrokes go to the focused window, so use the countdown and keep the meeting chat focused. Set `press_enter=False` to review before sending.

## Optional note: how sure I was and how fast

Off by default. On the Talk screen, **Add how sure I was and how fast** can be set to **Off**, **New line** or **After the message**. Everyone in the meeting sees the note, because it becomes part of the text that is pasted.

The note is `(confidence 87%, latency 140 ms)`:
- confidence is the average over the words of that message (0-100%, a word you picked yourself counts as 100%);
- latency is the average processing time per word in whole milliseconds (words without a measurement are ignored);
- a part with no value is left out, and if both are missing nothing is added. An empty message never gets a note.

Examples (`New line` / `After the message`):

```
Mother Father
(confidence 87%, latency 140 ms)

Mother Father (confidence 87%, latency 140 ms)
```

Only the words that are really in the message count (after Undo last word, Clear, Skip, Retry or picking a suggestion). The message shown on screen stays without the note. The choice is saved and applies at once. The note is built in `lingestra/output/message.py`; `lingestra/output/router.py` (`DeliveryRouter`) formats the text and hands it to the delivery backend (today only the clipboard sender).

## Experimental: Playwright

Drives a browser the signer logs into (persistent profile in the app data folder), finds the chat box by its accessible role and label, fills it, sends, and checks the box emptied. One retry, then it falls back to the clipboard. It is **EXPERIMENTAL and has not been tested against a live call**. Meeting sites can change their pages and their terms may restrict automation, so it is opt-in only.

## Why not an official API or bot?

Found in research:
- **Zoom**: the Meeting SDK policy forbids bots/automated participants in meetings.
- **Google Meet**: the REST API has no endpoint for sending chat messages.
- **Microsoft Teams**: bots cannot use the meeting chat in the way we need.

So the portable route is "type as the user", i.e. the clipboard.

## Fallback order

1. Playwright (only if the user chose it and it is installed)
2. Clipboard + simulated paste/Enter
3. Clipboard only (user presses Ctrl/Cmd+V)
4. Failure message in the dashboard (no clipboard tool found), with the text still shown on screen

The dashboard copies through the desktop's own (Qt) clipboard first and falls back to pyperclip / wl-copy / xclip / xsel / pbcopy / clip.

Message text is never written to INFO logs.

## Browser extension (Phase 2)

Instead of pasting, Lingestra can type a finished message straight into the chat box in your browser.
It needs the Lingestra browser extension. The wire format is in `extension_protocol.md`.

- **Enable:** Settings > "Browser connection" > "Allow a browser extension to connect". It is **off by default**.
  When on, the app listens on `127.0.0.1` port 47615 only (this computer, never the network) and accepts
  connections from browser extensions only.
- **Pair:** with the switch on, Settings shows a 6-digit code (valid 5 minutes, works once). In the extension
  choose Pair and type it. Five wrong tries lock pairing for a minute. "New code" makes a fresh one.
  The app keeps only a hash of the pairing key; "Forget all browsers" removes every paired browser.
- **Delivery:** on the Talk screen, "Where should my message go?" has two buttons, **Clipboard** (as before)
  and **Browser**. The choice is saved and takes effect straight away.
- **Fallback:** if the browser is not connected, there is no usable text field, or the extension does not
  confirm within 2.5 seconds, the message is copied to the clipboard instead, exactly like Clipboard mode.
- The extension never presses Enter: you still send the message yourself. Message text is never logged.
