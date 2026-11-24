# Lingestra browser extension

The Lingestra browser extension puts Lingestra's text into a chat box or text field on a web page. It also adds a small control panel on the page, so you can keep Lingestra in the background during a call. Nothing happens on a site until you turn it on for that site.

Everything stays on your computer. The extension only talks to Lingestra running on this computer.

## Install

These steps are the same on Linux, macOS and Windows.

1. Open the extensions page:
   - Chrome, Brave: `chrome://extensions`
   - Edge: `edge://extensions`
2. Turn on **Developer mode**.
3. Click **Load unpacked**.
4. Choose this `extension` folder (the one that contains `manifest.json`).

For Firefox, open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on**, and pick `extension/manifest.json`. Firefox is not fully tested yet.

## Connect it to the app

1. Start Lingestra.
2. In Lingestra, open **Settings > Browser connection** and turn on **Allow a browser extension to connect**.
3. Click the Lingestra icon in your browser toolbar. Type the 6-digit pairing code and press **Connect**. The code is valid for 5 minutes.
4. Open your meeting page, click the Lingestra icon again, and tick **Enable on this site**.
5. The Lingestra panel appears on the page.
6. In Lingestra, on the **Talk** tab, choose **Browser** under **Where should my message go?**

## Optional settings

Each of these is off by default.

- **Press Send for me after typing:** Lingestra presses Send for you. Everyone in the call sees the message at once.
- **Allow the browser panel to show my camera:** turn this on in Lingestra's Settings, then turn on **Show my camera** in the panel.
- **Let the browser provide the camera:** turn this on in Lingestra's Settings, then turn on **Use the browser's camera for Lingestra** in the panel. Only one browser tab can use the camera at a time.
- **Mirror my camera:** flips the camera picture, like a mirror. You can find it in Lingestra's Settings and in the panel.

## Presets and pinned box

Lingestra decides where to type in this order:

1. **Your pinned box**, if you pinned one on this site.
2. **The built-in chat box** of a known site, if it is on and can be found. Google Meet, Microsoft Teams and the Zoom web client have one. These are best-effort: the sites change their pages, and a box that is not found is simply skipped.
3. **The box you last clicked.**

To pin a box, open your page and press **Pin a box** in the Lingestra panel. Move the pointer over the box you want (it is outlined), then click it. Press **Esc** to cancel. The click does not reach the page. Password boxes can only be pinned if you already allowed typing into password fields on that site.

Press **Unpin** in the panel or in the Lingestra popup to go back to the normal behaviour. The pinned box is remembered for this site, only in your browser.

For sites with a built-in chat box, the popup has a switch **Use the built-in ... chat box** (on by default). Turn it off to type only into the box you click or pin.
