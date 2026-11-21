# Lingestra

> Turns sign language into text, on your own computer.

## What it does

- Reads signs from your webcam and shows the text live.
- Asks you to pick the right word when it is not sure.
- Copies your finished message to the clipboard, or types it into the chat box of a web meeting (for example Google Meet, Zoom or Teams in a browser) with the browser extension.
- Can show a small control panel on the meeting page, so you can keep Lingestra in the background. The panel can also show an optional camera preview.
- Lets you teach it new signs.
- Runs entirely on your computer. No bot joins the meeting, and your video never leaves your computer.

You can also add a short note to each message with how sure Lingestra was and how fast it worked. This is off by default.

## Before you start

- Python 3.10, 3.11 or 3.12. Lingestra was developed on Python 3.12.
- A webcam.
- A few GB of free disk space for the packages.
- An internet connection for the one-time install.

## Install

1. Open a terminal in the Lingestra folder.
2. Create a virtual environment called `.venv`, then turn it on.

| Step | Linux | macOS | Windows (PowerShell) |
| --- | --- | --- | --- |
| Create | `python3 -m venv .venv` | `python3 -m venv .venv` | `py -m venv .venv` |
| Turn on | `source .venv/bin/activate` | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |

On Windows Command Prompt, use `.venv\Scripts\activate.bat` instead.

3. Update pip, then install the packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `requirements.txt` file also includes `pytest`. That is fine, and you do not need to do anything with it.

## Run

After you turn on the virtual environment, start Lingestra with:

```bash
python -m lingestra.app
```

Lingestra uses the demo model in the `models/` folder and your default webcam. Allow camera access if your system asks. macOS and Windows will ask.

To see the other options, run:

```bash
python -m lingestra.app --help
```

## Use it in a web meeting (optional)

1. Install and connect the browser extension. Follow [extension/README.md](extension/README.md).
2. Pair it with Lingestra using the 6-digit code from **Settings > Browser connection**.
3. On the **Talk** tab, choose **Browser** under **Where should my message go?**

## Troubleshooting

- **Camera is busy:** close other apps that use the camera, or turn on the browser camera option in **Settings**.
- **Linux window does not open and the error mentions `xcb`:** run `sudo apt install libxcb-cursor0` (Debian and Ubuntu).
- **macOS cannot see the camera:** allow Terminal (or your code editor) under **System Settings > Privacy & Security > Camera**.
