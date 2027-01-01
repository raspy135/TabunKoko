<div align="center">

<img src="assets/header.svg" alt="TabunKoko" width="820">

### Look, press Right Alt, press the letter. Clicked.

**TabunKoko** (多分ココ, "probably here") puts click hints only where you're looking.<br>It works with an ordinary webcam and saves you all those little trips to the mouse.

<a href="../../releases"><img alt="release: v0.1.3" src="https://img.shields.io/badge/release-v0.1.3-f5d758?style=flat-square&labelColor=14110a"></a> <a href="licenses/THIRD_PARTY_NOTICES.md"><img alt="license: non-commercial" src="https://img.shields.io/badge/license-non--commercial-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="Windows: 10 / 11" src="https://img.shields.io/badge/Windows-10_%2F_11-f5d758?style=flat-square&labelColor=14110a"> <img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-f5d758?style=flat-square&labelColor=14110a&logo=python&logoColor=f5d758"> <img alt="camera: any webcam" src="https://img.shields.io/badge/camera-any_webcam-f5d758?style=flat-square&labelColor=14110a"> <a href="https://github.com/ut-vision/UniGaze"><img alt="eye tracking: UniGaze" src="https://img.shields.io/badge/eye_tracking-UniGaze-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="runs: 100% on your PC" src="https://img.shields.io/badge/runs-100%25_on_your_PC-f5d758?style=flat-square&labelColor=14110a">

[**Download**](../../releases) · [Get started](#get-started) · [Troubleshooting](#troubleshooting) · [Calibration](#calibration)

</div>

---

## How it works

| 1. Look | 2. Right Alt | 3. Press the letter |
|:---:|:---:|:---:|
| at the thing you<br>want to click | letters appear only<br>around your gaze | always just one letter,<br>and it clicks |

A webcam can't tell exactly which button you're looking at, so TabunKoko doesn't pretend to know. **Your eyes narrow it down to "probably around here", and one key picks the target.**

Press <kbd>Right Alt</kbd> again to rescan, or <kbd>Esc</kbd> to cancel. It works across Windows, not only in the browser.

### Switch windows by looking

Look at a window behind the current one and **hold <kbd>Right Alt</kbd>** for half a second. It comes to the front. The window you're already in never counts, so a corner of the other one is enough.

### More than a click

Hold <kbd>Shift</kbd> while you press the letter and a short list opens instead: **right-click, double-click, drag, move the window**. Choose with <kbd>↑</kbd> <kbd>↓</kbd> and press <kbd>Enter</kbd>.

- **Drag and move the window:** an outline follows your eyes. Look where it should go, adjust with the arrow keys if you like, and press <kbd>Enter</kbd>.
- **No title bar?** Many apps can be moved by an empty spot you can't see. A letter appears there too, and its list can also move the window left, right or to the middle without changing its size.

### Scroll without the mouse

Press <kbd>Right Alt</kbd>, then <kbd>↑</kbd> or <kbd>↓</kbd> instead of a letter. What you're looking at scrolls, even in a window that isn't active. Hold the key to keep going. <kbd>Esc</kbd> or any other key ends it.

## Get started

1. Download **TabunKoko-win64.zip** from [Releases](../../releases), right-click it and choose "Extract All"
2. Double-click **Start.cmd** (no Python needed)
3. Press **Calibrate** once and follow the dots, about 55 seconds. When the header says "Ready", you're set
4. Press **Practice** to try clicking, switching windows and scrolling by eye, one at a time

> [!TIP]
> Hints may land a little off right after calibration. TabunKoko learns from where you click and corrects itself as you use it.

You need 64-bit Windows 10 or 11 and a webcam. The hotkey, GPU use and gaze settings are all in the main window.

## Troubleshooting

| What you see | What to do |
|---|---|
| "Windows protected your PC" | Choose "More info", then "Run anyway". It appears because the app isn't signed |
| "Can't see your face" | Check where your camera is pointing |
| It uses the wrong camera, or "No camera" | Open the settings (the gear icon), go to the Camera tab and choose your camera. If it's already chosen, close other apps that use it |
| Letters show up in the wrong place | Keep using it for a bit, or calibrate again |

## Privacy

Camera video and screen images are **processed only on your PC and are never saved or sent**. The app makes no network connections while it runs.

To update, quit TabunKoko, extract the new ZIP and start it. Your settings and calibration are kept.

To uninstall, delete the folder and `%LOCALAPPDATA%\TabunKoko`, where your settings and calibration are. If the folder's path contains non-English characters, TabunKoko also copies about 16 MB of recognition files to `C:\ProgramData\TabunKoko`, so delete that too.

## Calibration

You look at 25 points in random order, plus up to 4 extra checks around any that were off. Then you look at and click 4 points on your normal screen. You can move your head naturally.

- Only numbers are saved, in `gaze_unigaze.json`. No images.
- **Several monitors (experimental).** Press Calibrate and choose a monitor. Each one is calibrated on its own, and the app works out which one you're looking at. Skip the ones you don't need. I only have one monitor, so this was tested with simulated ones: please tell me how it goes.
- When your posture changes, the app corrects the shift using your normal mouse clicks and hint clicks, stored as numbers in `gaze_unigaze_drift.json`.
- To fix a shift right away, look at the cursor during "Test gaze" and press <kbd>Space</kbd>.

## License

TabunKoko is free for **non-commercial use only**. The gaze model, [UniGaze](https://github.com/ut-vision/UniGaze), doesn't allow commercial use, so you can't use TabunKoko commercially or sell it. Buttons are detected with [AetherUI](https://github.com/minpeter/aether) (Apache-2.0). Terms and authors are in [THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).

<details>
<summary><b>Run from source</b></summary>

<br>

The ZIP is all you need for normal use. To run the code you need 64-bit Windows and Python 3.11.

1. The two models aren't in this repository. Copy the `models` folder from the release ZIP into this folder
2. Run `Start.cmd`. The first run installs the required packages, and that is the only time it goes online

The app starts from `shortcuts.py`. To run the tests and build the ZIP:

```
.venv\Scripts\python.exe -m unittest
.venv\Scripts\python.exe build_portable.py --zip
```

</details>
