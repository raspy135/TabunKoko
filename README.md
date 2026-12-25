<div align="center">

<img src="assets/header.svg" alt="TabunKoko" width="820">

### Look, press Right Alt, press the letter. Clicked.

**TabunKoko** (多分ココ, "probably here") puts click hints only where you're looking.<br>It works with an ordinary webcam and saves you all those little trips to the mouse.

<a href="../../releases"><img alt="release: v0.1.2" src="https://img.shields.io/badge/release-v0.1.2-f5d758?style=flat-square&labelColor=14110a"></a> <a href="licenses/THIRD_PARTY_NOTICES.md"><img alt="license: non-commercial" src="https://img.shields.io/badge/license-non--commercial-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="Windows: 10 / 11" src="https://img.shields.io/badge/Windows-10_%2F_11-f5d758?style=flat-square&labelColor=14110a"> <img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-f5d758?style=flat-square&labelColor=14110a&logo=python&logoColor=f5d758"> <img alt="camera: any webcam" src="https://img.shields.io/badge/camera-any_webcam-f5d758?style=flat-square&labelColor=14110a"> <a href="https://github.com/ut-vision/UniGaze"><img alt="eye tracking: UniGaze" src="https://img.shields.io/badge/eye_tracking-UniGaze-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="runs: 100% on your PC" src="https://img.shields.io/badge/runs-100%25_on_your_PC-f5d758?style=flat-square&labelColor=14110a">

[**Download**](../../releases) · [Get started](#get-started) · [Troubleshooting](#troubleshooting) · [Hand gestures](#bonus-hand-gestures)

</div>

---

## How it works

| 1. Look | 2. Right Alt | 3. Press the letter |
|:---:|:---:|:---:|
| at the thing you<br>want to click | letters appear only<br>around your gaze | always just one letter,<br>and it clicks |

A webcam can't tell exactly which button you're looking at, so TabunKoko doesn't pretend to know. **Your eyes narrow it down to "probably around here", and one key picks the target.**

Press <kbd>Right Alt</kbd> again to rescan, or <kbd>Esc</kbd> to cancel. It works across Windows, not only in the browser.

## Get started

1. Download **TabunKoko-win64.zip** from [Releases](../../releases), right-click it and choose "Extract All"
2. Double-click **Start.cmd** (no Python needed)
3. Press **Calibrate** once and follow the dots, about 55 seconds. When the header says "Ready", you're set

> [!TIP]
> Hints may land a little off right after calibration. TabunKoko learns from where you click and corrects itself as you use it.

You need 64-bit Windows 10 or 11 and a webcam. The hotkey, GPU use and gaze settings are all in the main window.

## Troubleshooting

| What you see | What to do |
|---|---|
| "Windows protected your PC" | Choose "More info", then "Run anyway". It appears because the app isn't signed |
| "Can't see your face" | Check where your camera is pointing |
| Letters show up in the wrong place | Keep using it for a bit, or calibrate again |

## Privacy

Camera video and screen images are **processed only on your PC and are never saved or sent**. The app makes no network connections while it runs.

To uninstall, delete the folder. If its path contains non-English characters, TabunKoko also copies about 16 MB of recognition files to `C:\ProgramData\TabunKoko`, so delete that too.

## Bonus: hand gestures

You can also switch windows by swiping your hand in front of the camera. Gestures are off until you turn them on.

<details>
<summary><b>Show the details</b></summary>

<br>

Turn gestures on or off with the button at the top right of the main window or <kbd>F8</kbd> (the button is yellow while they're on). <kbd>F9</kbd> pauses them. In the settings (the gear icon), choose your hand in the Gestures tab, and set up the preview and ignore zones in the Camera tab. "Test switch" tries a window switch without using your hand.

**Switch windows.** Relax your fingers, then swipe left or right with your index finger extended or your hand open.

- Windows come in Alt+Tab order: most recently used first, minimized ones included. The first swipe goes to the same window as a single Alt+Tab, whichever way you swipe.
- The order stays fixed while you keep swiping, and swiping back returns you to where you came from. After A→B→C→D, swiping back gives D→A→B→C.
- After about 5 seconds without a swipe, the next one starts again from the current Alt+Tab order, as if you had released Alt.

**Jump to a text field.** Hold up only your index and middle fingers for about 0.36 seconds to focus an editable field in the current app. Relax your fingers and repeat for the next field. The app has to expose its fields through Windows UI Automation.

**Gaze pointer.** Open your other hand (the left one by default) and hold it still for about 0.3 seconds.

- The cursor jumps to where you're looking. Move your open hand to fine-tune it like a touchpad: slow for precision, fast for distance.
- The clickable item under or next to the cursor gets a blue outline. Pinch your thumb and index finger to click it.
- Look clearly somewhere else for 0.5 seconds and the cursor jumps again, but not while your hand is moving.
- Close or lower your hand to stop. Without calibration, it still works as a hand-only pointer.

**Calibration.** You look at 25 points in random order, plus up to 4 extra checks around any that were off. Then you look at and click 4 points on your normal screen. You can move your head naturally.

- Only numbers are saved, in `gaze_unigaze.json`. No images.
- **Several monitors (experimental).** Press Calibrate and choose a monitor. Each one is calibrated on its own, and the app works out which one you're looking at. Skip the ones you don't need. I only have one monitor, so this was tested with simulated ones: please tell me how it goes.
- When your posture changes, the app corrects the shift using your normal mouse clicks and hint clicks, stored as numbers in `gaze_unigaze_drift.json`.
- To fix a shift right away, look at the cursor during "Test gaze" and press <kbd>Space</kbd>.

**Good to know**

- Gestures are ignored while you type and for about 0.5 seconds after the last key. Relax your hand once and they work again.
- After a window switch or field jump, a small message appears at the bottom of the screen and the target flashes with a blue outline. It never takes focus or blocks clicks.
- Either side of your hand works. Left and right are judged from the mirrored preview.
- Results depend on how windows overlap and how well each app supports accessibility.

</details>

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
