<div align="center">

<img src="assets/header.svg" alt="TabunKoko" width="820">

### Look, press Right Alt (or speak), press the letter. Clicked.

**TabunKoko** (多分ココ, "probably here") puts click hints only where you're looking — and now combines gaze & keyboard hints with **local CPU TTS**, **Haas-ja STT voice button/keyboard/mouse control**, a **Julietta recursive-learning compact VLM**, and **`hakua-memory` Ebbinghaus consolidation & contradiction detection**.

<a href="../../releases"><img alt="release: v0.2.0" src="https://img.shields.io/badge/release-v0.2.0-f5d758?style=flat-square&labelColor=14110a"></a> <a href="licenses/THIRD_PARTY_NOTICES.md"><img alt="license: non-commercial" src="https://img.shields.io/badge/license-non--commercial-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="Windows: 10 / 11" src="https://img.shields.io/badge/Windows-10_%2F_11-f5d758?style=flat-square&labelColor=14110a"> <img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-f5d758?style=flat-square&labelColor=14110a&logo=python&logoColor=f5d758"> <img alt="camera: any webcam" src="https://img.shields.io/badge/camera-any_webcam-f5d758?style=flat-square&labelColor=14110a"> <a href="https://github.com/ut-vision/UniGaze"><img alt="eye tracking: UniGaze" src="https://img.shields.io/badge/eye_tracking-UniGaze-f5d758?style=flat-square&labelColor=14110a"></a> <img alt="runs: 100% on your PC" src="https://img.shields.io/badge/runs-100%25_on_your_PC-f5d758?style=flat-square&labelColor=14110a">

[**Releases**](../../releases) · [Get started](#get-started) · [Voice, Mouse & Keyboard](#voice-mouse--keyboard-v020) · [Julietta VLM & hakua-memory](#julietta-recursive-vlm--hakua-memory) · [Hand gestures](#bonus-hand-gestures) · [License](#license)

</div>

---

## How it works

| 1. Look | 2. Right Alt (or speak) | 3. Press the letter (or say the button name) |
|:---:|:---:|:---:|
| at the thing you<br>want to click | letters focus on buttons &<br>toggle switches around your gaze | one key or spoken label<br>clicks and confirms by voice |

A webcam can't tell exactly which button you're looking at, so TabunKoko doesn't pretend to know. **Your eyes narrow it down to "probably around here", and one key — or your voice — picks the target.**

- **Button & toggle-switch priority**: UI Automation `Button`, `CheckBox`, `ToggleSwitch` (`IsTogglePatternAvailable`), `RadioButton`, `SplitButton`, `ComboBox`, `TabItem`, and `MenuItem` controls are prioritized over scattered plain text and OpenCV backup blobs.
- Press <kbd>Right Alt</kbd> again to rescan, or <kbd>Esc</kbd> to cancel. It works across Windows, not only in the browser.

## Get started

1. Download the release package or clone this repository (64-bit Windows 10/11 + Python 3.11 + webcam)
2. Double-click **Start.cmd** (or **TabunKoko.vbs**)
3. Press **Calibrate** once and follow the dots (~55 seconds). When the header says **Ready**, you're set

> [!TIP]
> Hints may land a little off right after calibration. TabunKoko learns from where you click and corrects itself as you use it.

The hotkey, GPU use, gaze settings, **Voice feedback (CPU TTS)**, **Voice commands (STT)**, and **Julietta VLM recursive learning** toggles are all in the main window.

---

## Voice, Mouse & Keyboard (v0.2.0)

TabunKoko includes an optional, interface-only voice bridge ([`voice_bridge.py`](voice_bridge.py)) with **zero bundled voice binaries or weights**:

- **CPU TTS feedback**: powered by [`zapabob/irodori-CPU-windows`](https://github.com/zapabob/irodori-CPU-windows) (`irodori-cpu-worker.exe --low-memory --precision int8`, JSON Lines protocol 4) with an in-memory WAV phrase cache and non-blocking Windows `winsound` playback.
- **Live STT button clicking**: captures 16 kHz PCM from the default Windows microphone via Win32 `winmm.dll` with adaptive noise-floor VAD and delegates each utterance to **`irodori-cpu-say.exe listen`** using **Haas-ja v1.5** (`haas-ja-v1.5:q4_k`).
- **External `speech.cpp` oracle**: [`nyosegawa/speech.cpp`](https://github.com/nyosegawa/speech.cpp) (`speech.exe`) is referenced strictly as an external executable (`$IRODORI_SPEECH_EXE`, `$SPEECH_CPP_EXE`, or `PATH`) — never bundled in this repository.

### Supported voice commands (Japanese / English)

| Action | Examples |
|---|---|
| Click displayed button directly | `保存を押して` / `設定` / `キャリブレーション` / `Click Settings` |
| Trigger / rescan gaze click hints | `ここ` / `多分ここ` / `ヒント` / `click` |
| Pick open hint by letter, number, or label | `A` / `エー` / `1番` / `決定` / displayed button label |
| Mouse actions (at gaze / cursor) | `右クリック` / `ダブルクリック` / `下にスクロール` / `上にスクロール` |
| Keyboard & shortcuts | `コピー` / `貼り付け` / `元に戻す` / `全選択` / `エンター` / `タブ` / `バックスペース` / `次のタブ` / `前のタブ` / `タブを閉じる` |
| Unicode text typing | `こんにちはと入力` / `テストって打って` |
| Window & field navigation | `次のウィンドウ` / `前` / `入力欄` / `ジェスチャー` / `キャンセル` |
| VLM & memory | `おまかせ` (run Julietta VLM) / `記憶定着` (run `hakua-memory` sleep consolidation) |

### Oracle verification CLI

Compare `irodori-cpu` CPU TTS output against external `speech.cpp` and verify round-trip transcription via `irodori-cpu-say listen` (`Haas-ja v1.5`):

```powershell
python voice_bridge.py --oracle-check "保存を押しました"
```

---

## Julietta Recursive VLM & `hakua-memory`

- **Recursive-Learning Compact VLM** ([`julietta_vlm.py`](julietta_vlm.py)):
  - Built on [`zapabob/Julietta`](https://github.com/zapabob/Julietta) (`pip install julietta`, CUDA or CPU).
  - Encodes a `48×48` screen crop around gaze/cursor (`4×4` patches) + UTF-8 intent bytes through a **3-step weight-shared recursive TransformerBlock** (~295K parameters, ~7.5 ms inference on RTX 3080 CUDA) with multi-head decoders for mouse/keyboard action class, normalized `(dx, dy)` target coordinates, and shortcut key.
  - Includes `DesktopInputExecutor` (Win32 `SendInput`) for mouse and Unicode keyboard execution.
  - Continually updates from live clicks and voice/keyboard demonstrations into `julietta_vlm.npz`.
- **Ebbinghaus Memory Consolidation & Contradiction Detection** ([`vlm_memory.py`](vlm_memory.py)):
  - Built on [`zapabob/hakua-memory`](https://github.com/zapabob/hakua-memory) (`pip install hakua-memory`).
  - Persists UI action episodes in SQLite Ebbinghaus memory + Semantic Graph (`CompositeMemory`) and runs `sleep()` consolidation periodically, on shutdown, or on `"記憶定着"`.
  - Detects `action_conflict`, `key_conflict`, and `spatial_conflict` against consolidated habits: single conflicting misclicks are downweighted (1 gentle step), while repeated user corrections supersede the old policy (4 steps).

Both `julietta` and `hakua-memory` are optional; if absent, TabunKoko runs normally without them.

---

## Bonus: hand gestures

You can also switch windows by swiping your hand in front of the camera. Gestures are off until you turn them on (`F8` or the top-right button; `F9` pauses).

<details>
<summary><b>Show the details</b></summary>

<br>

- **Switch windows**: relax your fingers, then swipe left or right with your index finger extended or hand open (Alt+Tab order, or spatial position in Settings).
- **Jump to a text field**: hold up only your index and middle fingers for ~0.36 s to focus an editable UI Automation field.
- **Gaze pointer**: open your other hand and hold still for ~0.3 s to jump the cursor to your gaze, move to fine-tune, and pinch thumb + index to click.
- **Multi-monitor calibration (experimental)**: press Calibrate and choose each monitor you want calibrated.

</details>

## Privacy

Camera video, microphone audio, and screen images are **processed locally on your PC and are never sent to external servers**.

To uninstall, delete the folder (and `C:\ProgramData\TabunKoko` if the install path contained non-ASCII characters).

## Troubleshooting

| What you see | What to do |
|---|---|
| "Windows protected your PC" | Choose "More info" → "Run anyway" (the app is unsigned) |
| "Can't see your face" | Check where your camera is pointing |
| Letters show up in the wrong place | Keep using it for a bit, or calibrate again |
| Voice commands don't trigger | Check the bottom status bar for `🎤 録音中…` / `🎤 認識中…` and verify `$IRODORI_SPEECH_EXE` + `irodori-cpu-say.exe` |

## Run from source

Requires 64-bit Windows 10/11 and Python 3.11:

1. Place `unigaze_b16_joint_fp16.onnx` and `aether-v6-nano.onnx` into `models/` (from the upstream release ZIP).
2. Run `Start.cmd` (creates `.venv` and installs `requirements.txt` on first run).
3. Optional voice & VLM extras:
   ```powershell
   pip install julietta hakua-memory
   ```
   Place `irodori-cpu-worker.exe` and `irodori-cpu-say.exe` in `bin/irodori/`, set `IRODORI_SPEECH_EXE` to your external `speech.exe`, and obtain `Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf` and `Haas-629M-ja-v1.5-Q4_K.gguf` separately.
4. Run tests and build the portable ZIP:
   ```powershell
   .venv\Scripts\python.exe -m unittest discover -v
   .venv\Scripts\python.exe build_portable.py --zip
   ```

## License

TabunKoko is free for **non-commercial use only**. The gaze model, [UniGaze](https://github.com/ut-vision/UniGaze), does not allow commercial use. Buttons are detected with [AetherUI](https://github.com/minpeter/aether) (Apache-2.0).

Optional external tools and packages (`irodori-cpu` Apache-2.0, `Irodori-TTS` MIT + ethical restrictions, `speech.cpp` & `ggml` MIT, `Haas-ja` Apache-2.0, `Silero VAD` MIT, `Julietta` MIT, `hakua-memory` MIT) are **not bundled** in this repository or its release ZIP. Full licences, copyrights, and model ethical notices are in [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).
