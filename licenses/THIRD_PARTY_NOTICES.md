# Third-party notices / 同梱物のライセンス

TabunKoko is free and for **non-commercial use only**, because the gaze model below allows only that.
TabunKoko は無料で、**非商用でのみ**使えます（同梱の視線モデルの条件です）。

The authors of these works do not endorse TabunKoko and are not connected with it.
下記の作者は TabunKoko とは無関係で、推奨や保証をしているわけではありません。

## Models / モデル

### UniGaze — `models/unigaze_b16_joint_fp16.onnx`

- Authors: Jiawei Qin, Xucong Zhang, Yusuke Sugano
- Source: https://github.com/ut-vision/UniGaze (model `unigaze_b16_joint`)
- License: ModelGo Attribution-NonCommercial-ResponsibleAI License, Version 2.0 (MG-NC-RAI-2.0), see [UniGaze-LICENSE.txt](UniGaze-LICENSE.txt) (the May 2025 text from the UniGaze repository; its README links to https://github.com/Xtra-Computing/ModelGo/blob/main/MGL/V2/MG-BY-NC-RAI/LICENSE)
- **MODIFIED on 2026-12-21**: the original PyTorch weights were converted to ONNX and to 16-bit floating point (FP16) for TabunKoko. The model was not retrained.
  **2026-12-21 に改変**: 元の PyTorch 重みを ONNX 形式・16ビット浮動小数点 (FP16) に変換しました。再学習はしていません。
- `gaze.py` also uses six points of the 3D face model from the same project.
- The licence forbids commercial use and lists further prohibited uses in section 2.2(c). They apply to everyone who uses or passes on this model.
- Paper: Qin, Zhang, Sugano, "UniGaze: Towards Universal Gaze Estimation via Large-scale Pre-Training", WACV 2026, https://arxiv.org/abs/2502.02307

### AetherUI v6 Nano — `models/aether-v6-nano.onnx`

- Copyright 2026 minpeter
- Source: https://github.com/minpeter/aether, https://huggingface.co/minpeter/aether
- License: Apache License 2.0, see [AetherUI-LICENSE.txt](AetherUI-LICENSE.txt)
- Unmodified / 改変なし

### MediaPipe face and hand models — inside `python/Lib/site-packages/mediapipe`

- Copyright The MediaPipe Authors (Google), Apache License 2.0
- Unmodified / 改変なし

## Optional external voice tools & models (not bundled) / 任意の外部音声ツール・モデル（非同梱）

`voice_bridge.py` is an interface-only integration. **No voice binaries (`irodori-cpu-worker`, `irodori-cpu-say`, `speech.exe`) and no voice model weights are bundled in this repository or its release ZIP.** Users who enable optional CPU TTS or STT obtain them separately under their respective licences below; if absent, TabunKoko runs normally without voice features.

`voice_bridge.py` はインターフェース連携のみを行います。**音声バイナリおよび音声モデル重みは本リポジトリにもリリース ZIP にも一切同梱しません。** 音声機能を利用する場合は、各ライセンス・利用条件を確認のうえ利用者が別途用意してください（未導入でも TabunKoko 本体は通常どおり動作します）。

### irodori-cpu / irodori-CPU-windows (optional external CPU TTS & `listen` CLI)

- Source: https://github.com/nyosegawa/irodori-cpu, https://github.com/zapabob/irodori-CPU-windows
- License: Apache License 2.0
- Not bundled / 非同梱

### Irodori-TTS-v5-Small-PDD-4step (optional external TTS model)

- Source: https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step (PDD-distilled from https://huggingface.co/Aratako/Irodori-TTS-v5-Small; codec `Aratako/Semantic-DACVAE-Japanese-32dim` MIT fine-tuned from Meta `facebook/dacvae-watermarked` Apache-2.0; text encoder `sbintuitions/modernbert-ja-310m` MIT)
- License: MIT License + model card ethical restrictions (do not clone or impersonate any individual's voice without explicit consent; do not generate deepfakes or synthetic speech intended to mislead or spread misinformation)
- 非同梱・MIT ライセンスおよびモデルカードの倫理規定（本人の明示的同意ない声のクローン・なりすまし禁止、ディープフェイク・誤情報生成禁止）が適用されます。

### speech.cpp & ggml (optional external oracle / STT delegate)

- Copyright (c) 2026 Sakasegawa (`speech.cpp`), The ggml authors (`ggml`)
- Source: https://github.com/nyosegawa/speech.cpp, https://github.com/ggml-org/ggml
- License: MIT License
- Referenced strictly as an external executable (`$IRODORI_SPEECH_EXE`, `$SPEECH_CPP_EXE`, or `PATH`); never bundled.
- 外部実行ファイル（`$IRODORI_SPEECH_EXE` 等）として参照するのみで、同梱しません。

### Haas-ja (`haas-ja-v1.5`, optional external Japanese STT model)

- Authors: third-intelligence (GGUF packaging by sakasegawa)
- Source: https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF
- License: Apache License 2.0
- Not bundled / 非同梱

### Silero VAD (optional external voice activity detection model)

- Source: https://github.com/snakers4/silero-vad
- License: MIT License
- Not bundled / 非同梱

### Julietta (optional recursive-learning compact VLM backend)

- Source: https://github.com/zapabob/Julietta (`pip install julietta`)
- License: MIT License
- Optional Python package; not bundled in the repository. When absent, `julietta_vlm.py` still provides the Win32 keyboard/mouse executor and skips VLM training/inference cleanly.
- 任意の Python パッケージ（MIT ライセンス・リポジトリ非同梱）。未導入時は VLM 学習・推論をスキップして通常動作します。

### hakua-memory (optional Ebbinghaus memory consolidation & contradiction detection)

- Source: https://github.com/zapabob/hakua-memory (`pip install hakua-memory`)
- License: MIT License
- Optional Python package; not bundled in the repository. When absent, `vlm_memory.py` falls back to lightweight in-memory contradiction tracking without SQLite persistence.
- 任意の Python パッケージ（MIT ライセンス・リポジトリ非同梱）。未導入時は軽量なインメモリ矛盾検出のみで動作します。

## Software / ソフトウェア

The Windows ZIP contains Python 3.11 (`python/LICENSE.txt`), Tcl/Tk (`python/tcl/tk8.6/license.terms`) and the
packages below, all unmodified. Their full licence texts are in each package's folder or `.dist-info` folder
under `python/Lib/site-packages`.

<!-- packages -->
