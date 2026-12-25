"""Local CPU TTS (irodori-cpu) + speech.cpp oracle & live ASR command bridge for TabunKoko.

Architecture:
- CPU TTS: persistent ``irodori-cpu-worker.exe`` (JSON Lines protocol 4, ``--low-memory``)
  with in-memory WAV phrase caching and non-blocking Windows playback via ``winsound``.
  Falls back to ``speech.exe worker --device cpu`` if ``irodori-cpu-worker.exe`` is unavailable.
- Oracle: ``speech.exe`` (``nyosegawa/speech.cpp``) serves both as:
  1. Reference oracle for comparing ``irodori-cpu`` TTS output (duration/RMS + ASR round-trip).
  2. Live microphone Japanese/English ASR (``speech.exe asr kanaria-v1.0:q4_k --vad silero-vad --live``)
     for hands-free voice commands combined with TabunKoko's gaze + keyboard click hints.
"""
from __future__ import annotations

import base64
from collections import OrderedDict, deque
import ctypes
from ctypes import wintypes
import glob
import io
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None

HERE = os.path.dirname(os.path.abspath(__file__))
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

DEFAULT_ASR_MODEL = "haas-ja-v1.5:q4_k"
DEFAULT_VAD_MODEL = "silero-vad"


def find_irodori_worker(base_dir: str = HERE) -> str | None:
    """Locate ``irodori-cpu-worker.exe``."""
    env = os.environ.get("IRODORI_WORKER_EXE")
    if env and os.path.isfile(env):
        return env
    patterns = (
        os.path.join(base_dir, "bin", "irodori-cpu-worker.exe"),
        os.path.join(base_dir, "bin", "irodori", "irodori-cpu-worker.exe"),
        os.path.join(base_dir, "bin", "irodori", "**", "irodori-cpu-worker.exe"),
    )
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            return matches[0]
    return shutil.which("irodori-cpu-worker")


def find_irodori_say(base_dir: str = HERE) -> str | None:
    """Locate ``irodori-cpu-say.exe`` (supports ``say`` TTS and ``listen`` Haas-ja STT)."""
    env = os.environ.get("IRODORI_SAY_EXE")
    if env and os.path.isfile(env):
        return env
    patterns = (
        os.path.join(base_dir, "bin", "irodori-cpu-say.exe"),
        os.path.join(base_dir, "bin", "irodori", "irodori-cpu-say.exe"),
        os.path.join(base_dir, "bin", "irodori", "**", "irodori-cpu-say.exe"),
    )
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            return matches[0]
    return shutil.which("irodori-cpu-say")


def find_speech_exe() -> str | None:
    """Locate external ``speech.exe`` (``nyosegawa/speech.cpp``) for oracle / STT delegation.

    speech.cpp is intentionally referenced externally (not bundled inside TabunKoko).
    """
    for var in ("IRODORI_SPEECH_EXE", "SPEECH_CPP_EXE"):
        env = os.environ.get(var)
        if env and os.path.isfile(env):
            return env
    home = os.path.expanduser("~")
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = (
        os.path.join(home, ".local", "speech.cpp", "speech.exe"),
        os.path.join(home, ".local", "bin", "speech.exe"),
        os.path.join(local_app, "speech.cpp", "speech.exe") if local_app else "",
    )
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return shutil.which("speech")


def find_asr_model(base_dir: str = HERE) -> str | None:
    """Locate a local Haas-ja GGUF model file for ``irodori-cpu-say listen``."""
    env = os.environ.get("IRODORI_ASR_MODEL")
    if env and os.path.isfile(env):
        return env
    roots = [
        os.path.join(base_dir, "models"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "speech.cpp", "models"),
    ]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for pat in ("*Haas*ja-v1.5*.gguf", "*haas*ja*.gguf", "*Haas*.gguf"):
            matches = glob.glob(os.path.join(root, "**", pat), recursive=True)
            if matches:
                return sorted(matches)[0]
    return None


def find_tts_model(base_dir: str = HERE) -> str | None:
    """Locate an Irodori-TTS PDD 4-step GGUF model."""
    env = os.environ.get("IRODORI_TTS_MODEL")
    if env and os.path.isfile(env):
        return env
    roots = [
        os.path.join(base_dir, "models"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "speech.cpp", "models"),
    ]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for pat in ("*Irodori-TTS*PDD-4step*.gguf", "*irodori*pdd4*.gguf", "*Irodori-TTS*.gguf"):
            matches = glob.glob(os.path.join(root, "**", pat), recursive=True)
            if matches:
                return sorted(matches)[0]
    return None


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 48000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit signed little-endian PCM bytes in a RIFF WAVE container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def wav_rms(wav_bytes: bytes) -> tuple[float, float, int]:
    """Return ``(rms_norm, duration_sec, sample_rate)`` for a 16-bit PCM WAV buffer."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if not raw or nframes <= 0:
        return 0.0, 0.0, sr
    count = len(raw) // 2
    samples = struct.unpack(f"<{count}h", raw[: count * 2])
    mean_sq = sum(s * s for s in samples) / max(1, count)
    rms = math.sqrt(mean_sq) / 32768.0
    return rms, nframes / max(1, sr), sr


class IrodoriCPUTTS:
    """Persistent CPU TTS worker backed by ``irodori-cpu-worker.exe`` (fallback: ``speech.exe``)."""

    def __init__(
        self,
        worker_exe: str | None = None,
        model_path: str | None = None,
        speech_exe: str | None = None,
        threads: int = 4,
        low_memory: bool = True,
        precision: str = "int8",
        steps: int = 4,
        seed: int = 0,
        cache_size: int = 64,
    ):
        self.worker_exe = worker_exe if worker_exe is not None else find_irodori_worker()
        self.model_path = model_path if model_path is not None else find_tts_model()
        self.speech_exe = speech_exe if speech_exe is not None else find_speech_exe()
        self.threads = max(1, int(threads))
        self.low_memory = bool(low_memory)
        self.precision = precision
        self.steps = int(steps)
        self.seed = int(seed)
        self.cache_size = max(0, int(cache_size))

        self.sample_rate = 48000
        self.backend = None
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._req_id = 0
        self._cache: OrderedDict[str, bytes] = OrderedDict()

        self._q: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._speaking_until = 0.0
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.model_path and (self.worker_exe or self.speech_exe))

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < self._speaking_until

    def start(self) -> bool:
        if not self.available:
            self.last_error = "TTS binary or Irodori GGUF model not found"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="IrodoriCPUTTS", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._terminate_worker()
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except RuntimeError:
                pass

    def speak(self, text: str, interrupt: bool = True):
        """Queue ``text`` for asynchronous CPU TTS playback."""
        text = _clean_tts_text(text)
        if not text or not self.available:
            return
        if self._thread is None or not self._thread.is_alive():
            self.start()
        if interrupt:
            # Drop stale queued utterances so feedback always reflects the latest action.
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        self._q.put(text)

    def synthesize_wav(self, text: str) -> bytes | None:
        """Synchronously synthesize ``text`` to WAV bytes (uses cache when available)."""
        text = _clean_tts_text(text)
        if not text:
            return None
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        with self._proc_lock:
            wav_bytes = self._synth_locked(text)
        if wav_bytes and self.cache_size > 0:
            self._cache[text] = wav_bytes
            self._cache.move_to_end(text)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return wav_bytes

    def _spawn_worker_locked(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._terminate_worker_locked()
        if not self.model_path:
            return False
        candidates = []
        if self.worker_exe and os.path.isfile(self.worker_exe):
            cmd = [
                self.worker_exe, "worker", self.model_path,
                "--threads", str(self.threads),
                "--precision", self.precision,
            ]
            if self.low_memory:
                cmd.append("--low-memory")
            candidates.append(("irodori-cpu", cmd))
        if self.speech_exe and os.path.isfile(self.speech_exe):
            cmd = [
                self.speech_exe, "worker", self.model_path,
                "--device", "cpu",
                "--threads", str(self.threads),
                "--no-warmup",
            ]
            candidates.append(("speech.cpp-cpu", cmd))

        for name, cmd in candidates:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=CREATE_NO_WINDOW,
                )
                line = proc.stdout.readline().strip() if proc.stdout else ""
                if not line:
                    proc.kill()
                    continue
                msg = json.loads(line)
                if msg.get("type") == "ready":
                    model_info = msg.get("model") or {}
                    self.sample_rate = int(model_info.get("sample_rate") or 48000)
                    self._proc = proc
                    self.backend = name
                    self.last_error = None
                    return True
                proc.kill()
            except Exception as exc:
                self.last_error = f"{name}: {exc}"
        return False

    def _synth_locked(self, text: str) -> bytes | None:
        for attempt in range(2):
            if not self._spawn_worker_locked():
                return None
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._req_id += 1
            req = {
                "type": "synthesize",
                "id": f"tk-{self._req_id}",
                "text": text,
                "voice": "none",
                "seed": self.seed,
            }
            if self.backend == "irodori-cpu":
                req["steps"] = self.steps
            try:
                self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                pcm = bytearray()
                sr = self.sample_rate
                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        raise EOFError("worker closed stdout")
                    msg = json.loads(line)
                    mtype = msg.get("type")
                    if mtype == "chunk":
                        if "sample_rate" in msg:
                            sr = int(msg["sample_rate"])
                        b64 = msg.get("pcm") or msg.get("pcm_s16le") or msg.get("audio")
                        if b64:
                            pcm.extend(base64.b64decode(b64))
                    elif mtype == "end":
                        break
                    elif mtype == "error":
                        self.last_error = str(msg.get("message") or msg)
                        return None
                if pcm:
                    return pcm16_to_wav_bytes(bytes(pcm), sample_rate=sr)
                return None
            except Exception as exc:
                self.last_error = str(exc)
                self._terminate_worker_locked()
                if attempt == 1:
                    return None
        return None

    def _terminate_worker_locked(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _terminate_worker(self):
        with self._proc_lock:
            self._terminate_worker_locked()

    def _run_loop(self):
        while not self._stop.is_set():
            try:
                text = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            if text is None or self._stop.is_set():
                break
            wav_bytes = self.synthesize_wav(text)
            if not wav_bytes or self._stop.is_set():
                continue
            _, dur, _ = wav_rms(wav_bytes)
            # Mark speaking window (+0.45s acoustic tail) so live ASR ignores our own TTS.
            self._speaking_until = time.monotonic() + dur + 0.45
            if winsound is not None:
                try:
                    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_ASYNC)
                except RuntimeError as exc:
                    self.last_error = str(exc)


class SpeechCppOracle:
    """Reference oracle backed by external ``speech.cpp`` and ``irodori-cpu-say listen``."""

    def __init__(
        self,
        speech_exe: str | None = None,
        tts_model: str | None = None,
        asr_model: str | None = None,
        say_exe: str | None = None,
        threads: int = 4,
    ):
        self.speech_exe = speech_exe if speech_exe is not None else find_speech_exe()
        self.say_exe = say_exe if say_exe is not None else find_irodori_say()
        self.tts_model = tts_model if tts_model is not None else find_tts_model()
        self.asr_model_path = find_asr_model() if asr_model is None else (asr_model if os.path.isfile(asr_model) else None)
        self.asr_model = asr_model or self.asr_model_path or DEFAULT_ASR_MODEL
        self.threads = max(1, int(threads))
        self.last_asr_runner = None

    @property
    def available(self) -> bool:
        return bool(self.speech_exe and os.path.isfile(self.speech_exe))

    def transcribe_wav(self, wav_path: str) -> str:
        if not self.available:
            raise RuntimeError("external speech.exe not found (set IRODORI_SPEECH_EXE)")
        if self.say_exe and os.path.isfile(self.say_exe) and self.asr_model_path:
            cmd = [
                self.say_exe, "listen",
                self.asr_model_path,
                wav_path,
                "--speech-exe", self.speech_exe,
                "--threads", str(self.threads),
            ]
            self.last_asr_runner = "irodori-cpu-say listen"
        else:
            cmd = [
                self.speech_exe, "asr", self.asr_model,
                "--device", "cpu",
                "--threads", str(self.threads),
                wav_path,
            ]
            self.last_asr_runner = "speech.cpp asr"
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"{self.last_asr_runner} exited {res.returncode}")
        return res.stdout.strip()

    def synthesize_oracle_wav(self, text: str, out_path: str, steps: int = 4, seed: int = 0) -> float:
        if not self.available or not self.tts_model:
            raise RuntimeError("speech.exe or TTS model not found")
        t0 = time.monotonic()
        res = subprocess.run(
            [
                self.speech_exe, "tts", self.tts_model,
                "--device", "cpu",
                "--threads", str(self.threads),
                "--voice", "none",
                "--seed", str(seed),
                "-o", out_path,
                text,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        elapsed = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"speech tts exited {res.returncode}")
        return elapsed

    def verify_irodori_tts(self, tts: IrodoriCPUTTS, text: str) -> dict:
        """Compare ``irodori-cpu`` TTS output against ``speech.cpp`` oracle and ASR round-trip."""
        t0 = time.monotonic()
        iro_wav = tts.synthesize_wav(text)
        iro_sec = time.monotonic() - t0
        if not iro_wav:
            raise RuntimeError(f"irodori-cpu failed: {tts.last_error}")

        with tempfile.TemporaryDirectory(prefix="tabunkoko_oracle_") as tmp:
            iro_path = os.path.join(tmp, "irodori.wav")
            orc_path = os.path.join(tmp, "oracle.wav")
            with open(iro_path, "wb") as f:
                f.write(iro_wav)
            orc_sec = self.synthesize_oracle_wav(text, orc_path, steps=tts.steps, seed=tts.seed)
            with open(orc_path, "rb") as f:
                orc_wav = f.read()

            iro_rms, iro_dur, iro_sr = wav_rms(iro_wav)
            orc_rms, orc_dur, orc_sr = wav_rms(orc_wav)
            iro_asr = self.transcribe_wav(iro_path)
            orc_asr = self.transcribe_wav(orc_path)

        return {
            "text": text,
            "backend": tts.backend,
            "asr_runner": self.last_asr_runner,
            "asr_model": os.path.basename(self.asr_model),
            "irodori_sec": round(iro_sec, 3),
            "oracle_sec": round(orc_sec, 3),
            "irodori_dur": round(iro_dur, 3),
            "oracle_dur": round(orc_dur, 3),
            "irodori_sr": iro_sr,
            "oracle_sr": orc_sr,
            "irodori_rms": round(iro_rms, 4),
            "oracle_rms": round(orc_rms, 4),
            "irodori_asr": iro_asr,
            "oracle_asr": orc_asr,
            "asr_match": _norm_cmd(iro_asr) == _norm_cmd(orc_asr),
            "text_match": _norm_cmd(iro_asr) == _norm_cmd(text),
        }


# ── Voice command parsing (Japanese + English) ───────────────────────────────

_PHONETIC_LETTERS = {
    "えー": "A", "エー": "A", "えい": "A", "エイ": "A", "alpha": "A",
    "びー": "B", "ビー": "B", "bravo": "B",
    "しー": "C", "シー": "C", "charlie": "C",
    "でぃー": "D", "ディー": "D", "でー": "D", "delta": "D",
    "いー": "E", "イー": "E", "echo": "E",
    "えふ": "F", "エフ": "F", "foxtrot": "F",
    "じー": "G", "ジー": "G", "golf": "G",
    "えいち": "H", "エイチ": "H", "hotel": "H",
    "あい": "I", "アイ": "I", "india": "I",
    "じぇい": "J", "ジェイ": "J", "じぇー": "J", "juliet": "J",
    "けー": "K", "ケー": "K", "けい": "K", "kilo": "K",
    "える": "L", "エル": "L", "lima": "L",
    "えむ": "M", "エム": "M", "mike": "M",
    "えぬ": "N", "エヌ": "N", "november": "N",
    "おー": "O", "オー": "O", "oscar": "O",
    "ぴー": "P", "ピー": "P", "papa": "P",
    "きゅー": "Q", "キュー": "Q", "quebec": "Q",
    "あーる": "R", "アール": "R", "romeo": "R",
    "えす": "S", "エス": "S", "sierra": "S",
    "てぃー": "T", "ティー": "T", "tango": "T",
    "ゆー": "U", "ユー": "U", "uniform": "U",
    "ぶい": "V", "ブイ": "V", "victor": "V",
    "だぶりゅー": "W", "ダブリュー": "W", "whiskey": "W",
    "えっくす": "X", "エックス": "X", "xray": "X",
    "わい": "Y", "ワイ": "Y", "yankee": "Y",
    "ぜっと": "Z", "ゼット": "Z", "ずぃー": "Z", "zulu": "Z",
}

_INDEX_WORDS = {
    "1": 0, "１": 0, "いち": 0, "一番": 0, "1番": 0, "ひとつめ": 0, "最初": 0, "one": 0, "first": 0,
    "2": 1, "２": 1, "に": 1, "二番": 1, "2番": 1, "ふたつめ": 1, "two": 1, "second": 1,
    "3": 2, "３": 2, "さん": 2, "三番": 2, "3番": 2, "みっつめ": 2, "three": 2, "third": 2,
    "4": 3, "４": 3, "よん": 3, "し": 3, "四番": 3, "4番": 3, "four": 3,
    "5": 4, "５": 4, "ご": 4, "五番": 4, "5番": 4, "five": 4,
    "6": 5, "６": 5, "ろく": 5, "六番": 5, "6番": 5, "six": 5,
    "7": 6, "７": 6, "なな": 6, "七番": 6, "7番": 6, "seven": 6,
    "8": 7, "８": 7, "はち": 7, "八番": 7, "8番": 7, "eight": 7,
    "9": 8, "９": 8, "きゅう": 8, "九番": 8, "9番": 8, "nine": 8,
}

_PUNCT_RE = re.compile(r"[\s。、．，,.!！?？「」『』()（）・\-~〜]+")


_BTN_SUFFIX_RE = re.compile(
    r"(?:の)?(?:ボタン|リンク|タブ|メニュー)?(?:を)?(?:押してください|おしてください|押して|おして|押す|おす|クリックして|クリック|くりっく|選択して|選択|開いて|開く|実行して|実行)$"
)
_TYPE_TEXT_RE = re.compile(r"^(.+?)(?:と入力|って入力|と打って|って打って|を入力)$")

_KEY_VOICE_COMMANDS = (
    (("コピー", "こぴー", "copy"), "copy"),
    (("貼り付け", "はりつけ", "ペースト", "ぺーすと", "paste"), "paste"),
    (("元に戻す", "もとにもどす", "アンドゥ", "あんどぅ", "undo"), "undo"),
    (("全選択", "ぜんせんたく", "selectall"), "select_all"),
    (("タブを閉じる", "たぶをとじる", "closetab"), "close_tab"),
    (("次のタブ", "つぎのたぶ", "nexttab"), "next_tab"),
    (("前のタブ", "まえのたぶ", "prevtab"), "prev_tab"),
    (("バックスペース", "ばっくすぺーす", "一文字消す", "backspace"), "backspace"),
    (("デリート", "でりーと", "delete"), "delete"),
    (("タブ", "たぶ", "tab"), "tab"),
    (("エンター", "えんたー", "改行", "かいぎょう", "enter"), "enter"),
    (("スペース", "すぺーす", "space"), "space"),
)

_MOUSE_VOICE_COMMANDS = (
    (("右クリック", "みぎくりっく", "rightclick"), "right_click"),
    (("ダブルクリック", "だぶるくりっく", "doubleclick"), "double_click"),
    (("下にスクロール", "したにすくろーる", "下スクロール", "スクロールダウン", "scrolldown"), "scroll_down"),
    (("上にスクロール", "うえにすくろーる", "上スクロール", "スクロールアップ", "scrollup"), "scroll_up"),
)


_BTN_PREFIX_RE = re.compile(r"^(?:click|press|tap|open|select)\s+", re.IGNORECASE)


def _clean_tts_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text[:120]


def _norm_cmd(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").strip().lower())


def extract_button_query(text: str) -> tuple[str, bool]:
    """Strip punctuation and action suffixes/prefixes like 'を押して。'/'click ' from an utterance.

    Returns ``(normalized_query, explicit_action)`` where ``explicit_action`` is True
    when the speaker explicitly asked to press/click a button.
    """
    raw = (text or "").strip()
    if not raw:
        return "", False
    # Strip leading/trailing punctuation (e.g. Haas-ja outputs trailing '。' or '、')
    # BEFORE checking prefix/suffix patterns.
    raw = re.sub(r"^[\s。、．，,.!！?？「」『』()（）・\-~〜]+|[\s。、．，,.!！?？「」『』()（）・\-~〜]+$", "", raw)
    if not raw:
        return "", False
    explicit = False
    m_pre = _BTN_PREFIX_RE.match(raw)
    if m_pre:
        raw = raw[m_pre.end():].strip()
        explicit = True
    m_suf = _BTN_SUFFIX_RE.search(raw)
    if m_suf and m_suf.start() > 0:
        raw = raw[:m_suf.start()].strip()
        explicit = True
    return _norm_cmd(raw), explicit


def _bigram_dice(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 1.0 if a == b else 0.0
    sa = {a[i:i + 2] for i in range(len(a) - 1)}
    sb = {b[i:i + 2] for i in range(len(b) - 1)}
    return (2.0 * len(sa & sb)) / (len(sa) + len(sb))


def match_button_label(
    transcript: str,
    labeled_items: list[tuple[str, object]] | tuple[tuple[str, object], ...],
    *,
    require_explicit_for_short: bool = False,
) -> tuple[int, str, object, float] | None:
    """Match a spoken STT transcript against displayed ``[(label, payload), ...]``.

    Returns ``(index, label, payload, score)`` for the best matching button, or ``None``.
    Items earlier in ``labeled_items`` win ties (so sorting by gaze distance prefers
    the button the user is looking at).
    """
    query, explicit = extract_button_query(transcript)
    if not query:
        return None
    if require_explicit_for_short and not explicit and len(query) < 2:
        return None

    best = None
    best_score = 0.0
    for idx, (label, payload) in enumerate(labeled_items):
        nl = _norm_cmd(label)
        if not nl:
            continue
        score = 0.0
        if query == nl:
            score = 1.0
        elif len(query) >= 2 and query in nl:
            # Spoken query is a clean substring of the button label (e.g. "保存" in "名前を付けて保存").
            score = 0.85 + 0.10 * (len(query) / len(nl))
        elif len(nl) >= 2 and nl in query:
            # Button label appears inside the spoken phrase (e.g. "設定を開く" contains "設定").
            score = 0.80 + 0.10 * (len(nl) / len(query))
        elif len(query) >= 2 and len(nl) >= 2:
            dice = _bigram_dice(query, nl)
            if dice >= 0.60:
                score = 0.55 + 0.30 * dice
        if score > best_score:
            best_score = score
            best = (idx, label, payload, round(score, 3))
    return best


def parse_voice_command(
    text: str,
    active_hint_keys: list[str] | tuple[str, ...] | None = None,
    active_hint_labels: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, str | None] | None:
    """Map an ASR transcript to a TabunKoko action tuple ``(action, arg)``.

    Actions:
      - ``("hints", None)``: trigger / rescan gaze click hints
      - ``("pick", tag)``: pick hint key (``"A"``..``"Z"`` or ``"ENTER"``)
      - ``("cancel", None)``: cancel click hints or gaze test
      - ``("switch", "right" | "left")``: switch to next / previous window
      - ``("field", None)``: focus editable text field
      - ``("gesture_toggle", None)``: toggle hand gestures
      - ``("button", query)``: click a displayed button by its spoken label
    """
    raw = (text or "").strip()
    if not raw:
        return None
    norm = _norm_cmd(raw)
    if not norm:
        return None

    # 1. Cancel always has priority when spoken clearly.
    if any(k in norm for k in ("キャンセル", "きゃんせる", "やめる", "やめて", "とじる", "閉じる", "cancel", "escape")):
        return ("cancel", None)

    # 2. When click hints are open, allow picking by displayed button label, letter, phonetic letter, index, or confirm.
    if active_hint_keys:
        keys_upper = [str(k).upper() for k in active_hint_keys]
        if any(k in norm for k in ("決定", "けってい", "確定", "かくてい", "エンター", "えんたー", "はい", "enter", "confirm", "ok")):
            return ("pick", "ENTER")
        # Direct single ASCII letter (e.g., "A", "a", "Aをクリック")
        ascii_letters = re.findall(r"[A-Za-z]", raw)
        if len(ascii_letters) == 1:
            ch = ascii_letters[0].upper()
            if ch in keys_upper:
                return ("pick", ch)
        # Phonetic letter reading (e.g., "エー", "えー", "ビー")
        for reading, letter in _PHONETIC_LETTERS.items():
            if norm == _norm_cmd(reading) or norm == _norm_cmd(reading + "をクリック"):
                if letter in keys_upper:
                    return ("pick", letter)
        # Ordinal / number selection (1-based into active_hint_keys)
        for word, idx in _INDEX_WORDS.items():
            if norm == _norm_cmd(word) and 0 <= idx < len(keys_upper):
                return ("pick", keys_upper[idx])
        # Match against displayed button labels of the open click hints!
        if active_hint_labels:
            paired = [(lbl, key) for key, lbl in zip(keys_upper, active_hint_labels) if lbl]
            hit = match_button_label(raw, paired)
            if hit is not None:
                return ("pick", str(hit[2]))

    # 3. Direct mouse, keyboard, text typing, and Julietta VLM execution commands.
    stripped_raw = re.sub(r"^[\s。、．，,.!！?？「」『』]+|[\s。、．，,.!！?？「」『』]+$", "", raw)
    m_type = _TYPE_TEXT_RE.match(stripped_raw)
    if m_type and m_type.group(1).strip():
        return ("type_text", m_type.group(1).strip())

    if any(k in norm for k in ("記憶定着", "きおくていちゃく", "記憶整理", "きおくせいり", "スリープ", "consolidate")):
        return ("vlm_consolidate", None)

    if any(k in norm for k in ("おまかせ", "自動操作", "じどうそうさ", "vlm", "ブイエルエム", "ぶいえるえむ")):
        return ("vlm_run", stripped_raw)

    for phrases, mouse_act in _MOUSE_VOICE_COMMANDS:
        if any(p in norm for p in phrases):
            return ("mouse", mouse_act)

    for phrases, key_name in _KEY_VOICE_COMMANDS:
        if any(norm == p or (len(p) >= 3 and p in norm) for p in phrases):
            return ("key_action", key_name)

    # 4. Explicit "〇〇を押して / 〇〇をクリック" targets a displayed button directly.
    query, explicit = extract_button_query(raw)
    if explicit and query and query not in ("ここ", "ココ", "ヒント", "ひんと"):
        return ("button", raw)

    # 4. Trigger / rescan gaze click hints.
    if any(k in norm for k in ("たぶんここ", "多分ここ", "多分ココ", "ここ", "ココ", "ヒント", "ひんと", "クリック", "くりっく", "click", "hint", "here", "scan")):
        return ("hints", None)

    # 5. Window switching (next / previous).
    if any(k in norm for k in ("次のウィンドウ", "つぎのうぃんどう", "ウィンドウ切り替え", "切り替え", "きりかえ", "次", "つぎ", "右", "みぎ", "next", "right")):
        return ("switch", "right")
    if any(k in norm for k in ("前のウィンドウ", "まえのうぃんどう", "前", "まえ", "左", "ひだり", "previous", "prev", "left")):
        return ("switch", "left")

    # 6. Focus text field.
    if any(k in norm for k in ("入力欄", "にゅうりょくらん", "入力", "テキスト", "てきすと", "フィールド", "field", "text")):
        return ("field", None)

    # 7. Toggle hand gestures.
    if any(k in norm for k in ("ジェスチャー", "じぇすちゃー", "gesture")):
        return ("gesture_toggle", None)

    # 8. Otherwise, allow matching against displayed buttons in the active window (length >= 2).
    if len(norm) >= 2:
        return ("button", raw)

    return None


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


_WHDR_DONE = 0x00000001
_WAVE_MAPPER = 0xFFFFFFFF


class _WinMicCapture:
    """Zero-dependency 16 kHz mono 16-bit PCM microphone reader via Win32 ``winmm.dll``."""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 100, n_buffers: int = 6):
        self.sample_rate = int(sample_rate)
        self.chunk_bytes = int(self.sample_rate * 2 * chunk_ms // 1000)
        self.n_buffers = max(3, int(n_buffers))
        self._winmm = getattr(ctypes, "windll", None).winmm if hasattr(ctypes, "windll") else None
        self._hwi = ctypes.c_void_p()
        self._bufs = []
        self._hdrs = []

    def open(self) -> bool:
        if self._winmm is None or self._winmm.waveInGetNumDevs() <= 0:
            return False
        fmt = _WAVEFORMATEX(1, 1, self.sample_rate, self.sample_rate * 2, 2, 16, 0)
        rc = self._winmm.waveInOpen(ctypes.byref(self._hwi), _WAVE_MAPPER, ctypes.byref(fmt), 0, 0, 0)
        if rc != 0:
            return False
        self._bufs = [ctypes.create_string_buffer(self.chunk_bytes) for _ in range(self.n_buffers)]
        self._hdrs = []
        for buf in self._bufs:
            hdr = _WAVEHDR(lpData=ctypes.addressof(buf), dwBufferLength=self.chunk_bytes)
            self._winmm.waveInPrepareHeader(self._hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
            self._winmm.waveInAddBuffer(self._hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
            self._hdrs.append(hdr)
        return self._winmm.waveInStart(self._hwi) == 0

    def read_ready_chunks(self) -> list[bytes]:
        out = []
        if not self._hwi.value or self._winmm is None:
            return out
        for buf, hdr in zip(self._bufs, self._hdrs):
            if hdr.dwFlags & _WHDR_DONE:
                n = int(hdr.dwBytesRecorded)
                if n > 0:
                    out.append(buf.raw[:n])
                hdr.dwBytesRecorded = 0
                hdr.dwFlags &= ~_WHDR_DONE
                self._winmm.waveInAddBuffer(self._hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
        return out

    def close(self):
        if self._winmm is None or not self._hwi.value:
            return
        try:
            self._winmm.waveInReset(self._hwi)
            for hdr in self._hdrs:
                self._winmm.waveInUnprepareHeader(self._hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
            self._winmm.waveInClose(self._hwi)
        except Exception:
            pass
        self._hwi = ctypes.c_void_p()
        self._bufs = []
        self._hdrs = []


def _pcm16_rms(pcm: bytes) -> float:
    count = len(pcm) // 2
    if count <= 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / count) / 32768.0


class SpeechCommandListener:
    """Live microphone STT listener powered by ``irodori-cpu-say.exe listen`` (Haas-ja v1.5).

    Captures 16 kHz PCM via Win32 ``winmm.dll`` with RMS VAD and delegates each utterance WAV
    to ``irodori-cpu-say.exe listen`` (which invokes external ``speech.cpp`` on CPU as oracle).
    """

    def __init__(
        self,
        on_transcript,
        speech_exe: str | None = None,
        say_exe: str | None = None,
        asr_model_path: str | None = None,
        asr_model: str = DEFAULT_ASR_MODEL,
        vad_model: str = DEFAULT_VAD_MODEL,
        threads: int = 4,
        is_muted=None,
        on_status=None,
    ):
        self.on_transcript = on_transcript
        self.on_status = on_status
        self.speech_exe = speech_exe if speech_exe is not None else find_speech_exe()
        self.say_exe = say_exe if say_exe is not None else find_irodori_say()
        self.asr_model_path = asr_model_path if asr_model_path is not None else find_asr_model()
        self.asr_model = asr_model
        self.vad_model = vad_model
        self.threads = max(1, int(threads))
        self.is_muted = is_muted
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stt_q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        self._stt_thread: threading.Thread | None = None
        self.running = False
        self.backend = "irodori-cpu-say listen" if self.uses_irodori_listen else "speech.cpp live"
        self.last_error: str | None = None

    @property
    def uses_irodori_listen(self) -> bool:
        return bool(
            self.say_exe and os.path.isfile(self.say_exe)
            and self.asr_model_path and os.path.isfile(self.asr_model_path)
            and self.speech_exe and os.path.isfile(self.speech_exe)
        )

    @property
    def available(self) -> bool:
        return self.uses_irodori_listen or bool(self.speech_exe and os.path.isfile(self.speech_exe))

    def start(self) -> bool:
        if not self.available:
            self.last_error = "irodori-cpu-say.exe or external speech.exe not found"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        target = self._run_irodori_listen if self.uses_irodori_listen else self._run_speech_live
        self.backend = "irodori-cpu-say listen" if self.uses_irodori_listen else "speech.cpp live"
        self._thread = threading.Thread(target=target, name="SpeechCommandListener", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        try:
            self._stt_q.put_nowait(None)
        except queue.Full:
            pass
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.running = False

    def _emit_status(self, state: str):
        if self.on_status is not None:
            try:
                self.on_status(state)
            except Exception:
                pass

    def _stt_worker_loop(self):
        while not self._stop.is_set():
            try:
                pcm_copy = self._stt_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if pcm_copy is None or self._stop.is_set():
                break
            self._emit_status("transcribing")
            text = self._transcribe_with_irodori_listen(pcm_copy)
            self._emit_status("idle")
            if text and not self._stop.is_set():
                try:
                    self.on_transcript(text)
                except Exception:
                    pass

    def _transcribe_with_irodori_listen(self, pcm_bytes: bytes) -> str:
        wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=16000, channels=1)
        with tempfile.NamedTemporaryFile(prefix="tk_stt_", suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            wav_path = tf.name
        try:
            cmd = [
                self.say_exe, "listen",
                self.asr_model_path,
                wav_path,
                "--speech-exe", self.speech_exe,
                "--threads", str(self.threads),
            ]
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            if res.returncode != 0:
                self.last_error = (res.stderr or "").strip()[:160]
                return ""
            return res.stdout.strip()
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def _run_irodori_listen(self):
        mic = _WinMicCapture(sample_rate=16000, chunk_ms=100)
        if not mic.open():
            self.last_error = "Failed to open Windows microphone (waveInOpen)"
            return
        self.running = True
        self.last_error = None
        self._stt_thread = threading.Thread(target=self._stt_worker_loop, name="IrodoriSTTWorker", daemon=True)
        self._stt_thread.start()
        pre_roll: deque[bytes] = deque(maxlen=3)
        utterance = bytearray()
        in_speech = False
        speech_chunks = 0
        silence_chunks = 0
        noise_floor = 0.008
        warmup = 4
        try:
            while not self._stop.is_set():
                chunks = mic.read_ready_chunks()
                if not chunks:
                    time.sleep(0.025)
                    continue
                muted = bool(self.is_muted is not None and self.is_muted())
                for ch in chunks:
                    if muted:
                        if in_speech:
                            self._emit_status("idle")
                        in_speech = False
                        utterance.clear()
                        pre_roll.clear()
                        speech_chunks = 0
                        silence_chunks = 0
                        continue
                    rms = _pcm16_rms(ch)
                    if warmup > 0:
                        noise_floor = rms if warmup == 4 else (0.7 * noise_floor + 0.3 * rms)
                        warmup -= 1
                        pre_roll.append(ch)
                        continue
                    start_thresh = max(0.012, noise_floor * 1.85)
                    keep_thresh = max(0.009, noise_floor * 1.40)
                    if not in_speech:
                        pre_roll.append(ch)
                        if rms >= start_thresh:
                            in_speech = True
                            self._emit_status("listening")
                            utterance.clear()
                            for p in pre_roll:
                                utterance.extend(p)
                            speech_chunks = 1
                            silence_chunks = 0
                        else:
                            noise_floor = 0.90 * noise_floor + 0.10 * min(rms, 0.03)
                    else:
                        utterance.extend(ch)
                        if rms >= keep_thresh:
                            speech_chunks += 1
                            silence_chunks = 0
                        else:
                            silence_chunks += 1
                        # End utterance after 0.4s silence or 5.0s max length
                        if silence_chunks >= 4 or len(utterance) >= 16000 * 2 * 5:
                            pcm_copy = bytes(utterance)
                            in_speech = False
                            utterance.clear()
                            pre_roll.clear()
                            if speech_chunks >= 2:
                                try:
                                    self._stt_q.put_nowait(pcm_copy)
                                except queue.Full:
                                    pass
                            else:
                                self._emit_status("idle")
                            speech_chunks = 0
                            silence_chunks = 0
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            mic.close()
            self.running = False

    def _run_speech_live(self):
        cmd = [
            self.speech_exe, "asr", self.asr_model,
            "--vad", self.vad_model,
            "--live",
            "--device", "cpu",
            "--threads", str(self.threads),
            "--format", "json",
            "--min-silence-duration-ms", "450",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            self._proc = proc
            self.running = True
            self.last_error = None
            assert proc.stdout is not None
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "conversation.item.input_audio_transcription.completed":
                    transcript = (ev.get("transcript") or ev.get("text") or "").strip()
                    if not transcript:
                        continue
                    if self.is_muted is not None and self.is_muted():
                        continue
                    try:
                        self.on_transcript(transcript)
                    except Exception:
                        pass
            rc = proc.wait(timeout=2)
            if not self._stop.is_set() and rc != 0 and proc.stderr:
                err = proc.stderr.read().strip()
                if err:
                    self.last_error = err.splitlines()[-1][:160]
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self.running = False
            self._proc = None


class VoiceBridge:
    """Unified facade combining ``IrodoriCPUTTS``, ``SpeechCppOracle``, and ``SpeechCommandListener``."""

    def __init__(self, on_transcript=None, tts_on: bool = True, cmd_on: bool = True, on_status=None):
        self.tts = IrodoriCPUTTS()
        self.oracle = SpeechCppOracle(speech_exe=self.tts.speech_exe, tts_model=self.tts.model_path)
        self.listener = SpeechCommandListener(
            on_transcript=on_transcript or (lambda _t: None),
            speech_exe=self.tts.speech_exe,
            say_exe=self.oracle.say_exe,
            asr_model_path=self.oracle.asr_model_path,
            is_muted=lambda: self.tts.is_speaking,
            on_status=on_status,
        )
        self.tts_on = bool(tts_on)
        self.cmd_on = bool(cmd_on)
        if self.tts_on and self.tts.available:
            self.tts.start()
        if self.cmd_on and self.listener.available:
            self.listener.start()

    def set_tts_enabled(self, on: bool):
        self.tts_on = bool(on)
        if self.tts_on and self.tts.available:
            self.tts.start()
        elif not self.tts_on:
            self.tts.stop()

    def set_cmd_enabled(self, on: bool):
        self.cmd_on = bool(on)
        if self.cmd_on and self.listener.available:
            self.listener.start()
        elif not self.cmd_on:
            self.listener.stop()

    def speak(self, text: str, interrupt: bool = True):
        if self.tts_on and self.tts.available:
            self.tts.speak(text, interrupt=interrupt)

    def stop(self):
        self.listener.stop()
        self.tts.stop()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="TabunKoko CPU TTS + speech.cpp oracle tool")
    ap.add_argument("--oracle-check", metavar="TEXT", help="Compare irodori-cpu TTS with speech.cpp oracle & ASR")
    ap.add_argument("--say", metavar="TEXT", help="Speak text through irodori-cpu")
    args = ap.parse_args()

    tts = IrodoriCPUTTS()
    oracle = SpeechCppOracle(speech_exe=tts.speech_exe, tts_model=tts.model_path)
    if args.oracle_check:
        report = oracle.verify_irodori_tts(tts, args.oracle_check)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        tts.stop()
    elif args.say:
        wav_bytes = tts.synthesize_wav(args.say)
        if wav_bytes and winsound is not None:
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
        tts.stop()
    else:
        print(json.dumps({
            "irodori_worker": tts.worker_exe,
            "irodori_say": oracle.say_exe,
            "external_speech_exe": tts.speech_exe,
            "tts_model": tts.model_path,
            "asr_model": oracle.asr_model,
            "tts_available": tts.available,
            "oracle_available": oracle.available,
        }, ensure_ascii=False, indent=2))
