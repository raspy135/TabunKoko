"""Recursive-learning compact Vision-Language-Action model built on Julietta (C++/CUDA),
paired with a Win32 keyboard & mouse executor for TabunKoko.

Architecture:
- Visual encoder: 48x48 RGB crop around gaze/cursor split into 4x4=16 patches (12x12x3=432 dims)
  projected into ``d_model`` with learned 2D patch positional embeddings.
- Text/intent encoder: lossless UTF-8 byte tokens (max 16 bytes) embedded into ``d_model``.
- Recursive core: a shared-weight ``julietta.nn.TransformerBlock`` iterated ``K`` times with
  per-step learned embeddings (recurrent latent refinement with tiny parameter footprint).
- Multi-head action decoder:
  1. ``action_head``: mouse/keyboard action class (click, double_click, right_click, move,
     scroll_up, scroll_down, key_press, hotkey, type_text, noop).
  2. ``xy_head``: normalized ``(dx, dy)`` in ``[0, 1]`` within the gaze crop for mouse targeting.
  3. ``key_head``: keyboard key / shortcut class (enter, esc, tab, copy, paste, undo, etc.).
- Recursive online learner: records user demonstrations (clicks, hotkeys, voice actions) into
  an episodic replay buffer and continually updates weights via ``julietta.AdamW`` + autograd,
  persisting checkpoints to ``julietta_vlm.npz``.
"""
from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
import os
import random
import threading
import time
import numpy as np

from vlm_memory import DEFAULT_MEMORY_DIR, HakuaVLMMemory

try:
    import julietta as jt
    import julietta.nn as nn
    JULIETTA_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    jt = None
    nn = None
    JULIETTA_AVAILABLE = False

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "julietta_vlm.npz")

CROP_SIZE = 48
PATCH_GRID = 4
PATCH_PIXELS = CROP_SIZE // PATCH_GRID  # 12
N_PATCHES = PATCH_GRID * PATCH_GRID     # 16
PATCH_DIM = PATCH_PIXELS * PATCH_PIXELS * 3  # 432
TEXT_LEN = 16

ACTIONS = (
    "noop",
    "click",
    "double_click",
    "right_click",
    "move",
    "scroll_up",
    "scroll_down",
    "key_press",
    "hotkey",
    "type_text",
)
ACTION_TO_ID = {name: i for i, name in enumerate(ACTIONS)}

KEY_VOCAB = (
    "none",
    "enter",
    "esc",
    "tab",
    "space",
    "backspace",
    "delete",
    "up",
    "down",
    "left",
    "right",
    "copy",
    "paste",
    "undo",
    "save",
    "select_all",
    "close_tab",
    "next_tab",
    "prev_tab",
    "alt_tab",
)
KEY_TO_ID = {name: i for i, name in enumerate(KEY_VOCAB)}


# ── Win32 Keyboard & Mouse Executor ──────────────────────────────────────────

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_ABSOLUTE = 0x8000
_MOUSEEVENTF_VIRTUALDESK = 0x4000

_VK_MAP = {
    "enter": (0x0D,),
    "esc": (0x1B,),
    "tab": (0x09,),
    "space": (0x20,),
    "backspace": (0x08,),
    "delete": (0x2E,),
    "up": (0x26,),
    "down": (0x28,),
    "left": (0x25,),
    "right": (0x27,),
    "copy": (0x11, 0x43),        # Ctrl+C
    "paste": (0x11, 0x56),       # Ctrl+V
    "undo": (0x11, 0x5A),        # Ctrl+Z
    "save": (0x11, 0x53),        # Ctrl+S
    "select_all": (0x11, 0x41),  # Ctrl+A
    "close_tab": (0x11, 0x57),   # Ctrl+W
    "next_tab": (0x11, 0x09),    # Ctrl+Tab
    "prev_tab": (0x11, 0x10, 0x09),  # Ctrl+Shift+Tab
    "alt_tab": (0x12, 0x09),     # Alt+Tab
}


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


class DesktopInputExecutor:
    """Executes real Windows mouse and keyboard actions via Win32 ``SendInput``."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = bool(dry_run)
        self.history: list[dict] = []
        self._user32 = getattr(ctypes, "windll", None).user32 if hasattr(ctypes, "windll") else None

    def _send(self, *inputs: _INPUT):
        if self.dry_run or self._user32 is None or not inputs:
            return
        arr = (_INPUT * len(inputs))(*inputs)
        self._user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(_INPUT))

    def _abs_mouse_coords(self, x: float, y: float) -> tuple[int, int]:
        if self._user32 is None:
            return int(x), int(y)
        vx = self._user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        vy = self._user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        vw = max(1, self._user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = max(1, self._user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        nx = max(0, min(65535, int(round((float(x) - vx) * 65535.0 / max(1, vw - 1)))))
        ny = max(0, min(65535, int(round((float(y) - vy) * 65535.0 / max(1, vh - 1)))))
        return nx, ny

    def move_to(self, x: float, y: float):
        self.history.append({"action": "move", "x": round(float(x)), "y": round(float(y))})
        if self.dry_run or self._user32 is None:
            return
        nx, ny = self._abs_mouse_coords(x, y)
        self._send(_INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(
            dx=nx, dy=ny, dwFlags=_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
        ))))

    def click(self, x: float | None = None, y: float | None = None):
        if x is not None and y is not None:
            self.move_to(x, y)
            time.sleep(0.015)
        self.history.append({"action": "click", "x": x, "y": y})
        self._send(
            _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_LEFTDOWN))),
            _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_LEFTUP))),
        )

    def double_click(self, x: float | None = None, y: float | None = None):
        if x is not None and y is not None:
            self.move_to(x, y)
            time.sleep(0.015)
        self.history.append({"action": "double_click", "x": x, "y": y})
        for _ in range(2):
            self._send(
                _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_LEFTDOWN))),
                _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_LEFTUP))),
            )
            time.sleep(0.04)

    def right_click(self, x: float | None = None, y: float | None = None):
        if x is not None and y is not None:
            self.move_to(x, y)
            time.sleep(0.015)
        self.history.append({"action": "right_click", "x": x, "y": y})
        self._send(
            _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_RIGHTDOWN))),
            _INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(dwFlags=_MOUSEEVENTF_RIGHTUP))),
        )

    def scroll(self, delta: int = -360, x: float | None = None, y: float | None = None):
        if x is not None and y is not None:
            self.move_to(x, y)
        self.history.append({"action": "scroll", "delta": int(delta), "x": x, "y": y})
        self._send(_INPUT(type=_INPUT_MOUSE, u=_INPUT_UNION(mi=_MOUSEINPUT(
            mouseData=ctypes.c_uint32(int(delta)).value, dwFlags=_MOUSEEVENTF_WHEEL,
        ))))

    def press_hotkey(self, *vks: int):
        self.history.append({"action": "hotkey", "vks": list(vks)})
        if not vks:
            return
        downs = [_INPUT(type=_INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk))) for vk in vks]
        ups = [_INPUT(type=_INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk, dwFlags=_KEYEVENTF_KEYUP))) for vk in reversed(vks)]
        self._send(*(downs + ups))

    def execute_key_name(self, key_name: str) -> bool:
        vks = _VK_MAP.get((key_name or "").lower())
        if not vks:
            return False
        self.press_hotkey(*vks)
        return True

    def type_text(self, text: str):
        self.history.append({"action": "type_text", "text": text})
        if not text:
            return
        events = []
        for ch in text:
            code = ord(ch)
            if code > 0xFFFF:
                # UTF-16 surrogate pair
                pair = ch.encode("utf-16-le")
                units = (int.from_bytes(pair[0:2], "little"), int.from_bytes(pair[2:4], "little"))
            else:
                units = (code,)
            for unit in units:
                events.append(_INPUT(type=_INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wScan=unit, dwFlags=_KEYEVENTF_UNICODE))))
                events.append(_INPUT(type=_INPUT_KEYBOARD, u=_INPUT_UNION(ki=_KEYBDINPUT(wScan=unit, dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP))))
        self._send(*events)

    def execute(self, action: str, *, x: float | None = None, y: float | None = None, key_name: str = "none", text: str = "") -> bool:
        if action == "click":
            self.click(x, y)
            return True
        if action == "double_click":
            self.double_click(x, y)
            return True
        if action == "right_click":
            self.right_click(x, y)
            return True
        if action == "move" and x is not None and y is not None:
            self.move_to(x, y)
            return True
        if action == "scroll_up":
            self.scroll(+360, x, y)
            return True
        if action == "scroll_down":
            self.scroll(-360, x, y)
            return True
        if action in ("key_press", "hotkey"):
            return self.execute_key_name(key_name)
        if action == "type_text" and text:
            self.type_text(text)
            return True
        return False


# ── Feature Encoding ─────────────────────────────────────────────────────────

def encode_screen_patches(crop_rgb: np.ndarray) -> np.ndarray:
    """Convert a ``(48, 48, 3)`` uint8/float RGB image into ``(16, 432)`` float32 patches in ``[-1, 1]``."""
    arr = np.asarray(crop_rgb, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.shape[0] != CROP_SIZE or arr.shape[1] != CROP_SIZE:
        try:
            import cv2
            arr = cv2.resize(arr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
        except ImportError:
            ys = np.linspace(0, arr.shape[0] - 1, CROP_SIZE).astype(int)
            xs = np.linspace(0, arr.shape[1] - 1, CROP_SIZE).astype(int)
            arr = arr[np.ix_(ys, xs)]
    if arr.max() > 1.5:
        arr = arr / 127.5 - 1.0
    patches = arr.reshape(PATCH_GRID, PATCH_PIXELS, PATCH_GRID, PATCH_PIXELS, 3)
    patches = patches.transpose(0, 2, 1, 3, 4).reshape(N_PATCHES, PATCH_DIM)
    return np.ascontiguousarray(patches, dtype=np.float32)


def encode_text_tokens(text: str, max_len: int = TEXT_LEN) -> np.ndarray:
    """Encode UTF-8 text into a fixed-length ``(max_len,)`` int64 byte token array."""
    raw = (text or "").strip().encode("utf-8", errors="ignore")[:max_len]
    out = np.zeros((max_len,), dtype=np.int64)
    if raw:
        out[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return out


def capture_gaze_crop(center_xy: tuple[float, float], half_size: int = 120) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Grab a square RGB crop around ``center_xy`` resized to ``48x48`` using ``mss``."""
    from mss import MSS
    import cv2
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    x0, y0 = cx - half_size, cy - half_size
    side = half_size * 2
    with MSS() as sct:
        shot = sct.grab({"left": x0, "top": y0, "width": side, "height": side})
    bgra = np.asarray(shot, dtype=np.uint8)
    rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
    small = cv2.resize(rgb, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    return small, (x0, y0, x0 + side, y0 + side)


# ── Recursive-Learning Compact VLM in Julietta ──────────────────────────────

if JULIETTA_AVAILABLE:
    class RecursiveCompactVLM(nn.Module):
        """Compact recursive-loop VLM (~310K params) implemented in ``julietta.nn``.

        Shares a single ``TransformerBlock`` across ``n_recursions`` latent refinement
        steps with learned per-step embeddings, keeping memory tiny while supporting
        fast online backpropagation on CUDA or CPU.
        """

        def __init__(self, d_model: int = 128, n_head: int = 4, n_recursions: int = 3):
            super().__init__()
            self.d_model = int(d_model)
            self.n_head = int(n_head)
            self.n_recursions = max(1, int(n_recursions))

            self.patch_proj = nn.Linear(PATCH_DIM, d_model)
            self.vis_pos = nn.Embedding(N_PATCHES, d_model)
            self.text_emb = nn.Embedding(256, d_model)
            self.txt_pos = nn.Embedding(TEXT_LEN, d_model)
            self.step_emb = nn.Embedding(self.n_recursions, d_model)

            self.core_block = nn.TransformerBlock(d_model, n_head, dropout=0.0, block_size=N_PATCHES + TEXT_LEN)
            self.final_norm = nn.RMSNorm(d_model)

            self.action_head = nn.Linear(d_model, len(ACTIONS))
            self.xy_head = nn.Linear(d_model, 2)
            self.key_head = nn.Linear(d_model, len(KEY_VOCAB))

        def forward(self, patches, text_ids):
            """Run ``n_recursions`` latent refinement loops over visual + text tokens.

            Args:
                patches: ``(B, 16, 432)`` float32 Julietta Tensor
                text_ids: ``(B, 16)`` int64 Julietta Tensor
            Returns:
                ``(action_logits, xy_norm, key_logits)``
            """
            dev = patches.device
            vis_idx = jt.arange(N_PATCHES, device=dev).reshape([1, N_PATCHES])
            txt_idx = jt.arange(TEXT_LEN, device=dev).reshape([1, TEXT_LEN])

            v = self.patch_proj(patches) + self.vis_pos(vis_idx)
            t = self.text_emb(text_ids) + self.txt_pos(txt_idx)
            h = jt.concat([v, t], dim=1)  # (B, 32, d_model)

            # Recursive latent refinement loop (weight-shared across steps)
            for step in range(self.n_recursions):
                s_idx = jt.tensor([[step]], dtype="int64", device=dev)
                s_vec = self.step_emb(s_idx)  # (1, 1, d_model)
                h = h + self.core_block(h + s_vec)

            h = self.final_norm(h)
            pooled = h.mean(dim=1, keepdim=True).reshape([patches.shape[0], self.d_model])  # (B, d_model)
            action_logits = self.action_head(pooled)
            xy_norm = jt.sigmoid(self.xy_head(pooled))
            key_logits = self.key_head(pooled)
            return action_logits, xy_norm, key_logits

        def save(self, path: str):
            arrays = {f"p{i}": p.numpy() for i, p in enumerate(self.parameters())}
            tmp = path + ".tmp.npz"
            np.savez(tmp, **arrays)
            os.replace(tmp, path)

        def load(self, path: str) -> bool:
            if not os.path.isfile(path):
                return False
            data = np.load(path)
            params = list(self.parameters())
            if len(data.files) != len(params):
                return False
            with jt.no_grad():
                for i, p in enumerate(params):
                    arr = data[f"p{i}"].astype(np.float32)
                    if tuple(arr.shape) != tuple(p.shape):
                        return False
                    src = jt.from_numpy(arr)
                    if str(p.device) != "cpu":
                        src = src.to(str(p.device))
                    # In-place parameter refresh via data replacement
                    p._copy_from(src) if hasattr(p, "_copy_from") else None
            return True
else:
    RecursiveCompactVLM = None


class RecursiveVLMRuntime:
    """Online recursive-learning VLM runtime with replay buffer and background training."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_CKPT,
        memory_dir: str = DEFAULT_MEMORY_DIR,
        device: str | None = None,
        d_model: int = 128,
        n_head: int = 4,
        n_recursions: int = 3,
        lr: float = 1.5e-3,
        replay_size: int = 256,
        dry_run_input: bool = False,
    ):
        self.ckpt_path = ckpt_path
        self.executor = DesktopInputExecutor(dry_run=dry_run_input)
        self.memory = HakuaVLMMemory(store_dir=memory_dir)
        self.replay: deque[tuple[np.ndarray, np.ndarray, int, np.ndarray, int]] = deque(maxlen=replay_size)
        self._lock = threading.Lock()
        self.steps_trained = 0
        self.last_loss: float | None = None
        self.last_contradiction: dict | None = None
        self.device = "cpu"
        self.model = None
        self.opt = None

        if JULIETTA_AVAILABLE:
            self.device = device or jt.device()
            jt.manual_seed(42)
            self.model = RecursiveCompactVLM(d_model=d_model, n_head=n_head, n_recursions=n_recursions)
            if self.device != "cpu":
                self.model.to(self.device)
            self._try_load_ckpt()
            self.opt = jt.AdamW(self.model.parameters(), lr=lr)

    @property
    def available(self) -> bool:
        return self.model is not None

    def _try_load_ckpt(self):
        if not os.path.isfile(self.ckpt_path) or self.model is None:
            return
        try:
            data = np.load(self.ckpt_path)
            params = list(self.model.parameters())
            if len(data.files) != len(params):
                return
            # Rebuild weights directly into module attributes by matching parameter identity.
            id_to_arr = {id(p): data[f"p{i}"].astype(np.float32) for i, p in enumerate(params)}
            self._assign_module_params(self.model, id_to_arr)
        except Exception:
            pass

    def _assign_module_params(self, mod, id_to_arr):
        for attr, val in list(vars(mod).items()):
            if id(val) in id_to_arr:
                arr = id_to_arr[id(val)]
                if tuple(arr.shape) == tuple(val.shape):
                    t = jt.from_numpy(arr)
                    if self.device != "cpu":
                        t = t.to(self.device)
                    t.requires_grad = True
                    setattr(mod, attr, t)
            elif isinstance(val, nn.Module):
                self._assign_module_params(val, id_to_arr)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, nn.Module):
                        self._assign_module_params(item, id_to_arr)

    def save(self):
        if self.model is None:
            return
        with self._lock:
            self.model.save(self.ckpt_path)

    def consolidate(self) -> dict:
        """Run Ebbinghaus memory consolidation + save VLM weights."""
        self.save()
        return self.memory.consolidate()

    def close(self):
        self.save()
        self.memory.close()

    def observe(
        self,
        crop_rgb: np.ndarray,
        intent: str,
        action_name: str,
        xy_norm: tuple[float, float] = (0.5, 0.5),
        key_name: str = "none",
        auto_train_steps: int | None = None,
    ) -> float | None:
        """Record a demonstration in hakua-memory + replay buffer and run recursive online learning."""
        act_id = ACTION_TO_ID.get(action_name, 0)
        key_id = KEY_TO_ID.get(key_name, 0)
        patches = encode_screen_patches(crop_rgb)
        tokens = encode_text_tokens(intent)
        xy = np.array([max(0.0, min(1.0, float(xy_norm[0]))), max(0.0, min(1.0, float(xy_norm[1])))], dtype=np.float32)

        mem_res = self.memory.record_action(intent, action_name, key_name=key_name, xy_norm=(float(xy[0]), float(xy[1])), ok=True)
        self.last_contradiction = mem_res["contradiction"]
        steps = mem_res["recommended_train_steps"] if auto_train_steps is None else int(auto_train_steps)

        with self._lock:
            self.replay.append((patches, tokens, act_id, xy, key_id))
        if steps > 0 and self.available:
            return self.train_steps(n_steps=steps)
        return None

    def observe_async(self, crop_rgb, intent, action_name, xy_norm=(0.5, 0.5), key_name="none", auto_train_steps=2):
        """Non-blocking observation + recursive online update on a daemon thread."""
        if not self.available:
            return
        def _bg():
            self.observe(crop_rgb, intent, action_name, xy_norm=xy_norm, key_name=key_name, auto_train_steps=auto_train_steps)
            if self.steps_trained > 0 and self.steps_trained % 20 == 0:
                self.save()
        threading.Thread(target=_bg, name="JuliettaVLMTrain", daemon=True).start()

    def train_steps(self, n_steps: int = 4, batch_size: int = 8) -> float | None:
        """Run ``n_steps`` recursive gradient updates over the episodic replay buffer."""
        if not self.available:
            return None
        with self._lock:
            if not self.replay:
                return None
            self.model.train()
            losses = []
            for _ in range(max(1, int(n_steps))):
                k = min(len(self.replay), max(1, int(batch_size)))
                if k == len(self.replay):
                    batch = list(self.replay)
                else:
                    batch = random.sample(list(self.replay)[:-1], k - 1) + [self.replay[-1]]
                p_np = np.stack([b[0] for b in batch], axis=0)
                t_np = np.stack([b[1] for b in batch], axis=0)
                a_np = np.array([b[2] for b in batch], dtype=np.int64)
                xy_np = np.stack([b[3] for b in batch], axis=0)
                k_np = np.array([b[4] for b in batch], dtype=np.int64)

                p_t = jt.from_numpy(p_np).to(self.device) if self.device != "cpu" else jt.from_numpy(p_np)
                t_t = jt.tensor(t_np.tolist(), dtype="int64", device=self.device)
                a_t = jt.tensor(a_np.tolist(), dtype="int64", device=self.device)
                xy_t = jt.from_numpy(xy_np).to(self.device) if self.device != "cpu" else jt.from_numpy(xy_np)
                k_t = jt.tensor(k_np.tolist(), dtype="int64", device=self.device)

                self.opt.zero_grad()
                act_logits, pred_xy, key_logits = self.model(p_t, t_t)
                loss = (
                    jt.cross_entropy(act_logits, a_t)
                    + jt.mul_scalar(jt.mse_loss(pred_xy, xy_t), 2.0)
                    + jt.cross_entropy(key_logits, k_t)
                )
                loss.backward()
                self.opt.step()
                losses.append(float(loss.item()))
                self.steps_trained += 1
            self.last_loss = float(sum(losses) / len(losses))
            return self.last_loss

    def predict(self, crop_rgb: np.ndarray, intent: str = "") -> dict:
        """Predict mouse/keyboard action from a screen crop and text intent."""
        if not self.available:
            return {"action": "noop", "confidence": 0.0, "xy_norm": (0.5, 0.5), "key": "none", "device": "none"}
        p_np = encode_screen_patches(crop_rgb)[None, :, :]
        t_np = encode_text_tokens(intent)[None, :]
        with self._lock:
            self.model.eval()
            with jt.no_grad():
                p_t = jt.from_numpy(p_np).to(self.device) if self.device != "cpu" else jt.from_numpy(p_np)
                t_t = jt.tensor(t_np.tolist(), dtype="int64", device=self.device)
                act_logits, pred_xy, key_logits = self.model(p_t, t_t)
                act_probs = jt.softmax(act_logits, dim=-1).numpy()[0]
                key_probs = jt.softmax(key_logits, dim=-1).numpy()[0]
                xy = pred_xy.numpy()[0]
        act_id = int(np.argmax(act_probs))
        key_id = int(np.argmax(key_probs))
        xy_out = (round(float(xy[0]), 3), round(float(xy[1]), 3))
        mem_conflict = self.memory.check_contradiction(intent, ACTIONS[act_id], key_name=KEY_VOCAB[key_id], xy_norm=xy_out)
        return {
            "action": ACTIONS[act_id],
            "confidence": round(float(act_probs[act_id]), 3),
            "xy_norm": xy_out,
            "key": KEY_VOCAB[key_id],
            "key_confidence": round(float(key_probs[key_id]), 3),
            "device": self.device,
            "steps_trained": self.steps_trained,
            "last_loss": None if self.last_loss is None else round(self.last_loss, 4),
            "memory_contradiction": mem_conflict,
        }

    def predict_and_execute(self, center_xy: tuple[float, float], intent: str = "", half_size: int = 120) -> dict:
        """Capture the screen around ``center_xy``, run the recursive VLM, and execute the action."""
        crop, (x0, y0, x1, y1) = capture_gaze_crop(center_xy, half_size=half_size)
        pred = self.predict(crop, intent=intent)
        dx, dy = pred["xy_norm"]
        target_x = x0 + dx * (x1 - x0)
        target_y = y0 + dy * (y1 - y0)
        executed = self.executor.execute(
            pred["action"],
            x=target_x,
            y=target_y,
            key_name=pred["key"],
            text=intent if pred["action"] == "type_text" else "",
        )
        pred["executed"] = executed
        pred["target_xy"] = (round(target_x), round(target_y))
        return pred


if __name__ == "__main__":
    import json

    rt = RecursiveVLMRuntime(ckpt_path=os.path.join(HERE, "_vlm_bench.npz"), dry_run_input=True)
    if not rt.available:
        print("julietta is not installed")
        raise SystemExit(1)
    print(f"Julietta RecursiveCompactVLM ready on {rt.device} ({rt.model.num_parameters():,} params)")
    rng = np.random.default_rng(0)
    img_click = np.zeros((48, 48, 3), dtype=np.uint8)
    img_click[10:22, 10:22] = (240, 200, 40)
    img_key = np.zeros((48, 48, 3), dtype=np.uint8)
    img_key[28:42, 24:44] = (60, 180, 255)

    rt.observe(img_click, "保存", "click", xy_norm=(0.33, 0.33), key_name="none", auto_train_steps=0)
    rt.observe(img_key, "コピー", "hotkey", xy_norm=(0.5, 0.5), key_name="copy", auto_train_steps=0)
    t0 = time.monotonic()
    loss_start = rt.train_steps(n_steps=1, batch_size=2)
    loss_end = rt.train_steps(n_steps=40, batch_size=2)
    train_ms = (time.monotonic() - t0) * 1000.0
    t1 = time.monotonic()
    p_click = rt.predict(img_click, "保存")
    p_key = rt.predict(img_key, "コピー")
    inf_ms = (time.monotonic() - t1) * 500.0
    print(json.dumps({
        "device": rt.device,
        "params": rt.model.num_parameters(),
        "loss_start": round(loss_start, 4),
        "loss_end": round(loss_end, 4),
        "train_41_steps_ms": round(train_ms, 1),
        "infer_ms": round(inf_ms, 2),
        "pred_click": p_click,
        "pred_key": p_key,
    }, ensure_ascii=False, indent=2))
