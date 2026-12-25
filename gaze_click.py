"""Gaze-guided button & clickable-text picker triggered by Right Alt.

Combines Windows UI Automation (interactive controls + compact clickable text
nodes such as sidebar session lists and links) with a 3-cue OpenCV visual
detector (bordered controls/icons, colored pills, and plain text rows) around
the user's gaze point, displays blue candidate boxes with home-row key badges,
and clicks the chosen target without stealing focus.
"""
import ctypes
from ctypes import wintypes as w
import math
import os
import threading
import time
import tkinter as tk
from focus_actions import user
from pointer import center, gap, score

ROOT = os.path.dirname(os.path.abspath(__file__))
OMNI_MODEL = os.path.join(ROOT, "models", "omniparser_icon_detect.onnx")
AETHER_MODEL = os.path.join(ROOT, "models", "aether-v6-nano.onnx")
VALID_DETECTORS = ("aether", "omni")

KEYS = ("A", "S", "D", "F", "J", "K", "L", "G", "H",
        "Q", "W", "E", "R", "U", "I", "O",
        "Z", "X", "C", "V", "N", "M", "T", "Y", "B", "P")
KEY_VKS = {k: ord(k) for k in KEYS}
VK_ESCAPE = 0x1B
VK_RETURN = 0x0D
VK_SPACE = 0x20
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
HOTKEY_MODS = (
    MOD_NOREPEAT,
    MOD_NOREPEAT | MOD_SHIFT,
    MOD_NOREPEAT | MOD_ALT,
    MOD_NOREPEAT | MOD_CONTROL,
    MOD_NOREPEAT | MOD_SHIFT | MOD_ALT,
)
KEYEVENTF_KEYUP = 0x0002
MODIFIER_VKS = (0xA0, 0xA1, 0x10, 0xA2, 0xA3, 0x11, 0xA4, 0xA5, 0x12)  # L/R Shift, Ctrl, Alt

SEARCH_RADIUS = 400   # px (at 96 DPI, scaled by DPI) around gaze to scan
AUTO_TIMEOUT = 7.0    # s before auto-canceling if no key is pressed
UIA_TIMEOUT = 0.25    # s max wait for UIA so reloading browsers never stall hints

KEY_COLOR = "#010203"
EXSTYLE = 0x80 | 0x20 | 0x08000000 | 0x80000 | 0x8  # TOOLWINDOW|TRANSPARENT|NOACTIVATE|LAYERED|TOPMOST
NOACTIVATE = 0x10 | 0x02 | 0x01

user.RegisterHotKey.argtypes = (w.HWND, ctypes.c_int, w.UINT, w.UINT)
user.RegisterHotKey.restype = w.BOOL
user.UnregisterHotKey.argtypes = (w.HWND, ctypes.c_int)
user.UnregisterHotKey.restype = w.BOOL
user.PostThreadMessageW.argtypes = (w.DWORD, w.UINT, w.WPARAM, w.LPARAM)
user.PostThreadMessageW.restype = w.BOOL


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., ix1 - ix0) * max(0., iy1 - iy0)
    if inter <= 0.:
        return 0.
    area_a = max(1., (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1., (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1., area_a + area_b - inter)


def _contains_mostly(outer, inner):
    ix0, iy0 = max(outer[0], inner[0]), max(outer[1], inner[1])
    ix1, iy1 = min(outer[2], inner[2]), min(outer[3], inner[3])
    inter = max(0., ix1 - ix0) * max(0., iy1 - iy0)
    area_in = max(1., (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_in >= 0.72


def visual_candidates(shot_bgra, origin, scale=1.0):
    """Detect clickable UI candidates in a BGRA crop using three visual cues:
    1. Bordered buttons, inputs, and compact toolbar icons (Canny contours).
    2. Colored pills / primary action buttons (saturated color blobs).
    3. Plain clickable text rows / links / sidebar items (local text contrast
       + horizontal stroke density + horizontal morphological line grouping).
    """
    import cv2
    import numpy as np

    arr = np.asarray(shot_bgra)
    if arr.ndim != 3 or arr.shape[0] < 20 or arr.shape[1] < 20:
        return []
    bgr = arr[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ox, oy = origin
    boxes = []

    # Cue 1: bordered buttons, tabs, inputs, and compact icons.
    edges = cv2.Canny(gray, 42, 115)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (14 * scale <= bw <= 320 * scale and 14 * scale <= bh <= 80 * scale):
            continue
        aspect = bw / max(1., bh)
        if not (.45 <= aspect <= 12.0):
            continue
        fill = cv2.contourArea(c) / max(1., bw * bh)
        if fill < .52:
            continue
        boxes.append((1, (x + ox, y + oy, x + bw + ox, y + bh + oy)))

    # Cue 2: colored pills / primary buttons without a sharp border.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat_mask = ((hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 55)).astype(np.uint8) * 255
    k_pill = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, round(5 * scale)), max(3, round(3 * scale))))
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, k_pill)
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (18 * scale <= bw <= 300 * scale and 14 * scale <= bh <= 72 * scale):
            continue
        fill = cv2.contourArea(c) / max(1., bw * bh)
        if fill < .55:
            continue
        boxes.append((1, (x + ox, y + oy, x + bw + ox, y + bh + oy)))

    # Cue 3: plain clickable text rows (e.g. sidebar session lists, menu items, links).
    sigma = max(4.0, 6.0 * scale)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    contrast = cv2.absdiff(gray, bg)
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    # Text characters have both local contrast against background and vertical stroke edges.
    strokes = ((contrast >= 16) & (grad_x >= 24)).astype(np.uint8) * 255
    # Strip tall vertical divider/scrollbar lines before grouping so text near a
    # sidebar border never fuses into a full-height vertical contour and gets dropped.
    v_len = max(24, round(32 * scale))
    v_lines = cv2.morphologyEx(strokes, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    if v_lines.any():
        v_lines = cv2.dilate(v_lines, np.ones((3, 3), np.uint8))
        strokes = cv2.subtract(strokes, v_lines)
    kw = max(8, round(11 * scale))
    kh = max(2, round(2.5 * scale))
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    grouped = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, line_kernel)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pad_x = max(4, round(5 * scale))
    pad_y = max(3, round(4 * scale))
    h_img, w_img = gray.shape[:2]
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (22 * scale <= bw <= 460 * scale and 7 * scale <= bh <= 44 * scale):
            continue
        if bw / max(1., bh) < 1.3:
            continue
        roi = strokes[y:y + bh, x:x + bw]
        density = float((roi > 0).mean())
        if not (0.025 <= density <= 0.75):
            continue
        rx0 = max(0, x - pad_x) + ox
        ry0 = max(0, y - pad_y) + oy
        rx1 = min(w_img, x + bw + pad_x) + ox
        ry1 = min(h_img, y + bh + pad_y) + oy
        boxes.append((2, (rx0, ry0, rx1, ry1)))

    # Cue 4: isolated compact icons (browser tab favicons, monochrome/outline
    # nav icons like magnifier/bell/GitHub, multi-color icons like Gmail, and
    # toolbar buttons like image/GIF/emoji) that fail solid-fill contour checks.
    bg_bgr = cv2.GaussianBlur(bgr, (0, 0), sigmaX=max(5.0, 7.0 * scale))
    fg_mask = (cv2.absdiff(bgr, bg_bgr).max(axis=2) >= 24).astype(np.uint8) * 255
    for ksz in ((1, max(24, round(32 * scale))), (max(60, round(80 * scale)), 1)):
        ln = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, ksz))
        if ln.any():
            fg_mask = cv2.subtract(fg_mask, cv2.dilate(ln, np.ones((3, 3), np.uint8)))
    k_ico = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(4 * scale)), max(3, round(4 * scale))))
    joined = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_ico)
    k_line_ico = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, round(12 * scale)), max(2, round(2 * scale))))
    line_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_line_ico)
    _, line_labels, line_stats, _ = cv2.connectedComponentsWithStats(line_mask)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (10 * scale <= bw <= 44 * scale and 9 * scale <= bh <= 44 * scale):
            continue
        if not (.52 <= bw / max(1., bh) <= 2.1):
            continue
        # Reject single letters that belong to a wider horizontal text sentence.
        roi_l = line_labels[y:y + bh, x:x + bw]
        nz = roi_l[roi_l > 0]
        if nz.size:
            lbl = int(np.bincount(nz).argmax())
            lw = int(line_stats[lbl, cv2.CC_STAT_WIDTH])
            if lw > bw * 1.9 and lw > 48 * scale:
                continue
        boxes.append((1, (x + ox, y + oy, x + bw + ox, y + bh + oy)))

    return [r for _, r in sorted(boxes, key=lambda item: item[0])]


def filter_invisible_uia(rects, shot_bgra, origin, scale=1.0):
    """Drop small UIA controls (e.g. Electron opacity:0 hover action buttons)
    whose pixels in the screenshot are completely flat background."""
    import cv2
    import numpy as np

    if not rects or shot_bgra is None:
        return list(rects)
    arr = np.asarray(shot_bgra)
    if arr.ndim != 3:
        return list(rects)
    gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    ox, oy = origin
    max_small = 54. * scale
    kept = []
    for r in rects:
        bw, bh = r[2] - r[0], r[3] - r[1]
        if bw > max_small or bh > max_small:
            kept.append(r)
            continue
        x0 = max(0, round(r[0] - ox))
        y0 = max(0, round(r[1] - oy))
        x1 = min(w_img, round(r[2] - ox))
        y1 = min(h_img, round(r[3] - oy))
        if x1 - x0 < 4 or y1 - y0 < 4:
            kept.append(r)
            continue
        roi = gray[y0:y1, x0:x1]
        if int(roi.max()) - int(roi.min()) < 16 and float(roi.std()) < 4.5:
            continue
        kept.append(r)
    return kept


def tighten_uia_rects(rects, shot_bgra, origin, scale=1.0):
    """Trim empty horizontal padding from wide UIA links/menu rows (e.g. full-width
    sidebar <a> elements whose clickable pill only covers the icon + label on the left)
    so the click target and badge land squarely on the visible pill instead of blank space."""
    if not rects or shot_bgra is None:
        return rects
    import cv2
    import numpy as np

    arr = np.asarray(shot_bgra)
    if arr.ndim != 3 or arr.shape[0] < 10 or arr.shape[1] < 10:
        return rects
    gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    ox, oy = origin
    out = []
    min_bw = 90. * scale
    max_bh = 90. * scale
    pad = round(8. * scale)
    min_kept_w = 16. * scale
    for r in rects:
        bw, bh = r[2] - r[0], r[3] - r[1]
        if bw < min_bw or bh > max_bh:
            out.append(r)
            continue
        x0 = max(0, round(r[0] - ox))
        y0 = max(0, round(r[1] - oy))
        x1 = min(w_img, round(r[2] - ox))
        y1 = min(h_img, round(r[3] - oy))
        # Only trim when the full width of the rect is visible inside the screenshot crop.
        if x1 - x0 < round(bw * 0.92) or y1 - y0 < 8:
            out.append(r)
            continue
        roi = gray[y0:y1, x0:x1]
        # Skip 2px top/bottom margin so horizontal row dividers don't count as ink.
        margin = 2 if roi.shape[0] >= 10 else 0
        inner = roi[margin:roi.shape[0] - margin, :]
        bg = float(np.median(inner))
        col_dev = np.max(np.abs(inner.astype(np.float32) - bg), axis=0)
        active = np.where(col_dev >= 22.0)[0]
        if len(active) < 6:
            out.append(r)
            continue
        c0 = max(0, int(active[0]) - pad)
        c1 = min(roi.shape[1], int(active[-1]) + 1 + pad)
        new_w = c1 - c0
        if new_w >= 0.85 * roi.shape[1] or new_w < min_kept_w:
            out.append(r)
            continue
        out.append((int(ox + x0 + c0), int(r[1]), int(ox + x0 + c1), int(r[3])))
    return out


def _target_window(point, scale):
    """Choose (root_hwnd, rect) to prioritize: the active foreground window whenever
    gaze is inside or near its border (<= 80*scale px), otherwise the window under gaze."""
    from focus_actions import frame
    fg = user.GetForegroundWindow()
    fg_root = user.GetAncestor(w.HWND(fg), 2) if fg else None  # GA_ROOT
    fg_rect = frame(fg_root) if fg_root and not user.IsIconic(w.HWND(fg_root)) else None
    if fg_rect is not None and (fg_rect[2] - fg_rect[0]) > 40 and (fg_rect[3] - fg_rect[1]) > 40:
        if gap(fg_rect, point) <= 80. * scale:
            return fg_root, fg_rect
    hwnd = user.WindowFromPoint(w.POINT(round(point[0]), round(point[1])))
    root = user.GetAncestor(w.HWND(hwnd), 2) if hwnd else None
    if root:
        r = frame(root)
        if (r[2] - r[0]) > 40 and (r[3] - r[1]) > 40:
            return root, r
    return fg_root, fg_rect


_BUTTON_TOGGLE_TYPES = {50000, 50002, 50003, 50011, 50013, 50019, 50029}


def _uia_candidates(point, radius, scale, root=None, names=None, button_rects=None):
    """Query UI Automation for interactive controls and compact text labels near gaze.

    When ``names`` (a dict) is supplied, maps each discovered rect to its UIA Name
    so voice commands and TTS feedback can refer to displayed buttons by label.
    When ``button_rects`` (a set) is supplied, records rects of explicit buttons and
    toggle switches so click hints focus on real controls instead of scattered text.
    """
    import comtypes
    import comtypes.client

    if root is None:
        hwnd = user.WindowFromPoint(w.POINT(round(point[0]), round(point[1])))
        root = user.GetAncestor(hwnd, 2) if hwnd else None  # GA_ROOT
    if not root:
        return [], []
    comtypes.CoInitialize()
    try:
        module = comtypes.client.GetModule("UIAutomationCore.dll")
        ui = comtypes.client.CreateObject(module.CUIAutomation, interface=module.IUIAutomation)
        prop, either = ui.CreatePropertyCondition, ui.CreateOrCondition

        # Tier 1: explicitly interactive UIA controls (buttons, list/tree/tab/menu items, links, inputs)
        cond = prop(30031, True)  # IsInvokePatternAvailable
        for pid in (30041, 30036, 30028):  # Toggle, SelectionItem, ExpandCollapse
            cond = either(cond, prop(pid, True))
        for ctrl in (50000, 50002, 50003, 50004, 50005, 50007, 50011, 50013, 50019, 50024, 50029):
            cond = either(cond, prop(30003, ctrl))
        # Also include Text (50020) in the same single tree pass to catch clickable React/Electron text rows.
        cond_all = either(cond, prop(30003, 50020))

        cache = ui.CreateCacheRequest()
        for pid in (30001, 30022, 30010, 30003, 30005, 30041):  # BoundingRect, Offscreen, Enabled, ControlType, Name, IsToggle
            cache.AddProperty(pid)

        found = ui.ElementFromHandle(root).FindAllBuildCache(4, cond_all, cache)
        tier1, tier2 = [], []
        max_w, max_h = 460 * scale, 88 * scale
        text_max_w, text_max_h = 420 * scale, 52 * scale
        for i in range(found.Length):
            el = found.GetElement(i)
            if el.CachedIsOffscreen or not el.CachedIsEnabled:
                continue
            b = el.CachedBoundingRectangle
            bw, bh = b.right - b.left, b.bottom - b.top
            if bw < 8 * scale or bh < 8 * scale or bw > max_w or bh > max_h:
                continue
            rect = (int(b.left), int(b.top), int(b.right), int(b.bottom))
            if gap(rect, point) > radius:
                continue
            name = (el.CachedName or "").strip()
            if el.CachedControlType == 50020:  # UIA_TextControlTypeId
                if name and bw <= text_max_w and bh <= text_max_h:
                    tier2.append(rect)
                    if names is not None and rect not in names:
                        names[rect] = name
            else:
                tier1.append(rect)
                if names is not None and name and rect not in names:
                    names[rect] = name
                if button_rects is not None:
                    try:
                        is_toggle = bool(el.GetCachedPropertyValue(30041))
                    except Exception:
                        is_toggle = False
                    if is_toggle or el.CachedControlType in _BUTTON_TOGGLE_TYPES:
                        button_rects.add(rect)
        return tier1, tier2
    except Exception:
        return [], []
    finally:
        comtypes.CoUninitialize()


def _is_single_line_row(rect, scale):
    bw, bh = rect[2] - rect[0], rect[3] - rect[1]
    return bh <= 56. * scale and bw >= 160. * scale and bw >= 3.2 * max(1., bh)


def merge_candidates(uia_rects, visual_rects, gaze_pt, *, limit=len(KEYS), scale=1.0,
                     uia_text_rects=(), prefer_rect=None, backup_rects=(), priority_rects=()):
    """Deduplicate and rank UIA interactive, UIA compact text, and visual
    candidates nearest to gaze_pt, prioritizing targets inside `prefer_rect`.

    When `priority_rects` (explicit buttons and toggle switches) are supplied, they
    are strongly favored over plain text and OpenCV backup blobs so click hints stay
    focused on real controls rather than scattering across surrounding text.
    """
    big = 96. * scale
    out_penalty = 280. * scale
    prio_set = set(priority_rects) if priority_rects else set()

    def _rank(r, prio=0):
        s = score(r, gaze_pt)
        if prefer_rect is not None:
            cx, cy = center(r)
            if not (prefer_rect[0] <= cx <= prefer_rect[2] and prefer_rect[1] <= cy <= prefer_rect[3]):
                s += out_penalty
        if prio_set:
            if r in prio_set:
                s -= 45. * scale
            elif prio == 1:  # plain UIA text
                s += 130. * scale
            elif prio == 2:  # visual / model box
                s += 90. * scale
            elif prio == 3:  # OpenCV backup blob
                s += 180. * scale
        return s

    # Priority order: 0 = UIA interactive (buttons/toggles first), 1 = UIA compact text, 2 = visual/model, 3 = CV backup.
    # Within UIA interactive, process explicit buttons/toggles and single-line clickable rows before tiny
    # nested hover/sub-buttons so one session row does not consume 3 badge slots.
    tagged = ([(0, 0 if (r in prio_set or _is_single_line_row(r, scale)) else 1, r) for r in uia_rects]
              + [(1, 0, r) for r in uia_text_rects]
              + [(2, 0 if r[3] - r[1] <= big else 1, r) for r in visual_rects]
              + [(3, 0, r) for r in backup_rects])
    tagged.sort(key=lambda item: (item[0], item[1], _rank(item[2], item[0])))
    kept = []
    min_center_dist = 20. * scale
    for prio, sub, r in tagged:
        rc = center(r)
        dup = False
        for k_prio, _, k in kept:
            kc = center(k)
            if _iou(r, k) >= 0.35 or math.hypot(rc[0] - kc[0], rc[1] - kc[1]) < min_center_dist:
                dup = True
                break
            # Skip redundant inner labels or nested tiny hover buttons inside an
            # already-kept single-line clickable row (e.g. sidebar session items).
            if _contains_mostly(k, r) and not (prio == 3 and k[3] - k[1] > big):
                if prio > 0 or (k_prio == 0 and _is_single_line_row(k, scale)
                                and (r[2] - r[0]) <= 56. * scale):
                    dup = True
                    break
        if not dup:
            kept.append((prio, sub, r))
    # Final ranking: buttons/toggles and nearest to gaze inside prefer_rect first.
    kept.sort(key=lambda item: _rank(item[2], item[0]))
    return [r for _, _, r in kept[:limit]]


class OmniDetector:
    """Local CPU UI element detector powered by Microsoft OmniParser icon_detect
    (YOLOv8 ONNX, 12 MB, ~27 ms per crop on CPU)."""

    INPUT_SIZE = 640
    CONF = 0.14
    NMS_IOU = 0.45

    def __init__(self, model_path=OMNI_MODEL, use_gpu=True):
        self.session = None
        self.input_name = None
        self.model_path = model_path
        self.use_gpu = bool(use_gpu)
        self.provider = "CPUExecutionProvider"
        from gaze import GPU_LOCK
        self.lock = GPU_LOCK
        self._load_session()

    def _load_session(self):
        if not self.model_path or not os.path.isfile(self.model_path):
            self.session = None
            return
        from gaze import make_ort_session
        try:
            sess = make_ort_session(self.model_path, use_gpu=self.use_gpu, cpu_threads=4)
            self.session = sess
            self.input_name = sess.get_inputs()[0].name
            provs = sess.get_providers()
            self.provider = provs[0] if provs else "CPUExecutionProvider"
        except Exception:
            if self.use_gpu:
                try:
                    sess = make_ort_session(self.model_path, use_gpu=False, cpu_threads=4)
                    self.session = sess
                    self.input_name = sess.get_inputs()[0].name
                    self.provider = "CPUExecutionProvider"
                    return
                except Exception:
                    pass
            self.session = None

    def set_use_gpu(self, use_gpu):
        want = bool(use_gpu)
        if want == self.use_gpu and self.session is not None:
            return
        with self.lock:
            self.use_gpu = want
            self.session = None
            self._load_session()

    @property
    def available(self):
        return self.session is not None

    def warmup(self):
        if self.session is None:
            return
        import numpy as np
        blank = np.zeros((1, 3, self.INPUT_SIZE, self.INPUT_SIZE), dtype=np.float32)
        with self.lock:
            self.session.run(None, {self.input_name: blank})

    def detect(self, shot_bgra, origin, scale=1.0, conf=None):
        """Return [(x0, y0, x1, y1), ...] clickable UI boxes in screen coordinates."""
        if self.session is None or shot_bgra is None:
            return []
        import cv2
        import numpy as np

        arr = np.asarray(shot_bgra)
        if arr.ndim != 3 or arr.shape[0] < 20 or arr.shape[1] < 20:
            return []
        bgr = arr[:, :, :3]
        h, w = bgr.shape[:2]
        sz = self.INPUT_SIZE
        r = min(sz / float(w), sz / float(h))
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad[:nh, :nw] = resized
        rgb = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)

        with self.lock:
            out = self.session.run(None, {self.input_name: inp})[0]

        thresh = self.CONF if conf is None else float(conf)
        preds = out[0].T  # (N, 5): cx, cy, bw, bh, score
        keep = preds[preds[:, 4] >= thresh]
        if len(keep) == 0:
            return []
        ox, oy = origin
        raw_boxes, scores = [], []
        max_w, max_h = 460. * scale, 96. * scale
        min_side = 8. * scale
        for cx, cy, bw, bh, sc in keep:
            x0 = max(0., (float(cx) - float(bw) * .5) / r)
            y0 = max(0., (float(cy) - float(bh) * .5) / r)
            x1 = min(float(w), (float(cx) + float(bw) * .5) / r)
            y1 = min(float(h), (float(cy) + float(bh) * .5) / r)
            rw, rh = x1 - x0, y1 - y0
            if rw < min_side or rh < min_side or rw > max_w or rh > max_h:
                continue
            raw_boxes.append([int(round(x0)), int(round(y0)), int(round(rw)), int(round(rh))])
            scores.append(float(sc))
        if not raw_boxes:
            return []
        idxs = cv2.dnn.NMSBoxes(raw_boxes, scores, thresh, self.NMS_IOU)
        if len(idxs) == 0:
            return []
        result = []
        for idx in idxs.flatten().tolist():
            x, y, rw, rh = raw_boxes[idx]
            result.append((x + ox, y + oy, x + rw + ox, y + rh + oy))
        return result


class AetherDetector(OmniDetector):
    """AetherUI v6 Nano (Apache-2.0, 13 MB ONNX): UI element boxes from a screenshot."""

    CONF = 0.20
    NMS_IOU = 0.55
    MAX_W, MAX_H = 700., 420.

    def __init__(self, model_path=AETHER_MODEL, use_gpu=True):
        super().__init__(model_path, use_gpu=use_gpu)

    def detect(self, shot_bgra, origin, scale=1.0, conf=None):
        """Return [(x0, y0, x1, y1), ...] clickable UI boxes in screen coordinates."""
        if self.session is None or shot_bgra is None:
            return []
        import cv2
        import numpy as np

        arr = np.asarray(shot_bgra)
        if arr.ndim != 3 or arr.shape[0] < 20 or arr.shape[1] < 20:
            return []
        bgr = arr[:, :, :3]
        h, w = bgr.shape[:2]
        # The model expects dark screens brightened: gamma 0.6 at mean luma <= 70, none from 100.
        luma = float((bgr[::8, ::8].astype(np.float32) @ np.array([.114, .587, .299], np.float32)).mean())
        gamma = float(np.interp(luma, [70., 100.], [.6, 1.]))
        if gamma < .999:
            bgr = cv2.LUT(np.ascontiguousarray(bgr), np.rint((np.arange(256) / 255.) ** gamma * 255.).astype(np.uint8))
        # Always one square size: DirectML recompiles (~0.6 s) for every new input shape.
        sz = self.INPUT_SIZE
        r = sz / float(max(w, h))
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        px, py = (sz - nw) // 2, (sz - nh) // 2
        pad = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        inp = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

        with self.lock:
            logits, boxes = self.session.run(["logits", "pred_boxes"], {self.input_name: inp})
        prob = 1. / (1. + np.exp(-logits[0].max(-1)))
        thresh = self.CONF if conf is None else float(conf)
        rects, scores = [], []
        for (cx, cy, bw, bh), p in zip(boxes[0][prob >= thresh], prob[prob >= thresh]):
            x0, y0 = max(0., ((cx - bw / 2) * sz - px) / r), max(0., ((cy - bh / 2) * sz - py) / r)
            x1, y1 = min(float(w), ((cx + bw / 2) * sz - px) / r), min(float(h), ((cy + bh / 2) * sz - py) / r)
            rw, rh = x1 - x0, y1 - y0
            if min(rw, rh) < 8. * scale or rw > self.MAX_W * scale or rh > self.MAX_H * scale:
                continue
            rects.append([int(round(x0)), int(round(y0)), int(round(rw)), int(round(rh))])
            scores.append(float(p))
        if not rects:
            return []
        ox, oy = origin
        keep = np.asarray(cv2.dnn.NMSBoxes(rects, scores, thresh, self.NMS_IOU)).reshape(-1)
        return [(x + ox, y + oy, x + rw + ox, y + rh + oy) for x, y, rw, rh in (rects[i] for i in keep)]


_OMNI = None
_AETHER = None
_ACTIVE = "aether"
_DETECTOR_LOCK = threading.Lock()


def available_detectors():
    """Detectors whose model file is here. The public ZIP ships AetherUI only."""
    files = {"aether": AETHER_MODEL, "omni": OMNI_MODEL}
    return tuple(k for k in VALID_DETECTORS if os.path.isfile(files[k]))


def use_detector(kind):
    """Choose what finds buttons in the screenshot: "aether" or "omni" (the previous one)."""
    global _ACTIVE
    if kind in VALID_DETECTORS:
        _ACTIVE = kind


def aether_detector(use_gpu=None):
    global _AETHER
    with _DETECTOR_LOCK:
        if _AETHER is None:
            _AETHER = AetherDetector(use_gpu=(True if use_gpu is None else use_gpu))
        elif use_gpu is not None:
            _AETHER.set_use_gpu(use_gpu)
        return _AETHER


def ui_detector(use_gpu=None):
    """The chosen detector, or the other one when its model file is missing."""
    first, second = ((aether_detector, omni_detector) if _ACTIVE == "aether" else (omni_detector, aether_detector))
    det = first(use_gpu)
    return det if det.available else second(use_gpu)


def omni_detector(use_gpu=None):
    """Return a shared OmniDetector instance (available=False if ONNX/weights absent)."""
    global _OMNI
    if _OMNI is None:
        _OMNI = OmniDetector(use_gpu=(True if use_gpu is None else use_gpu))
    elif use_gpu is not None:
        _OMNI.set_use_gpu(use_gpu)
    return _OMNI


def find_candidates(gaze_pt, limit=len(KEYS), uia_timeout=UIA_TIMEOUT, info=None):
    """Locate up to `limit` clickable targets around gaze_pt using UIA + a UI detector + vision.

    Runs UIA in parallel with screenshot + detector/OpenCV and caps the UIA wait
    so a busy or reloading browser never blocks or drops click hints. `info`, a dict,
    receives numbers for the log: detector, time, and where each target came from.
    """
    from mss import MSS
    from screens import scale_at
    from switcher import desktop_bounds

    scale = max(1.0, scale_at(gaze_pt))
    radius = round(SEARCH_RADIUS * scale)
    bounds = desktop_bounds()   # near a border, targets on both monitors count
    gx, gy = float(gaze_pt[0]), float(gaze_pt[1])

    t0 = time.monotonic()
    target_root, prefer_rect = _target_window((gx, gy), scale)
    uia_res = [[], [], {}, set()]
    uia_done = threading.Event()

    def _run_uia():
        try:
            names = {}
            btn_rects = set()
            t1, t2 = _uia_candidates((gx, gy), radius, scale, root=target_root, names=names, button_rects=btn_rects)
            uia_res[0], uia_res[1], uia_res[2], uia_res[3] = t1, t2, names, btn_rects
        except Exception:
            pass
        finally:
            uia_done.set()

    threading.Thread(target=_run_uia, daemon=True).start()

    vis = []
    omni_boxes = []
    shot = det = None
    x0 = max(bounds[0], round(gx - radius))
    y0 = max(bounds[1], round(gy - radius))
    x1 = min(bounds[2], round(gx + radius))
    y1 = min(bounds[3], round(gy + radius))
    if x1 - x0 >= 40 and y1 - y0 >= 40:
        try:
            with MSS() as sct:
                shot = sct.grab({"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0})
            det = ui_detector()
            if det.available:
                omni_boxes = [r for r in det.detect(shot, (x0, y0), scale) if gap(r, (gx, gy)) <= radius]
            vis = [r for r in visual_candidates(shot, (x0, y0), scale) if gap(r, (gx, gy)) <= radius]
        except Exception:
            vis = []
            omni_boxes = []
            shot = None

    remaining = max(0.0, t0 + float(uia_timeout) - time.monotonic())
    uia_done.wait(remaining)
    uia_interactive, uia_text, uia_names, uia_buttons = (
        (uia_res[0], uia_res[1], uia_res[2], uia_res[3]) if uia_done.is_set() else ([], [], {}, set())
    )

    if shot is not None and uia_interactive:
        uia_interactive = filter_invisible_uia(uia_interactive, shot, (x0, y0), scale)
        raw_to_tight = {}
        tightened = tighten_uia_rects(uia_interactive, shot, (x0, y0), scale)
        for old_r, new_r in zip(uia_interactive, tightened):
            raw_to_tight[old_r] = new_r
            if old_r in uia_names and new_r not in uia_names:
                uia_names[new_r] = uia_names[old_r]
        uia_buttons = {raw_to_tight.get(r, r) for r in uia_buttons if r in raw_to_tight}
        uia_interactive = tightened

    # OpenCV text/icon finds back up the detector: AetherUI wins where they overlap,
    # while OmniParser keeps the original equal ranking. When UIA already found several
    # real buttons/toggles near the gaze, drop noisy OpenCV backup blobs so hints stay
    # focused on actual buttons and toggle switches.
    backup = isinstance(det, AetherDetector) and bool(omni_boxes)
    use_backup = vis if (backup and len(uia_buttons) < 4) else ()
    picked = merge_candidates(uia_interactive, omni_boxes if backup else omni_boxes + vis, (gx, gy),
                              limit=limit, scale=scale, uia_text_rects=uia_text, prefer_rect=prefer_rect,
                              backup_rects=use_backup, priority_rects=uia_buttons)
    if info is not None:
        groups = (("uia", set(uia_interactive)), ("text", set(uia_text)), ("model", set(omni_boxes)))
        labels = [_label_for_rect(r, uia_names) for r in picked]
        info.update(det="aether" if isinstance(det, AetherDetector) else "omni",
                    ms=round((time.monotonic() - t0) * 1000), uia_ok=uia_done.is_set(),
                    src=[next((name for name, rects in groups if r in rects), "cv") for r in picked],
                    labels=labels)
    return picked


def _label_for_rect(rect, uia_names):
    """Find the best UIA label for ``rect`` (exact hit or highest-IoU overlap)."""
    if not uia_names:
        return ""
    if rect in uia_names:
        return uia_names[rect]
    best_score, best_name = 0.25, ""
    for u_rect, u_name in uia_names.items():
        if not u_name:
            continue
        score = max(_iou(rect, u_rect), 0.5 if (_contains_mostly(u_rect, rect) or _contains_mostly(rect, u_rect)) else 0.0)
        if score > best_score:
            best_score, best_name = score, u_name
    return best_name


def find_foreground_buttons(hwnd=None, gaze_pt=None, limit=400):
    """Return ``[(label, rect), ...]`` for visible clickable controls in the target window(s).

    Checks both the window under ``gaze_pt`` (if any) and the foreground window so speaking
    a button name works even when TabunKoko itself currently has focus.
    """
    import comtypes
    import comtypes.client

    roots = []
    if gaze_pt is not None:
        h_gaze = user.WindowFromPoint(w.POINT(round(gaze_pt[0]), round(gaze_pt[1])))
        if h_gaze:
            r_gaze = user.GetAncestor(h_gaze, 2) or h_gaze
            if r_gaze:
                roots.append(r_gaze)
    h_fg = hwnd or user.GetForegroundWindow()
    if h_fg:
        r_fg = user.GetAncestor(h_fg, 2) or h_fg
        if r_fg and r_fg not in roots:
            roots.append(r_fg)
    if not roots:
        return []
    comtypes.CoInitialize()
    try:
        module = comtypes.client.GetModule("UIAutomationCore.dll")
        ui = comtypes.client.CreateObject(module.CUIAutomation, interface=module.IUIAutomation)
        prop, either = ui.CreatePropertyCondition, ui.CreateOrCondition

        cond = prop(30031, True)  # IsInvokePatternAvailable
        for pid in (30041, 30036, 30028):
            cond = either(cond, prop(pid, True))
        for ctrl in (50000, 50002, 50003, 50004, 50005, 50007, 50011, 50013, 50019, 50024, 50029):
            cond = either(cond, prop(30003, ctrl))

        cache = ui.CreateCacheRequest()
        for pid in (30001, 30022, 30010, 30005):  # BoundingRect, Offscreen, Enabled, Name
            cache.AddProperty(pid)

        out = []
        seen = set()
        for root in roots:
            try:
                found = ui.ElementFromHandle(root).FindAllBuildCache(4, cond, cache)
            except Exception:
                continue
            for i in range(found.Length):
                el = found.GetElement(i)
                if el.CachedIsOffscreen or not el.CachedIsEnabled:
                    continue
                name = (el.CachedName or "").strip()
                if not name:
                    continue
                b = el.CachedBoundingRectangle
                bw, bh = b.right - b.left, b.bottom - b.top
                if bw < 8 or bh < 8 or bw > 900 or bh > 240:
                    continue
                rect = (int(b.left), int(b.top), int(b.right), int(b.bottom))
                key = (name, rect)
                if key in seen:
                    continue
                seen.add(key)
                out.append((name, rect))
                if len(out) >= limit:
                    break
            if len(out) >= limit:
                break
        if gaze_pt is not None:
            out.sort(key=lambda item: gap(item[1], gaze_pt))
        return out
    except Exception:
        return []
    finally:
        comtypes.CoUninitialize()


def release_modifiers():
    """Release any currently held Shift/Alt keys before clicking so holding
    Right Shift or Right Alt while pressing a hint letter still sends a plain click."""
    for vk in MODIFIER_VKS:
        if user.GetAsyncKeyState(vk) & 0x8000:
            user.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


class HotkeyCapture:
    """Temporarily captures badge keys (plus Space/Enter/Esc) via Win32
    RegisterHotKey so pressing a badge letter never types into the active app,
    even while Shift or Alt is still held down."""

    def __init__(self, keys, on_pick):
        self.keys = list(keys)
        self.on_pick = on_pick
        self.tid = None
        self.thread = None
        self.stopped = threading.Event()

    @staticmethod
    def bindings_for(keys):
        base = [(k, KEY_VKS[k]) for k in keys if k in KEY_VKS]
        base.extend([("ENTER", VK_RETURN), ("ENTER", VK_SPACE), ("CANCEL", VK_ESCAPE)])
        return [(tag, mod, vk) for tag, vk in base for mod in HOTKEY_MODS]

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stopped.set()
        if self.tid is not None:
            user.PostThreadMessageW(self.tid, WM_QUIT, 0, 0)

    def _run(self):
        self.tid = ctypes.windll.kernel32.GetCurrentThreadId()
        id_map = {}
        next_id = 1
        for tag, mod, vk in self.bindings_for(self.keys):
            if user.RegisterHotKey(None, next_id, mod, vk):
                id_map[next_id] = tag
                next_id += 1
        try:
            msg = w.MSG()
            while not self.stopped.is_set() and user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam in id_map:
                    self.on_pick(id_map[msg.wParam])
                    break
        finally:
            for hid in id_map:
                user.UnregisterHotKey(None, hid)


class CandidateOverlay:
    """Click-through topmost blue rectangles + home-row badge labels."""

    def __init__(self, root, colors):
        self.root = root
        self.colors = colors
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.0)
        self.win.configure(bg=KEY_COLOR)
        self.win.attributes("-transparentcolor", KEY_COLOR)
        self.win.geometry("1x1+0+0")
        self.canvas = tk.Canvas(self.win, bg=KEY_COLOR, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.win.update_idletasks()
        self._style()
        self.visible = False

    def _hwnd(self):
        return w.HWND(user.GetAncestor(w.HWND(self.win.winfo_id()), 2))

    def _style(self):
        hwnd = self._hwnd()
        user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | EXSTYLE)

    def show(self, items, gaze_pt=None):
        """Render [(key, (x0, y0, x1, y1)), ...] as semi-transparent circular
        key badges centered directly on each exact click point."""
        if not items:
            self.hide()
            return
        from screens import scale_at
        from switcher import desktop_bounds
        bx0, by0, bx1, by1 = desktop_bounds()
        scale = max(1.0, scale_at(center(items[0][1]) if gaze_pt is None else gaze_pt))
        r_badge = max(11, round(12 * scale))
        pad = r_badge + round(16 * scale)
        pts = [center(r) for _, r in items]
        xs = [round(p[0]) for p in pts]
        ys = [round(p[1]) for p in pts]
        if gaze_pt is not None:
            xs.append(round(gaze_pt[0]))
            ys.append(round(gaze_pt[1]))
        x0 = max(bx0, min(xs) - pad)
        y0 = max(by0, min(ys) - pad)
        x1 = min(bx1, max(xs) + pad)
        y1 = min(by1, max(ys) + pad)
        w_box, h_box = max(1, x1 - x0), max(1, y1 - y0)

        c = self.canvas
        c.configure(width=w_box, height=h_box)
        c.delete("all")
        font = ("Segoe UI", max(10, round(11 * scale)), "bold")
        ring_w = max(1, round(1.5 * scale))

        if gaze_pt is not None:
            gx, gy = gaze_pt[0] - x0, gaze_pt[1] - y0
            r_g = round(5 * scale)
            c.create_oval(gx - r_g, gy - r_g, gx + r_g, gy + r_g, outline="#ff4d8d", width=2)

        # Draw farthest first so the closest candidate ('A') always stays on top.
        for idx in range(len(items) - 1, -1, -1):
            key, _ = items[idx]
            cx, cy = pts[idx][0] - x0, pts[idx][1] - y0
            badge_bg = "#0284c7" if idx == 0 else "#1d4ed8"
            border_col = "#7dd3fc" if idx == 0 else "#bfdbfe"
            c.create_oval(cx - r_badge - 1, cy - r_badge - 1, cx + r_badge + 1, cy + r_badge + 1,
                          fill="#0f172a", outline="")
            c.create_oval(cx - r_badge, cy - r_badge, cx + r_badge, cy + r_badge,
                          fill=badge_bg, outline=border_col, width=ring_w)
            c.create_text(cx, cy, text=key, fill="#ffffff", font=font)

        self.win.geometry(f"{w_box}x{h_box}+{x0}+{y0}")
        self.win.update_idletasks()
        self._style()
        user.SetWindowPos(self._hwnd(), w.HWND(-1), 0, 0, 0, 0, NOACTIVATE)
        self.win.attributes("-alpha", .72)
        self.visible = True

    def hide(self):
        if self.visible:
            self.win.attributes("-alpha", 0.0)
            self.canvas.delete("all")
            self.visible = False
