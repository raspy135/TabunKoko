"""Gaze-first pointer with precision hand fine-tuning.

On activation, webcam gaze jumps the cursor near where the user is looking
(once per activation, never fighting the hand afterward). The hand then
fine-tunes the cursor with distance-normalized One-Euro filtering and
pre-pinch stabilization. Clicking happens only on the user's pinch.
"""
from collections import deque
import ctypes
from ctypes import wintypes as w
import math
import os
import threading
import time
from focus_actions import user
from screens import scale_at

RADIUS = 260        # px around the aim point to screenshot when UI Automation has nothing
STICKY = 110        # px a new target must win by before the cursor moves on
REFRESH = 1.0       # s between UI Automation snapshots of one window
TICK = .03
GAZE_TICK = .015    # s between gaze-jump checks, apart from the slower target lookup

user.WindowFromPoint.argtypes = (w.POINT,)
user.WindowFromPoint.restype = w.HWND
user.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
user.GetCursorPos.argtypes = (ctypes.POINTER(w.POINT),)


def gap(rect, point):
    """Distance from point to rect; 0 inside."""
    x, y = point
    dx = max(rect[0] - x, 0, x - rect[2])
    dy = max(rect[1] - y, 0, y - rect[3])
    return math.hypot(dx, dy)


def center(rect):
    return (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2


def score(rect, point):
    # Prefer the element under or nearest the gaze, then the one whose
    # center is closest, so a wide row does not beat a nearby button.
    cx, cy = center(rect)
    return gap(rect, point) + .25 * math.hypot(cx - point[0], cy - point[1])


def choose(rects, point, current=None, radius=RADIUS, sticky=STICKY):
    near = [r for r in rects if gap(r, point) <= radius]
    if not near:
        return None
    best = min(near, key=lambda r: score(r, point))
    if current is not None:
        kept = [r for r in near if same(r, current)]
        if kept and score(kept[0], point) <= score(best, point) + sticky:
            return kept[0]
    return best


def clamp(point, rect):
    return (min(max(point[0], rect[0]), rect[2] - 1), min(max(point[1], rect[1]), rect[3] - 1))


def inside(point, rect):
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


def visible_part(window, screen, smallest=40):
    """The part of a window rect on screen, or the whole screen if too little shows."""
    box = (max(window[0], screen[0]), max(window[1], screen[1]),
           min(window[2], screen[2]), min(window[3], screen[3]))
    return box if box[2] - box[0] >= smallest and box[3] - box[1] >= smallest else screen


def same(a, b, slack=4):
    return a is not None and b is not None and all(abs(x - y) <= slack for x, y in zip(a, b))


def usable(rect, screen):
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    return (4 <= width <= .45 * (screen[2] - screen[0]) and 4 <= height <= .35 * (screen[3] - screen[1]))


def visual_boxes(shot_bgra, origin, scale):
    """Control-shaped boxes in a screenshot: closed, roughly rectangular contours."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(np.asarray(shot_bgra), cv2.COLOR_BGRA2GRAY)
    edges = cv2.Canny(gray, 45, 115)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (10 * scale <= bw <= 140 * scale and 10 * scale <= bh <= 60 * scale and .5 <= bw / bh <= 8):
            continue
        fill = cv2.contourArea(c) / max(1, bw * bh)
        if fill < .55:
            continue
        boxes.append((x + origin[0], y + origin[1], x + bw + origin[0], y + bh + origin[1]))
    return boxes


class HandNudge:
    """Distance-invariant, One-Euro filtered relative cursor motion.

    Filters out tremor while holding still, tracks fast travel with minimal
    lag, normalizes by palm size so distance from camera does not alter
    sensitivity, and supports smooth pre-pinch braking.
    """
    MIN_CUTOFF = 1.4   # Hz: strong smoothing while still / micro-aiming
    BETA = 1.8         # cutoff increase per (hand-size / s)
    D_CUTOFF = 1.0     # Hz: derivative smoothing
    DEAD_SPEED = .14   # hand-sizes / s: soft deadzone absorbing tremor
    FAST_SPEED = 2.6   # hand-sizes / s: reaches full fast gain
    SLOW_GAIN = .24    # screen widths per hand-size (fine precision)
    FAST_GAIN = 1.15   # screen widths per hand-size (rapid cross-screen travel)
    MAX_JUMP = .65     # hand-sizes in one frame: ignore landmark glitches

    def __init__(self, screen_width=3840, camera_width=640, sensitivity=1.0):
        self.screen_width = float(screen_width)
        self.default_size = max(20., camera_width / 8.)
        self.sensitivity = float(sensitivity)
        self.reset()

    def reset(self):
        self.raw = self.filtered = self.d_filtered = None
        self.last_t = None

    @staticmethod
    def _alpha(dt, cutoff):
        r = 2. * math.pi * cutoff * dt
        return r / (r + 1.)

    def step(self, point, hold=False, *, size=None, now=None, dt=None, brake=1.0):
        if point is None or hold:
            self.reset()
            return 0., 0.
        x, y = float(point[0]), float(point[1])
        hand_size = max(20., float(size)) if size is not None else self.default_size
        if dt is None:
            if now is not None and self.last_t is not None:
                dt = max(1e-3, min(.15, now - self.last_t))
            else:
                dt = 1. / 30.
        if now is not None:
            self.last_t = now
        if self.raw is None:
            self.raw = self.filtered = (x, y)
            self.d_filtered = (0., 0.)
            return 0., 0.
        raw_dx = (x - self.raw[0]) / hand_size
        raw_dy = (y - self.raw[1]) / hand_size
        if math.hypot(raw_dx, raw_dy) > self.MAX_JUMP:
            self.reset()
            self.raw = self.filtered = (x, y)
            self.d_filtered = (0., 0.)
            self.last_t = now
            return 0., 0.
        self.raw = (x, y)
        a_d = self._alpha(dt, self.D_CUTOFF)
        vx = self.d_filtered[0] + a_d * (raw_dx / dt - self.d_filtered[0])
        vy = self.d_filtered[1] + a_d * (raw_dy / dt - self.d_filtered[1])
        self.d_filtered = (vx, vy)
        cutoff = self.MIN_CUTOFF + self.BETA * math.hypot(vx, vy)
        a = self._alpha(dt, cutoff)
        fx = self.filtered[0] + a * (x - self.filtered[0])
        fy = self.filtered[1] + a * (y - self.filtered[1])
        dx_n = (fx - self.filtered[0]) / hand_size
        dy_n = (fy - self.filtered[1]) / hand_size
        self.filtered = (fx, fy)
        speed = math.hypot(dx_n, dy_n) / dt
        if speed <= self.DEAD_SPEED or brake <= 0.:
            return 0., 0.
        eff = speed - self.DEAD_SPEED
        scale = eff / speed
        t = min(1., eff / self.FAST_SPEED)
        gain = (self.SLOW_GAIN + (self.FAST_GAIN - self.SLOW_GAIN) * (t ** 1.35))
        gain *= self.screen_width * self.sensitivity * min(1., float(brake))
        return dx_n * scale * gain, dy_n * scale * gain


class GazePointer:
    """Gaze-first jump on activation; uninterrupted hand fine-tuning afterward.

    On activation, gaze jumps the cursor near where the user is looking once,
    then hands full control to the hand (never jumping away mid-aim unless
    auto_rejump is explicitly enabled or rejump() is called). A short aim
    history rolls back small pre-pinch hand twitches so clicks stay accurate.
    """
    JUMP = 520          # px: gaze distance for optional auto_rejump
    DWELL = .2          # s:  dwell time for optional auto_rejump
    QUIET = .4          # s:  quiet hand window for optional auto_rejump
    SNAP = 40           # px: edge snap radius for nearby clickable elements
    DRIFT = .01         # of screen width: net hand travel that counts as deliberate
    DRIFT_TIME = .25    # s:  drift integration window
    ROLLBACK_LOOKBACK = .11  # s: lookback to undo small pinch-onset twitches
    ROLLBACK_MAX_PX = 45.    # px: maximum twitch distance eligible for rollback
    CLICK_FREEZE = .15  # s: brief post-click settle

    def __init__(self, on_target, *, auto_rejump=False, constrain_to_window=False, on_click=None):
        self.on_target = on_target  # called with a rect, or None, when the target changes
        self.on_click = on_click    # optional (gaze_jump_pos, click_pos) callback for drift learning
        self.auto_rejump = auto_rejump
        self.constrain_to_window = constrain_to_window
        self.active = False
        self.gaze = None            # (x, y) smoothed, screen pixels, or None
        self.aim = None
        self.target = None
        self.last_jump = None
        self.frozen_until = 0.
        self.moved_at = 0.
        self.away_since = None
        self.jumped = False
        self.lock = threading.Lock()
        self.cache = {}
        self.drift = (0., 0., 0.)   # time, x, y of recent net hand travel
        self.history = deque()      # (time, aim, target) for pre-pinch rollback
        self.pinch_anchor = None    # (aim, target) locked at pinch close
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._gaze_loop, daemon=True).start()

    def start(self, initial_gaze=None):
        point = w.POINT()
        user.GetCursorPos(ctypes.byref(point))
        now = time.monotonic()
        with self.lock:
            bounds = self._bounds()
            if initial_gaze is not None:
                aim = clamp(initial_gaze, bounds)
                user.SetCursorPos(round(aim[0]), round(aim[1]))
                self.aim, self.gaze, self.target, self.away_since = aim, initial_gaze, None, None
                self.last_jump = aim
                self.jumped = True
            else:
                aim = clamp((point.x, point.y), bounds)
                if aim != (point.x, point.y):
                    user.SetCursorPos(round(aim[0]), round(aim[1]))
                self.aim, self.gaze, self.target, self.away_since = aim, None, None, None
                self.last_jump = None
                self.jumped = False
            self.drift = (0., 0., 0.)
            self.pinch_anchor = None
            self.history.clear()
            self.history.append((now, aim, None))
        self.active = True

    def end(self):
        self.active = False
        self.target = None
        self.pinch_anchor = None

    def rejump(self):
        """Allow the next gaze sample to jump the cursor once."""
        with self.lock:
            self.jumped = False
            self.away_since = None

    def _screen(self):
        vx = user.GetSystemMetrics(76)
        vy = user.GetSystemMetrics(77)
        vw = user.GetSystemMetrics(78)
        vh = user.GetSystemMetrics(79)
        if vw > 0 and vh > 0:
            return (vx, vy, vx + vw, vy + vh)
        return (0, 0, user.GetSystemMetrics(0), user.GetSystemMetrics(1))

    def _bounds(self):
        """Full virtual desktop by default, or active window if constrain_to_window is True."""
        screen = self._screen()
        if not getattr(self, "constrain_to_window", False):
            return screen
        hwnd = user.GetForegroundWindow()
        if not hwnd or hwnd == user.GetShellWindow():
            return screen
        pid = w.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            return screen
        r = w.RECT()
        # The DWM frame excludes the invisible resize border around windows.
        if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:
            if not user.GetWindowRect(hwnd, ctypes.byref(r)):
                return screen
        return visible_part((r.left, r.top, r.right, r.bottom), screen)

    def _record(self, now, aim, target):
        history = getattr(self, "history", None)
        if history is None:
            return
        history.append((now, aim, target))
        while len(history) > 1 and now - history[0][0] > .30:
            history.popleft()

    def _put(self, x, y, now=None):
        x, y = clamp((x, y), self._bounds())
        self.aim = (x, y)
        now = time.monotonic() if now is None else now
        self._record(now, self.aim, self.target)
        if now >= self.frozen_until:
            user.SetCursorPos(round(x), round(y))

    def nudge(self, dx, dy):
        """Called from the camera thread with the hand's screen delta."""
        if not self.active or (dx == 0 and dy == 0) or time.monotonic() < self.frozen_until:
            return
        now = time.monotonic()
        with self.lock:
            if self.aim is not None:
                screen = self._screen()
                if self.deliberate(dx, dy, now, max(1, screen[2] - screen[0])):
                    self.moved_at = now
                self._put(self.aim[0] + dx, self.aim[1] + dy, now)

    def begin_pinch(self, now=None):
        """Lock aim when a pinch closes, rolling back any small pinch-onset twitch."""
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.aim is None:
                self.pinch_anchor = None
                return
            chosen_aim, chosen_target = self.aim, self.target
            history = getattr(self, "history", None)
            if history:
                cutoff = now - self.ROLLBACK_LOOKBACK
                earlier = None
                for t, aim, target in history:
                    if t <= cutoff:
                        earlier = (aim, target)
                    else:
                        break
                if earlier is not None:
                    e_aim, e_target = earlier
                    if math.hypot(self.aim[0] - e_aim[0], self.aim[1] - e_aim[1]) <= self.ROLLBACK_MAX_PX:
                        chosen_aim, chosen_target = e_aim, e_target
                        self.aim = chosen_aim
                        if now >= self.frozen_until:
                            user.SetCursorPos(round(chosen_aim[0]), round(chosen_aim[1]))
            self.pinch_anchor = (chosen_aim, chosen_target)

    def cancel_pinch(self):
        with self.lock:
            self.pinch_anchor = None

    def deliberate(self, dx, dy, now, screen_width):
        """True once the hand really travels. A raised palm trembles back and
        forth; that motion cancels out here and does not hold off the gaze."""
        last, x, y = self.drift
        keep = math.exp(-max(0., now - last) / self.DRIFT_TIME)
        x, y = x * keep + dx, y * keep + dy
        self.drift = (now, x, y)
        return math.hypot(x, y) > self.DRIFT * screen_width

    def freeze(self, seconds):
        """Hold the cursor still, e.g. while a pinch clicks."""
        self.frozen_until = time.monotonic() + seconds

    def scroll(self, delta):
        """Mouse wheel at the cursor: positive scrolls up, 120 per notch."""
        if self.active and delta:
            user.mouse_event(0x0800, 0, 0, int(delta), 0)  # MOUSEEVENTF_WHEEL

    def click(self):
        self.freeze(self.CLICK_FREEZE)
        with self.lock:
            anchor = getattr(self, "pinch_anchor", None)
            self.pinch_anchor = None
            aim, target = anchor if anchor is not None else (self.aim, self.target)
            jump_pos = getattr(self, "last_jump", None)
            self.last_jump = None
        snapped = False
        click_pos = aim
        if target is not None and (aim is None or not inside(aim, target)):
            click_pos = center(target)
            user.SetCursorPos(round(click_pos[0]), round(click_pos[1]))
            snapped = True
        elif aim is not None:
            user.SetCursorPos(round(aim[0]), round(aim[1]))
        user.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN at the cursor
        user.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
        if snapped and aim is not None:
            user.SetCursorPos(round(aim[0]), round(aim[1]))
        on_click = getattr(self, "on_click", None)
        if on_click is not None and jump_pos is not None and click_pos is not None:
            on_click(jump_pos, click_pos)

    def _follow_gaze(self, now):
        """Jump once to gaze on activation. Never steals cursor mid-aim unless
        auto_rejump is explicitly enabled."""
        gaze, aim = self.gaze, self.aim
        if gaze is None or aim is None:
            return
        if not self.jumped:
            self.jumped = True
            self.away_since = None
            with self.lock:
                self._put(gaze[0], gaze[1], now)
                self.last_jump = self.aim
            return
        if not getattr(self, "auto_rejump", False):
            return
        if now - self.moved_at < self.QUIET:
            self.away_since = None
            return
        if math.hypot(gaze[0] - aim[0], gaze[1] - aim[1]) <= self.JUMP:
            self.away_since = None
            return
        if self.away_since is None:
            self.away_since = now
            return
        if now - self.away_since < self.DWELL:
            return
        self.away_since = None
        with self.lock:
            self._put(gaze[0], gaze[1], now)

    def _gaze_loop(self):
        # Separate from _run, whose UI Automation lookups take up to ~0.2 s.
        while not self.stop.is_set():
            time.sleep(GAZE_TICK)
            now = time.monotonic()
            if self.active and self.aim is not None and now >= self.frozen_until:
                self._follow_gaze(now)

    def _run(self):
        import comtypes
        import comtypes.client
        comtypes.CoInitialize()
        try:
            module = comtypes.client.GetModule("UIAutomationCore.dll")
            ui = comtypes.client.CreateObject(module.CUIAutomation, interface=module.IUIAutomation)
            prop, either = ui.CreatePropertyCondition, ui.CreateOrCondition
            clickable = prop(30031, True)                    # Invoke
            for pid in (30041, 30036, 30028):                # Toggle, SelectionItem, ExpandCollapse
                clickable = either(clickable, prop(pid, True))
            for kind in (50004, 50005):                      # Edit, Hyperlink
                clickable = either(clickable, prop(30003, kind))
            cache = ui.CreateCacheRequest()
            for pid in (30001, 30022, 30010):                # BoundingRectangle, IsOffscreen, IsEnabled
                cache.AddProperty(pid)
            capture = None
            while not self.stop.is_set():
                time.sleep(TICK)
                if not self.active or self.aim is None:
                    continue
                now = time.monotonic()
                if now < self.frozen_until:
                    continue
                point = (round(self.aim[0]), round(self.aim[1]))
                screen = self._screen()
                bounds = self._bounds()
                rects = [r for r in self._elements(ui, clickable, cache, point, screen)
                         if inside(center(r), bounds)]
                if not any(gap(r, point) <= self.SNAP for r in rects):
                    if capture is None:
                        from mss import MSS
                        capture = MSS()
                    rects = [r for r in self._visual(capture, point, screen) if inside(center(r), bounds)]
                target = choose(rects, point, self.target, radius=self.SNAP, sticky=20)
                if not self.active:
                    continue
                if target is None and self.target is not None:
                    self.target = None
                    self.on_target(None)
                elif target is not None and not same(target, self.target):
                    self.target = target
                    self.on_target(target)
        finally:
            comtypes.CoUninitialize()

    def _elements(self, ui, clickable, cache, point, screen):
        hwnd = user.WindowFromPoint(w.POINT(*point))
        root = user.GetAncestor(hwnd, 2) if hwnd else None  # GA_ROOT
        if not root:
            return []
        now = time.monotonic()
        stamp, rects = self.cache.get(root, (0., []))
        if now - stamp < REFRESH:
            return rects
        rects = []
        try:
            found = ui.ElementFromHandle(root).FindAllBuildCache(4, clickable, cache)
            for i in range(found.Length):
                item = found.GetElement(i)
                if item.CachedIsOffscreen or not item.CachedIsEnabled:
                    continue
                b = item.CachedBoundingRectangle
                rect = (b.left, b.top, b.right, b.bottom)
                if usable(rect, screen):
                    rects.append(rect)
        except Exception:
            rects = []
        self.cache = {k: v for k, v in self.cache.items() if now - v[0] < 10}
        self.cache[root] = (now, rects)
        return rects

    def _visual(self, capture, point, screen):
        # Screenshots are the costly part: reuse the last result for 0.25 s
        # unless the gaze moved well away from where it was taken.
        last = getattr(self, "_last_visual", None)
        if last and time.monotonic() - last[0] < .25 and math.hypot(point[0]-last[1][0], point[1]-last[1][1]) < 150:
            return last[2]
        boxes = self._grab_boxes(capture, point, screen)
        self._last_visual = (time.monotonic(), point, boxes)
        return boxes

    def _grab_boxes(self, capture, point, screen):
        x0, y0 = max(screen[0], point[0] - RADIUS), max(screen[1], point[1] - RADIUS)
        x1, y1 = min(screen[2], point[0] + RADIUS), min(screen[3], point[1] + RADIUS)
        if x1 - x0 < 40 or y1 - y0 < 40:
            return []
        scale = scale_at(point)
        try:
            return visual_boxes(capture.grab((x0, y0, x1, y1)), (x0, y0), scale)
        except Exception:
            return []
