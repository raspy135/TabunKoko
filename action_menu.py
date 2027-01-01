"""Shift + a hint letter: a list of other things to do there. Up and Down choose, Enter runs it.

It is always the same few things in the same order, so that fingers can learn it.
"""
from collections import namedtuple
import ctypes
from ctypes import wintypes as w
import time

from gaze_click import NOACTIVATE, CandidateOverlay, release_modifiers
from focus_actions import frame, user

STEP = 24           # px at 100% scaling per arrow key
DEAD_ZONE = 70      # px at 100% scaling: the outline stays put while the eyes wander less than this
BUTTONS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010)}


Action = namedtuple("Action", "label tool to", defaults=(None,))     # to: where the top left corner of a window goes
TASKBAR = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
DESKTOP = {"Progman", "WorkerW"}

_ask = ctypes.WinDLL("user32")      # own copy: these argument types must not reach other modules
_ask.WindowFromPoint.argtypes, _ask.WindowFromPoint.restype = (w.POINT,), w.HWND
_ask.GetAncestor.argtypes, _ask.GetAncestor.restype = (w.HWND, w.UINT), w.HWND
_ask.GetClassNameW.argtypes = (w.HWND, w.LPWSTR, ctypes.c_int)


def window_at(point):
    """The window there, None when it is the desktop or the taskbar, which stay where they are."""
    hwnd = _ask.GetAncestor(_ask.WindowFromPoint(w.POINT(round(point[0]), round(point[1]))), 2)
    text = ctypes.create_unicode_buffer(256)
    _ask.GetClassNameW(hwnd, text, 256)
    return hwnd if hwnd and text.value not in TASKBAR | DESKTOP else None


def same_size_moves(box, area):
    """Where the left edge of a window goes so that it stands left, right or in the middle, as large as it is.
    Where it already is does not count, and neither does a window that fills the width."""
    width, room = box[2] - box[0], area[2] - area[0]
    if width > room * .9:
        return {}
    margin = room * .01
    lefts = {"left": area[0] + margin, "middle": area[0] + (room - width) / 2, "right": area[2] - margin - width}
    out = {}
    for name in ("left", "right", "middle"):    # the sides matter more when there is little room
        left = lefts[name]
        near = min((abs(left - other) for key, other in lefts.items() if key in out), default=room)
        if abs(left - box[0]) > room * .06 and near > room * .06:
            out[name] = round(left)
    return out


class _Placement(ctypes.Structure):
    _fields_ = [("length", w.UINT), ("flags", w.UINT), ("showCmd", w.UINT), ("ptMin", w.POINT),
                ("ptMax", w.POINT), ("normal", w.RECT)]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [("cbSize", w.DWORD), ("monitor", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]


def click(point, button="left", times=1):
    release_modifiers()
    user.SetCursorPos(round(point[0]), round(point[1]))
    time.sleep(.015)
    for i in range(times):
        if i:
            time.sleep(.05)
            user.SetCursorPos(round(point[0]), round(point[1]))     # a nudged mouse would make it two single clicks
        user.mouse_event(BUTTONS[button][0], 0, 0, 0, 0)
        time.sleep(.025)
        user.mouse_event(BUTTONS[button][1], 0, 0, 0, 0)


def drag(start, end, seconds=.3, steps=20):
    """Press, glide, release. The glide lets apps notice that a drag began."""
    release_modifiers()
    user.SetCursorPos(round(start[0]), round(start[1]))
    time.sleep(.03)
    user.mouse_event(BUTTONS["left"][0], 0, 0, 0, 0)
    try:
        time.sleep(.06)
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)
            user.SetCursorPos(round(start[0] + (end[0] - start[0]) * t), round(start[1] + (end[1] - start[1]) * t))
            time.sleep(seconds / steps)
        time.sleep(.12)     # Windows needs a moment at the edge of the screen to offer half of it
    finally:
        user.mouse_event(BUTTONS["left"][1], 0, 0, 0, 0)


def run(action, point, hwnd=None):
    """False when Windows refuses."""
    if action.tool == "right_click":
        click(point, "right")
    elif action.tool == "double_click":
        click(point, times=2)
    elif action.tool == "place_window":
        return move_window(hwnd, action.to)
    return True


def work_area(point):
    """The monitor at a point without its taskbar."""
    find = ctypes.WinDLL("user32")
    find.MonitorFromPoint.argtypes, find.MonitorFromPoint.restype = (w.POINT, w.DWORD), w.HANDLE
    find.GetMonitorInfoW.argtypes = (w.HANDLE, ctypes.c_void_p)
    info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
    find.GetMonitorInfoW(find.MonitorFromPoint(w.POINT(round(point[0]), round(point[1])), 2), ctypes.byref(info))
    r = info.work
    return r.left, r.top, r.right, r.bottom


def fit(size, middle, area):
    """A box of this size around a point, pushed inside the area. Too big: its top left corner shows."""
    out = []
    for i in (0, 1):
        low, high = area[i], area[i + 2] - size[i]
        out.append(round(max(low, min(high, middle[i] - size[i] / 2))))
    return out[0], out[1], out[0] + size[0], out[1] + size[1]


def window_size(hwnd):
    """Visible size of a window once it is no longer maximized."""
    if user.IsZoomed(w.HWND(hwnd)):
        place = _Placement(length=ctypes.sizeof(_Placement))
        user.GetWindowPlacement(w.HWND(hwnd), ctypes.byref(place))
        r = place.normal
        return r.right - r.left, r.bottom - r.top
    x0, y0, x1, y1 = frame(hwnd)
    return x1 - x0, y1 - y0


def move_window(hwnd, corner):
    """Put a window's visible top left corner somewhere, without needing a title bar to grab.
    False when Windows refuses, as it does for apps run as administrator."""
    if user.IsZoomed(w.HWND(hwnd)):
        user.ShowWindow(w.HWND(hwnd), 9)    # SW_RESTORE
    outer = w.RECT()
    user.GetWindowRect(w.HWND(hwnd), ctypes.byref(outer))
    seen = frame(hwnd)      # without the invisible border
    x, y = corner[0] + outer.left - seen[0], corner[1] + outer.top - seen[1]
    return bool(user.SetWindowPos(w.HWND(hwnd), None, round(x), round(y), 0, 0, 0x1 | 0x4 | 0x10))


class Scroll:
    """The arrow keys scroll what was looked at, whichever window is active."""
    NOTCH = 120         # wheel units for a tap
    HELD = 60           # for each repeat of a held key, which come about 30 times a second
    REPEAT = .12        # s: presses closer together than this come from holding the key
    IDLE = 20.          # s without an arrow key until they belong to the active app again

    def __init__(self, point, idle=IDLE):
        self.point, self.began = point, time.monotonic()
        self.until, self.last, self.used = self.began + idle, None, False
        self.part = 0       # what a held key left short of a whole notch

    def step(self, tag, at):
        """Wheel units for an arrow key pressed at that time: positive scrolls up."""
        held = self.last is not None and self.last[0] == tag and at - self.last[1] < self.REPEAT
        self.last, self.until = (tag, at), at + self.IDLE
        # Many apps wait for whole notches: a tap also makes up for the rest, or it would do nothing.
        units = (self.HELD if held else self.NOTCH + self.part) * (1 if tag == "UP" else -1)
        self.part = (self.part + self.HELD) % self.NOTCH if held else 0
        return units

    def turn(self, tag, at):
        if not self.used:       # the wheel goes to whatever is under the cursor
            self.used = True
            release_modifiers()     # Ctrl would zoom, Shift would go sideways
            user.SetCursorPos(round(self.point[0]), round(self.point[1]))
        user.mouse_event(0x0800, 0, 0, self.step(tag, at), 0)   # MOUSEEVENTF_WHEEL


class Carry:
    """Something on its way to a new place: it follows the eyes until an arrow key takes over."""

    def __init__(self, kind, start, size, scale=1., hwnd=None, area=work_area):
        self.kind, self.start, self.size, self.scale, self.hwnd = kind, start, size, scale, hwnd
        self.at, self.by_hand, self.area = tuple(map(float, start)), False, area
        self.until = time.monotonic() + 20.

    def look(self, point):
        if self.by_hand or point is None:
            return
        if max(abs(point[0] - self.at[0]), abs(point[1] - self.at[1])) > DEAD_ZONE * self.scale:
            self.at = float(point[0]), float(point[1])

    def nudge(self, dx, dy):
        x0, y0, x1, y1 = self.box()     # from where it is shown, not from past the edge
        self.by_hand = True
        self.at = (x0 + x1) / 2 + dx * STEP * self.scale, (y0 + y1) / 2 + dy * STEP * self.scale
        self.until = time.monotonic() + 20.

    def box(self):
        if self.kind == "move":
            return fit(self.size, self.at, self.area(self.at))
        x, y = round(self.at[0] - self.size[0] / 2), round(self.at[1] - self.size[1] / 2)
        return x, y, x + self.size[0], y + self.size[1]

    def drop(self):
        x0, y0, x1, y1 = self.box()
        if self.kind == "move":
            return move_window(self.hwnd, (x0, y0))
        drag(self.start, ((x0 + x1) / 2, (y0 + y1) / 2))
        return True


class ActionOverlay(CandidateOverlay):
    """The list beside the picked thing, or the arrow of a drag. Never takes focus or clicks."""

    def _place(self, box):
        x0, y0, x1, y1 = map(round, box)
        self.win.geometry(f"{max(1, x1 - x0)}x{max(1, y1 - y0)}+{x0}+{y0}")
        self.win.update_idletasks()
        self._style()
        user.SetWindowPos(self._hwnd(), w.HWND(-1), 0, 0, 0, 0, NOACTIVATE)
        self.visible = True

    def list(self, rect, rows, chosen, scale, area):
        """rows: the texts; chosen: the place of the selected one, None while there is nothing to choose."""
        c, s = self.canvas, scale
        c.delete("all")
        font = ("Segoe UI", max(10, round(10 * s)))
        row_h, pad = round(30 * s), round(8 * s)
        texts = [c.create_text(0, 0, text=row, font=font, anchor="w") for row in rows]
        width = max(c.bbox(t)[2] - c.bbox(t)[0] for t in texts) + 4 * pad
        c.delete("all")
        height, gap = row_h * len(rows) + 2 * pad, round(12 * s)
        x = rect[2] + gap if rect[2] + gap + width <= area[2] else rect[0] - gap - width
        x = max(area[0], min(area[2] - width, x))
        y = max(area[1], min(area[3] - height, (rect[1] + rect[3]) / 2 - height / 2))
        c.configure(width=width, height=height)
        c.create_rectangle(1, 1, width - 2, height - 2, fill="#0f172a", outline="#bfdbfe", width=max(1, round(s)))
        for i, row in enumerate(rows):
            mid = pad + row_h * (i + .5)
            if i == chosen:
                c.create_rectangle(pad / 2, mid - row_h / 2 + 1, width - pad / 2 - 1, mid + row_h / 2 - 1, fill="#0284c7", outline="")
            c.create_text(2 * pad, mid, text=row, anchor="w", font=font, fill="#94a3b8" if chosen is None else "#ffffff")
        self.win.attributes("-alpha", .95)
        self._place((x, y, x + width, y + height))

    def outline(self, box, text, scale):
        """What is being carried, with the text inside, or below when it is too small for that."""
        c, size = self.canvas, max(10, round(12 * scale))
        c.delete("all")
        width, height = round(box[2] - box[0]), round(box[3] - box[1])
        line = max(3, round(3 * scale))
        words = c.create_text(0, 0, text=text, font=("Segoe UI", size, "bold"), fill="#7dd3fc", justify="center")
        x0, y0, x1, y1 = c.bbox(words)
        below = x1 - x0 + 4 * line > width or y1 - y0 + 4 * line > height
        full_w = max(width, x1 - x0 + 4 * line) if below else width
        full_h = height + (y1 - y0) + 3 * line if below else height
        left = (full_w - width) / 2
        c.configure(width=full_w, height=full_h)
        c.create_rectangle(left + line, line, left + width - line, height - line, outline="#7dd3fc", width=line, fill="")
        c.coords(words, full_w / 2, height + line + (y1 - y0) / 2 if below else height / 2)
        self.win.attributes("-alpha", .92)
        self._place((box[0] - left, box[1], box[0] - left + full_w, box[1] + full_h))

    def arrow(self, start, end, scale):
        """Where the chosen drag goes, so that nothing lands somewhere unexpected."""
        pad = round(24 * scale)
        x0, y0 = min(start[0], end[0]) - pad, min(start[1], end[1]) - pad
        x1, y1 = max(start[0], end[0]) + pad, max(start[1], end[1]) + pad
        c, line, r = self.canvas, max(3, round(4 * scale)), round(7 * scale)
        c.delete("all")
        c.configure(width=round(x1 - x0), height=round(y1 - y0))
        a, b = (start[0] - x0, start[1] - y0), (end[0] - x0, end[1] - y0)
        c.create_oval(a[0] - r, a[1] - r, a[0] + r, a[1] + r, fill="#0284c7", outline="#ffffff", width=max(1, round(scale)))
        c.create_line(*a, *b, fill="#0284c7", width=line, arrow="last", arrowshape=(5 * line, 6 * line, 2.2 * line))
        self.win.attributes("-alpha", .9)
        self._place((x0, y0, x1, y1))
