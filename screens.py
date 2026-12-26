"""Monitors, one gaze calibration per monitor, and which monitor the eyes are on."""
from collections import deque, namedtuple
import ctypes
from ctypes import wintypes as w
import glob
import json
import os
import re
import time

import numpy as np

import gaze
import user_data

OUTER_DOT = np.array([.982, .978])     # the last calibration dot, as a share of the monitor
Screen = namedtuple("Screen", "id rect dpi primary")   # rect: x0, y0, x1, y1 on the virtual desktop

_user = ctypes.WinDLL("user32")     # own instance: argtypes set here do not touch other modules
_ENUM_PROC = ctypes.WINFUNCTYPE(w.BOOL, w.HANDLE, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)


class _MonitorInfo(ctypes.Structure):
    _fields_ = [("cbSize", w.DWORD), ("rcMonitor", w.RECT), ("rcWork", w.RECT), ("dwFlags", w.DWORD),
                ("szDevice", w.WCHAR * 32)]


class _DisplayDevice(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("DeviceName", w.WCHAR * 32), ("DeviceString", w.WCHAR * 128),
                ("StateFlags", w.DWORD), ("DeviceID", w.WCHAR * 128), ("DeviceKey", w.WCHAR * 128)]


_user.EnumDisplayMonitors.argtypes = (w.HDC, ctypes.c_void_p, _ENUM_PROC, w.LPARAM)
_user.GetMonitorInfoW.argtypes = (w.HANDLE, ctypes.c_void_p)
_user.EnumDisplayDevicesW.argtypes = (w.LPCWSTR, w.DWORD, ctypes.c_void_p, w.DWORD)


def list_screens():
    """Attached monitors, the primary one first."""
    found = []

    def visit(handle, _dc, _rect, _data):
        info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
        if _user.GetMonitorInfoW(handle, ctypes.byref(info)):
            device = _DisplayDevice(cb=ctypes.sizeof(_DisplayDevice))
            # The monitor's own id stays the same when the arrangement or the primary monitor changes.
            named = _user.EnumDisplayDevicesW(info.szDevice, 0, ctypes.byref(device), 1) and device.DeviceID
            dpi_x, dpi_y = w.UINT(96), w.UINT(96)
            try:
                ctypes.windll.shcore.GetDpiForMonitor(w.HANDLE(handle), 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
            except (AttributeError, OSError):
                pass
            r = info.rcMonitor
            found.append(Screen(named or info.szDevice, (r.left, r.top, r.right, r.bottom), dpi_x.value or 96,
                                bool(info.dwFlags & 1)))
        return True

    _user.EnumDisplayMonitors(None, None, _ENUM_PROC(visit), 0)
    if not found:
        found = [Screen("screen", (0, 0, _user.GetSystemMetrics(0), _user.GetSystemMetrics(1)), 96, True)]
    return tuple(sorted(found, key=lambda s: (not s.primary, s.rect)))


def screen_at(point, screens):
    """The monitor containing the point, or the nearest one."""
    def away(s):
        x0, y0, x1, y1 = s.rect
        return max(x0 - point[0], 0, point[0] - (x1 - 1)) ** 2 + max(y0 - point[1], 0, point[1] - (y1 - 1)) ** 2
    return min(screens, key=away)


def scale_at(point, screens=None):
    """Windows display scaling (1.0 = 100%) of the monitor at a point."""
    screen = screen_at(point, screens or list_screens())
    dpi = (_user.GetDpiForSystem() or 96) if screen.primary else screen.dpi
    return dpi / 96


class Calibration:
    """What was learned on one monitor. Its points count from that monitor's top left corner."""

    def __init__(self, model, slot, folder, clock=time.time):
        self.model, self.slot, self.folder = model, slot, folder
        self.id = model.get("screen")
        self.size = tuple(model["size"]) if model.get("size") else None
        self.clock = clock
        self._load_drift()

    def _load_drift(self):
        width = self.size[0] if self.size else _user.GetSystemMetrics(0)
        self.drift = gaze.DriftCorrector(width / 3840, drift_path(self.folder, self.slot), clock=self.clock)
        self.plane = self._fit_plane()

    def _fit_plane(self):
        """Where this monitor lies for the eyes: the gaze ray's hit on the camera plane (metres)
        as a straight function of the place on the monitor. Straight, so that unlike the
        calibration itself it stays sensible far outside the monitor."""
        rows, dots = self.model.get("cal_rows"), self.model.get("cal_targets")
        if not self.size or not rows or len(rows[0]) != 12:
            return None
        hits = np.asarray(rows, np.float64)[:, :2]
        spots = np.asarray(dots, np.float64) / self.size
        # One median per dot, so that a blink does not tilt the plane.
        places, group = np.unique(spots, axis=0, return_inverse=True)
        group = group.ravel()
        middle = np.array([np.median(hits[group == i], axis=0) for i in range(len(places))])
        fit, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(places)), places]), middle, rcond=None)
        start, axes = fit[0], fit[1:].T
        if abs(np.linalg.det(axes)) < 1e-6:
            return None
        return start, np.linalg.inv(axes), np.linalg.norm(axes, axis=0), axes

    def outside(self, hit):
        """Metres from the edge of the monitor; negative inside it."""
        start, inverse, lengths, _ = self.plane
        spot = inverse @ (np.asarray(hit) - start)
        return float(((np.abs(spot - .5) - .5) * lengths).max())

    def expected_hit(self, local):
        start, _, _, axes = self.plane
        return start + axes @ (np.asarray(local, np.float64) / self.size)


def model_path(folder, slot):
    return os.path.join(folder, "gaze_unigaze.json" if slot == 1 else f"gaze_unigaze_screen{slot}.json")


def drift_path(folder, slot):
    return os.path.join(folder, "gaze_unigaze_drift.json" if slot == 1 else f"gaze_unigaze_screen{slot}_drift.json")


class ScreenGaze:
    """All calibrations. With a single monitor this is exactly the plain calibration plus its drift."""

    STICK = .03         # m: while following the eyes, stay on a monitor until another fits this much better
    ELSEWHERE = .20     # m: this far outside every calibrated monitor means the eyes are on another one
    OFFSETS, MIN_OFFSETS, OFFSET_TIME = 9, 3, 900.

    def __init__(self, folder=user_data.FOLDER, lister=list_screens, clock=time.time):
        self.folder, self.lister, self.clock = folder, lister, clock
        self.screens = lister()
        self.cals = []
        self.last = None
        self.offsets = deque(maxlen=self.OFFSETS)   # (time, x, y): posture shift seen at clicks, in metres
        slots = {1}
        for path in glob.glob(os.path.join(glob.escape(folder), "gaze_unigaze_screen*.json")):
            found = re.fullmatch(r"gaze_unigaze_screen(\d+)\.json", os.path.basename(path))
            if found:
                slots.add(int(found.group(1)))
        for slot in sorted(slots):
            model = gaze.load(model_path(folder, slot))
            if model is None:
                continue
            if not model.get("screen"):
                # From a version that knew only the primary monitor: remember which one that was.
                main = self.screens[0]
                model["screen"] = main.id
                # Its size then, from the outermost dots: the resolution may have changed since.
                edge = np.max(model["cal_targets"], axis=0) / OUTER_DOT
                model["size"] = [int(round(v)) for v in edge]
                self._save(model, slot)
            self.cals.append(Calibration(model, slot, folder, clock))
        self._match()

    @staticmethod
    def _plain(model):
        return {k: v for k, v in model.items() if not k.startswith("_")}

    def _save(self, model, slot):
        path = model_path(self.folder, slot)
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as out:
                json.dump(self._plain(model), out)
            os.replace(path + ".tmp", path)     # never leaves half a calibration behind
        except OSError:
            pass

    def _match(self):
        by_id = {c.id: c for c in self.cals}
        live = tuple((s, by_id[s.id]) for s in self.screens if s.id in by_id)
        if not live and self.cals:
            # A changed cable or driver can rename a monitor. Better the main calibration than none.
            live = ((self.screens[0], self.cals[0]),)
        self.live = live    # replaced as a whole: the camera thread reads it

    def refresh(self):
        """Look for plugged, unplugged or rearranged monitors. True when something changed."""
        now = self.lister()
        if now == self.screens:
            return False
        self.screens = now
        self._match()
        return True

    @property
    def ready(self):
        return bool(self.live)

    def calibrated(self, screen):
        return any(s.id == screen.id for s, _ in self.live)

    def set_model(self, screen, model):
        """Store a new calibration made on `screen`, with points counted from its corner."""
        old = next((c for s, c in self.live if s.id == screen.id), None)
        if old is None:
            old = next((c for c in self.cals if c.id == screen.id), None)
        used = {c.slot for c in self.cals}
        slot = old.slot if old else next(n for n in range(1, len(used) + 2) if n not in used)
        model["screen"] = screen.id
        model["size"] = [screen.rect[2] - screen.rect[0], screen.rect[3] - screen.rect[1]]
        self._save(model, slot)
        cal = Calibration(model, slot, self.folder, self.clock)
        cal.drift.reset()
        self.cals = sorted([c for c in self.cals if c.slot != slot] + [cal], key=lambda c: c.slot)
        self.offsets.clear()
        self.last = None
        self._match()

    # -- which monitor ---------------------------------------------------
    def _hit(self, rows):
        hit = np.median(np.asarray(rows, np.float64)[:, :2], axis=0)
        recent = [o[1:] for o in list(self.offsets) if self.clock() - o[0] <= self.OFFSET_TIME]
        return hit - np.median(recent, axis=0) if len(recent) >= self.MIN_OFFSETS else hit

    def _choose(self, rows, live, stick=None):
        """(place in `live`, metres outside it) for the monitor the eyes are on."""
        if any(c.plane is None for _, c in live) or np.shape(rows)[-1] != 12:
            return 0, None
        hit = self._hit(rows)
        away = [c.outside(hit) for _, c in live]
        best = int(np.argmin(away))
        keep = next((i for i, (s, _) in enumerate(live) if s.id == stick), None)
        if keep is not None and away[keep] <= away[best] + self.STICK:
            best = keep
        return best, away[best]

    def elsewhere(self, rows):
        """True when the eyes are clearly on a monitor that has not been calibrated."""
        live = self.live
        if len(self.screens) <= len(live) or not live or not len(rows):
            return False
        away = self._choose(rows, live)[1]
        return away is not None and away > self.ELSEWHERE

    # -- where on it -----------------------------------------------------
    @staticmethod
    def _factor(screen, cal):
        """Calibration units to pixels: 1 unless the resolution changed since."""
        if not cal.size:
            return 1., 1.
        return (screen.rect[2] - screen.rect[0]) / cal.size[0], (screen.rect[3] - screen.rect[1]) / cal.size[1]

    def _to_desktop(self, screen, cal, point):
        fx, fy = self._factor(screen, cal)
        return screen.rect[0] + float(point[0]) * fx, screen.rect[1] + float(point[1]) * fy

    def _to_local(self, screen, cal, point):
        fx, fy = self._factor(screen, cal)
        return (float(point[0]) - screen.rect[0]) / fx, (float(point[1]) - screen.rect[1]) / fy

    def point(self, rows, follow=False):
        """Where on the desktop the eyes are, from one or more frames, or None without a calibration."""
        live = self.live
        if not live or not len(rows):
            return None
        i = 0
        if len(live) > 1:
            i = self._choose(rows, live, self.last if follow else None)[0]
            self.last = live[i][0].id
        screen, cal = live[i]
        seen = np.array([cal.drift.apply(p) for p in gaze.predict(cal.model, np.asarray(rows))])
        x, y = self._to_desktop(screen, cal, np.median(seen, axis=0))
        if len(self.screens) > 1:
            # Past the edge it may run on into the neighbour, but never into a gap between monitors.
            x0, y0, x1, y1 = screen_at((x, y), self.screens).rect
            x, y = min(max(x, x0), x1 - 1), min(max(y, y0), y1 - 1)
        return x, y

    # -- learning --------------------------------------------------------
    def learn(self, rows, click, trusted=False):
        """A click the user looked at. Returns (raw, shown, used) on the desktop, or None
        for a click on a monitor without a calibration: it says nothing about the others."""
        screen = screen_at(click, self.screens)
        live = self.live
        i = next((i for i, (s, _) in enumerate(live) if s.id == screen.id), None)
        if i is None:
            return None
        screen, cal = live[i]
        target = self._to_local(screen, cal, click)
        raw = np.median(gaze.predict(cal.model, np.asarray(rows)), axis=0)
        shown = cal.drift.apply(raw)
        here = True
        if len(live) > 1 and not trusted:
            here = self._choose(rows, live, screen.id)[0] == i
        if len(self.screens) > 1 and cal.plane is not None and np.shape(rows)[-1] == 12:
            off = np.median(np.asarray(rows, np.float64)[:, :2], axis=0) - cal.expected_hit(target)
            if np.hypot(*off) < .5 * cal.plane[2][0]:
                self.offsets.append((self.clock(), float(off[0]), float(off[1])))
        if trusted:
            cal.drift.align(raw, target)
        used = trusted or (here and cal.drift.learn(raw, target))
        return self._to_desktop(screen, cal, raw), self._to_desktop(screen, cal, shown), used

    def observe(self, jump, click):
        """A click after the corrected estimate `jump` was shown."""
        if jump is None or click is None:
            return False
        screen = screen_at(click, self.screens)
        if len(self.screens) > 1 and screen_at(jump, self.screens).id != screen.id:
            return False
        for s, cal in self.live:
            if s.id == screen.id:
                return cal.drift.observe(self._to_local(s, cal, jump), self._to_local(s, cal, click))
        return False
