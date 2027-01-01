"""TabunKoko (多分ココ) — eye & hand desktop shortcuts, independent of cursor position."""
from collections import deque
import ctypes
from ctypes import wintypes
import math
import os
import queue
import random
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from PIL import Image, ImageTk
import action_menu
import cameras
from diag_log import DiagLogger
from engine import palm_dorsal, pinch_gap
from focus_actions import FocusActions, WindowTrail, looked_at, swipe_preview, user
from gaze_click import (AUTO_TIMEOUT, KEYS, CandidateOverlay, HotkeyCapture,
                        VALID_DETECTORS, available_detectors, find_candidates, moves_window, release_modifiers, ui_detector, use_detector)
from i18n import VALID_LANGS, resolve_lang, tr
from overlay import Overlay
from pointer import GazePointer, HandNudge, center
from practice import Practice
import gaze
from screens import ScreenGaze, scale_at, screen_at
from switcher import click_at, desktop_bounds
from typing_guard import TypingGuard
import user_data
from ui_widgets import (ACCENT, BG, BORDER, BORDER_HI, CARD, CARD_2, DIM, IDLE,
                        LIVE, MUTED, TEXT, VIEWPORT_BG, WARN, Card, LiveDot,
                        PillButton, ToggleSwitch, WarmSlider, dpi_scale,
                        make_app_icon, ui_font, render_eyes, sleepy_lid)


def finger_pose(points, image_points=None):
    """Classify finger pose from 3D world landmarks, with a 2D straightness
    rescue for sideways / edge-on hands where monocular depth degrades."""
    wrist = points[0]
    palm_2d = None
    if image_points is not None:
        palm_2d = max(1e-6,
                      math.dist(image_points[0], image_points[9]),
                      math.dist(image_points[5], image_points[17]))

    def extended(base):
        a, b, d, c = (points[i] for i in (base, base + 1, base + 2, base + 3))
        u = tuple(x - y for x, y in zip(a, b))
        v = tuple(x - y for x, y in zip(c, b))
        mag = math.hypot(*u) * math.hypot(*v)
        cos3 = sum(x * y for x, y in zip(u, v)) / max(mag, 1e-9)
        w_tip, w_pip = math.dist(wrist, c), math.dist(wrist, b)
        chain3 = math.dist(a, b) + math.dist(b, d) + math.dist(d, c)
        straight3 = math.dist(a, c) / max(chain3, 1e-9)
        if (cos3 < -.58 and w_tip > w_pip * 1.04) or (cos3 < -.42 and straight3 >= .82 and w_tip > w_pip * 1.12):
            return True
        if image_points is not None:
            a2, b2, d2, c2 = (image_points[i] for i in (base, base + 1, base + 2, base + 3))
            w2 = image_points[0]
            u2 = (a2[0] - b2[0], a2[1] - b2[1])
            v2 = (c2[0] - b2[0], c2[1] - b2[1])
            mag2 = math.hypot(*u2) * math.hypot(*v2)
            cos2 = (u2[0] * v2[0] + u2[1] * v2[1]) / max(mag2, 1e-9)
            len2 = math.dist(a2, c2)
            chain2 = math.dist(a2, b2) + math.dist(b2, d2) + math.dist(d2, c2)
            straight2 = len2 / max(chain2, 1e-9)
            if (len2 >= .34 * palm_2d and cos2 < -.76 and straight2 >= .88
                    and math.dist(w2, c2) > math.dist(w2, b2) * 1.08):
                return True
        return False

    index, middle, ring, little = (extended(i) for i in (5, 9, 13, 17))
    if sum((index, middle, ring, little)) >= 3:
        return "open"
    if index and not (ring and little):
        return "two" if middle else "one"
    return "rest"


def _palm_info(image_hand):
    lm = image_hand.landmark
    cx = sum(lm[i].x for i in (0, 5, 9, 13, 17)) / 5
    cy = sum(lm[i].y for i in (0, 5, 9, 13, 17)) / 5
    span = max(.04,
               math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y),
               math.hypot(lm[5].x - lm[17].x, lm[5].y - lm[17].y))
    return (cx, cy), span


class HandTracker:
    """Assign MediaPipe detections to Right and Left across sideways angles.

    When a hand turns edge-on or horizontal, MediaPipe's handedness confidence
    frequently drops below 0.70 or briefly flips. Using temporal continuity and
    mirrored spatial ordering keeps both hands tracked smoothly.
    """
    TRACK_TTL = .45
    HIGH_CONF = .75
    MIN_CONF = .48

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = {"Right": None, "Left": None}  # (time, (cx, cy), span)
        self.conf = {"Right": 0., "Left": 0.}      # how sure MediaPipe is that each hand is that side

    def _continuity(self, side, xy, span, now):
        prev = self.last.get(side)
        if prev is None or now - prev[0] > self.TRACK_TTL:
            return 0.
        dist = math.hypot(xy[0] - prev[1][0], xy[1] - prev[1][1])
        limit = max(.18, 2.5 * max(span, prev[2]))
        return max(0., 1. - dist / limit)

    def assign(self, found, now):
        dets = []
        for label, image, world in zip(found.multi_handedness or [], found.multi_hand_landmarks or [],
                                       found.multi_hand_world_landmarks or []):
            guess = label.classification[0]
            xy, span = _palm_info(image)
            dets.append((guess.label, guess.score, xy, span, image, world))
        out = {"Right": None, "Left": None}
        if not dets:
            return out
        if len(dets) == 1:
            label, score, xy, span, image, world = dets[0]
            if score >= self.HIGH_CONF:
                side = label
            else:
                cr = self._continuity("Right", xy, span, now)
                cl = self._continuity("Left", xy, span, now)
                if cr > cl + .15 and cr > .15:
                    side = "Right"
                elif cl > cr + .15 and cl > .15:
                    side = "Left"
                elif score >= self.MIN_CONF:
                    side = label
                else:
                    side = "Right" if xy[0] >= .5 else "Left"
            out[side] = (image, world)
            self.last[side] = (now, xy, span)
            self.conf[side] = score if label == side else 1. - score
            return out
        # Two (or more) hands: choose the highest-scoring (Right, Left) pairing.
        best_score, best_pair = -math.inf, None
        for i in range(len(dets)):
            for j in range(len(dets)):
                if i == j:
                    continue
                r, l = dets[i], dets[j]
                s = (r[1] if r[0] == "Right" else -r[1]) + (l[1] if l[0] == "Left" else -l[1])
                s += 1.8 * self._continuity("Right", r[2], r[3], now)
                s += 1.8 * self._continuity("Left", l[2], l[3], now)
                s += .25 if r[2][0] > l[2][0] else -.25
                if s > best_score:
                    best_score, best_pair = s, (r, l)
        if best_pair is not None:
            r, l = best_pair
            out["Right"] = (r[4], r[5])
            out["Left"] = (l[4], l[5])
            self.last["Right"] = (now, r[2], r[3])
            self.last["Left"] = (now, l[2], l[3])
            self.conf["Right"] = r[1] if r[0] == "Right" else 1. - r[1]
            self.conf["Left"] = l[1] if l[0] == "Left" else 1. - l[1]
        return out


class SideCheck:
    """Let a gesture through only while the hand is clearly the chosen one.

    The back of a left hand looks like the palm of a right one; the thumb tells
    them apart. Holding a can hides it, and the label then wavers (around .5-.9)
    while a real swipe settles at .98 or more. A hand that has just come into view may
    need a moment, so its gesture waits up to WAIT seconds instead of being lost.
    Once recognised, a hand stays trusted while it is in view: turning it edge-on
    lowers the score too, and swipes must not get sluggish.
    """
    WINDOW, SURE, MIN_FRAMES = .25, .97, 3
    WAIT, GAP = .20, .45

    def __init__(self):
        self.scores = deque()
        self.trusted = False
        self.pending = None     # (action, time)

    def see(self, conf, now):
        """Call for every frame that shows the chosen hand."""
        if self.scores and now - self.scores[-1][0] > self.GAP:
            self.scores.clear()
            self.trusted = False
        self.scores.append((now, conf))
        while now - self.scores[0][0] > self.WINDOW:
            self.scores.popleft()
        ranked = sorted(c for _, c in self.scores)
        middle = ranked[len(ranked) // 2]
        if len(ranked) >= self.MIN_FRAMES and middle >= self.SURE:
            self.trusted = True
        elif middle < .5:       # it was the other hand after all
            self.trusted = False

    def sure(self, now):
        return self.trusted and now - self.scores[-1][0] <= self.GAP

    def gate(self, action, now):
        if action:
            self.pending = (action, now)
        if self.pending is None:
            return None
        action, since = self.pending
        if self.sure(now):
            self.pending = None
            return action
        if now - since >= self.WAIT:
            self.pending = None
        return None


def selected_hand(found, side):
    candidates = []
    for label, image, world in zip(found.multi_handedness or [], found.multi_hand_landmarks or [],
                                   found.multi_hand_world_landmarks or []):
        guess = label.classification[0]
        if guess.label == side and guess.score >= .50:
            xy, _ = _palm_info(image)
            candidates.append((guess.score, xy[0], image, world))
    if len(candidates) == 1:
        return candidates[0][2:]
    if len(candidates) > 1:
        # Mirrored preview: Right hand sits at larger x, Left at smaller x.
        candidates.sort(key=lambda c: (c[1] if side == "Right" else -c[1], c[0]), reverse=True)
        return candidates[0][2:]
    return None


class Gestures:
    ENTRY_ARM_DELAY = .16   # s after raising hand from missing/rest before swipe can start

    def __init__(self):
        self.path = deque()
        self.palm_path = deque()
        self.tip_path = deque()
        self.two_since = None
        self.two_anchor = None
        self.entry_pending = False
        self.arm_at = -math.inf
        self.cooldown = 0.
        self.latched = False
        self.rest_since = None
        self.last = None
        self.swipe_pose = None
        self.last_rest = None  # (t, palm_xy, tip_xy) to recover fast swipe starting mid-open

    @staticmethod
    def _check_swipe(path, x, y, palm, now, hand_axis=None, min_start_t=-math.inf,
                     min_dist_frac=.36, min_speed=2.0, diag=None, tip_path=None):
        pts = list(path)
        if len(pts) < 3:
            if diag is not None:
                diag.setdefault("why", "len<3")
            return None
        tips = list(tip_path) if tip_path is not None else []
        # The hand's most recent movement must agree with the swipe direction for
        # normal in-flight swipes; for a 1-frame ultra-fast flick that just landed,
        # the previous frame carries the jump and the current frame confirms arrival.
        recent_dx = x - pts[-2][1]
        if recent_dx == 0.:
            recent_dx = x - pts[-3][1]
        lat = None
        if hand_axis is not None:
            ax, ay = hand_axis
            alen = math.hypot(ax, ay)
            if alen > 1e-6 and abs(ax) / alen >= .55:
                lat = (-ay / alen, ax / alen)

        def _note(why, dx, dy, dt, spd, in_entry):
            if diag is not None and abs(dx) >= max(10., diag.get("_best_dx", 0.)):
                diag["_best_dx"] = abs(dx)
                diag.update(why=why, dx=round(dx, 1), dy=round(dy, 1),
                            dt_ms=round(dt * 1000), spd=round(spd, 2), entry=in_entry)

        # Inspect newest start points first so a crisp swipe beats stale wind-up history.
        for idx in range(len(pts) - 2, -1, -1):
            t, start_x, start_y = pts[idx]
            in_entry = t < min_start_t
            dt = now - t
            if dt < .055:
                continue
            if dt > .28:
                break
            dx, dy = x - start_x, y - start_y
            if dx == 0.:
                continue
            raw_spd = abs(dx) / max(palm * dt, 1e-6)
            if in_entry:
                # Immediately after raising the hand, block upward lifting arcs (dy < 0)
                # while allowing flat or slightly downward-settling horizontal swipes.
                if dy < -.28 * abs(dx):
                    _note("entry_up", dx, dy, dt, raw_spd, True)
                    continue
                if dy > 0. and abs(dx) < 1.15 * dy:
                    _note("entry_flat", dx, dy, dt, raw_spd, True)
                    continue
                horiz_ok = abs(dx) > max(15., min_dist_frac * palm)
                if horiz_ok and len(tips) >= 2:
                    # Raising a hand from the bottom edge can shift the palm centroid
                    # sideways while the fingertips only move upward. Require the
                    # fingertip to also travel horizontally in the same direction.
                    tx1, ty1 = tips[-1][1], tips[-1][2]
                    tip_ok = False
                    for tt, tx0, ty0 in reversed(tips[:-1]):
                        if now - tt > .28:
                            break
                        tdx, tdy = tx1 - tx0, ty1 - ty0
                        if (tdx * dx > 0. and abs(tdx) >= .28 * palm
                                and tdy >= -.65 * abs(tdx)):
                            tip_ok = True
                            break
                    if not tip_ok:
                        _note("entry_raise", dx, dy, dt, raw_spd, True)
                        continue
                tilted_ok = False
                req_speed = max(min_speed, 2.1)
            else:
                # Steep upward diagonal strokes (dy < 0) are usually raising the hand,
                # so require clear horizontal dominance when moving upward.
                slope_req = 1.25 if dy < 0. else .55
                horiz_ok = abs(dx) > max(14., min_dist_frac * palm) and abs(dx) >= slope_req * abs(dy)
                tilted_ok = False
                if not horiz_ok and lat is not None:
                    dist = math.hypot(dx, dy)
                    if dist > max(16., (min_dist_frac + .02) * palm) and abs(dx) >= max(10., .22 * palm):
                        lat_proj = abs(dx * lat[0] + dy * lat[1])
                        tilted_ok = lat_proj >= .78 * dist
                req_speed = min_speed
            if not (horiz_ok or tilted_ok):
                _note("dist_slope", dx, dy, dt, raw_spd, in_entry)
                continue
            # Require a deliberate flick speed (rejects wind-up backswings & hand drift).
            travel = math.hypot(dx, dy) if tilted_ok else abs(dx)
            spd = travel / max(palm * dt, 1e-6)
            if spd < req_speed:
                _note("speed", dx, dy, dt, spd, in_entry)
                continue
            seg = pts[idx:]
            # Require monotonicity along dx: no U-turn / backswing inside the stroke.
            x_travel = sum(abs(b[1] - a[1]) for a, b in zip(seg, seg[1:]))
            if x_travel > 1.25 * abs(dx) + .08 * palm:
                _note("monotone", dx, dy, dt, spd, in_entry)
                continue
            # Path A: standard swipe with a measured midpoint and agreeing velocity.
            if recent_dx * dx > 0. and any(t < mt < now and .08 < (mx - start_x) / dx < .92
                                           for mt, mx, _ in seg[1:-1]):
                if diag is not None:
                    diag.update(why="fire_A", dx=round(dx, 1), dy=round(dy, 1),
                                dt_ms=round(dt * 1000), spd=round(spd, 2), entry=in_entry)
                return "right" if dx > 0 else "left"
            # Path B: ultra-fast / motion-blurred flick where the entire jump happened
            # between frames (no midpoint in 0.08..0.92), confirmed because the hand
            # stayed at the destination on the following frame (unlike a 1-frame glitch).
            prev_dx = pts[-2][1] - start_x
            if (prev_dx * dx > 0.
                    and abs(prev_dx) >= max(16., (min_dist_frac + .06) * palm)
                    and abs(dx) >= .80 * abs(prev_dx)
                    and abs(x - pts[-2][1]) <= .25 * abs(prev_dx)):
                if diag is not None:
                    diag.update(why="fire_B", dx=round(dx, 1), dy=round(dy, 1),
                                dt_ms=round(dt * 1000), spd=round(spd, 2), entry=in_entry)
                return "right" if dx > 0 else "left"
            _note("midpoint", dx, dy, dt, spd, in_entry)
        return None

    def step(self, pose, x, y, palm, now, typing=False, *, palm_xy=None, hand_axis=None, tip_xy=None, diag=None):
        if typing:
            # Typing hands pass through gesture poses. Drop partial gestures
            # and make the hand relax before the next one counts.
            self.path.clear()
            self.palm_path.clear()
            self.tip_path.clear()
            self.two_since = self.two_anchor = None
            self.rest_since = None
            self.last_rest = None
            self.entry_pending = True
            self.latched = True
            self.last = now
            if diag is not None:
                diag["skip"] = "typing"
            return None
        if self.last is not None and now - self.last > .32:
            if diag is not None:
                diag["gap_reset_ms"] = round((now - self.last) * 1000)
            self.path.clear()
            self.palm_path.clear()
            self.tip_path.clear()
            self.two_since = self.two_anchor = None
            self.rest_since = None
            self.last_rest = None
            self.entry_pending = True
        self.last = now
        while self.path and now - self.path[0][0] > .55:
            self.path.popleft()
        while self.palm_path and now - self.palm_path[0][0] > .55:
            self.palm_path.popleft()
        while self.tip_path and now - self.tip_path[0][0] > .55:
            self.tip_path.popleft()
        if pose in ("rest", "missing"):
            # A missing or motion-blurred frame is common during fast swipes or
            # sideways angles. Keep palm trajectory across a brief (< 0.08 s)
            # 1-2 frame dropout/blur, and only reset entry arming after a real pause.
            self.path.clear()
            if self.rest_since is None:
                self.rest_since = now
            if now - self.rest_since >= .08:
                self.palm_path.clear()
                self.tip_path.clear()
                self.entry_pending = True
            if pose == "rest" or now - self.rest_since >= .06:
                self.two_since = self.two_anchor = None
            if now - self.rest_since >= (.25 if pose == "missing" else .10):
                self.latched = False
            if pose == "rest" and not self.latched and now >= self.cooldown and (palm_xy is not None or tip_xy is not None):
                self.last_rest = (now, palm_xy, tip_xy)
            elif pose == "missing":
                self.last_rest = None
            if diag is not None:
                diag["skip"] = pose
            return None
        if self.rest_since is not None and now - self.rest_since > .08:
            self.two_since = self.two_anchor = None
        self.rest_since = None
        if self.entry_pending:
            self.arm_at = now + self.ENTRY_ARM_DELAY
            self.entry_pending = False
        if self.latched or now < self.cooldown:
            self.last_rest = None
            if diag is not None:
                diag["skip"] = "latched" if self.latched else "cooldown"
            return None
        # If the user started flicking while fingers were still unfolding ("rest" -> "open"/"one"),
        # seed the trajectory with that fresh rest anchor so the first-frame travel is not lost.
        if self.last_rest is not None:
            rt, rp, rtip = self.last_rest
            self.last_rest = None
            if now - rt <= .08 and pose in ("open", "one"):
                if not self.palm_path and rp is not None:
                    self.palm_path.append((rt, rp[0], rp[1]))
                if not self.tip_path and rtip is not None:
                    self.tip_path.append((rt, rtip[0], rtip[1]))
        action = None
        if palm_xy is not None:
            self.palm_path.append((now, palm_xy[0], palm_xy[1]))
        if tip_xy is not None and pose in ("open", "one"):
            self.tip_path.append((now, tip_xy[0], tip_xy[1]))
        elif pose == "two":
            self.tip_path.clear()
        if pose == "two":
            self.path.clear()
            if palm_xy is not None:
                # Edge-on swipes can briefly occlude ring/little and read as "two".
                action = self._check_swipe(self.palm_path, palm_xy[0], palm_xy[1], palm, now, hand_axis, self.arm_at, diag=diag)
            if action is None:
                if self.two_since is None:
                    self.two_since = now
                    self.two_anchor = palm_xy
                elif palm_xy is not None and self.two_anchor is not None:
                    if math.hypot(palm_xy[0] - self.two_anchor[0], palm_xy[1] - self.two_anchor[1]) > .22 * palm:
                        self.two_since = now
                        self.two_anchor = palm_xy
                if now - self.two_since >= .36:
                    action = "field"
        else:
            self.two_since = self.two_anchor = None
            if pose != self.swipe_pose:
                self.path.clear()
            self.swipe_pose = pose
            self.path.append((now, x, y))
            action = self._check_swipe(self.path, x, y, palm, now, hand_axis, self.arm_at, diag=diag, tip_path=self.tip_path)
            if action is None and palm_xy is not None:
                action = self._check_swipe(self.palm_path, palm_xy[0], palm_xy[1], palm, now, hand_axis, self.arm_at, diag=diag, tip_path=self.tip_path)
            if action is None and tip_xy is not None:
                # Support wrist-rotation flicks where the palm pivots in place while
                # the extended index fingertip swings briskly horizontally.
                action = self._check_swipe(self.tip_path, tip_xy[0], tip_xy[1], palm, now, hand_axis, self.arm_at,
                                           min_dist_frac=.38, min_speed=2.2, diag=diag, tip_path=self.tip_path)
        if diag is not None:
            diag.pop("_best_dx", None)
        if action:
            self.latched = True
            self.cooldown = now + .32
            self.path.clear()
            self.palm_path.clear()
            self.tip_path.clear()
            self.two_since = self.two_anchor = None
        return action


PREVIEW = (384, 216)  # exact 16:9 matching 1920x1080 / 1280x720 without distortion
IDLE_AFTER, IDLE_EVERY = 3.0, 6  # no hand for 3 s: track 1 in 6 unless motion wakes it immediately
DOT = (245, 215, 88)  # warm electric yellow (#f5d758)
BONE_COLOR = (206, 178, 66)
OTHER_DOT = (112, 112, 124)  # muted slate for secondary hand
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# Minimum apparent palm size (in 640px-equivalent camera pixels) to accept a hand.
RANGE_PRESETS = (("Near", 64.), ("Desk", 48.), ("Far", 36.), ("Off", 0.))
RANGE_MAP = dict(RANGE_PRESETS)
ZONES_STORE = os.path.join(user_data.FOLDER, "ignore_zones.json")
SETTINGS_STORE = os.path.join(user_data.FOLDER, "settings.json")
# Esc, F8, F9, plus Windows IME virtual state VKs (e.g. 0x19 VK_KANJI can report stuck 0x8000 on JP IME)
RESERVED_VKS = {0x1B, 0x77, 0x78, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1F, 0xE5, 0xF3, 0xF4}
VK_NAMES = {
    0xA5: "Right Alt", 0xA4: "Left Alt", 0xA3: "Right Ctrl", 0xA2: "Left Ctrl",
    0xA1: "Right Shift", 0xA0: "Left Shift", 0x14: "CapsLock", 0x5D: "Menu",
    0x5B: "Left Win", 0x5C: "Right Win",
    0x1C: "Convert", 0x1D: "NonConvert", 0xF0: "Eisu", 0xF2: "Hiragana",
    0x08: "Backspace", 0x09: "Tab", 0x0D: "Enter", 0x13: "Pause", 0x20: "Space",
    0x2D: "Insert", 0x2E: "Delete", 0x24: "Home",
    0x23: "End", 0x21: "PageUp", 0x22: "PageDown", 0x91: "ScrollLock",
    0xC0: "~", 0xDC: "\\", 0xDB: "[", 0xDD: "]", 0xBA: ";", 0xDE: "'",
    0xBC: ",", 0xBE: ".", 0xBF: "/", 0xBD: "-", 0xBB: "=", 0xE2: "\\",
    **{0x60 + i: f"Num {i}" for i in range(10)},
    **{0x70 + i: f"F{i + 1}" for i in range(24)},
}
# Specific L/R modifiers listed first; generic 0x10/0x11/0x12 and reserved/IME VKs omitted.
_IGNORED_BIND_VKS = {0x10, 0x11, 0x12} | RESERVED_VKS
BINDABLE_VKS = tuple(dict.fromkeys((
    0xA5, 0xA4, 0xA3, 0xA2, 0xA1, 0xA0, 0x14, 0x5D, 0x1C, 0x1D, 0xF0, 0xF2,
    *(vk for vk in range(0x08, 0xFF) if vk not in _IGNORED_BIND_VKS),
)))
DEFAULT_SETTINGS = {
    "side": "Right",
    "swipe_on": True,
    "pointer_hand_on": False,
    "spatial_switch_on": False,
    "show_video_on": False,
    "click_hints_on": True,
    "park_after_click": False,
    "hint_vk": 0xA5,
    "palm_only_on": False,
    "pointer_speed": 1.0,
    "range_name": "Desk",
    "min_palm_px": 48,
    "lang": "auto",
    "debug_log_on": False,
    "cam_res": "auto",
    "cam_id": "",       # "" = automatic
    "cam_name": "",     # shown while the chosen camera is unplugged
    "use_gpu_on": True,
    "detector": "aether",
    "zone_mode": "block",
    "gestures_ui": False,   # hand gestures still work but are hidden; true in settings.json brings them back
}
HOLD = .5           # s: the hint key held this long switches to the window being looked at
VALID_CAM_RES = ("auto", "1080p", "720p", "480p")
VALID_ZONE_MODES = ("block", "palm")


def zone_blocks_hand(in_zone, zone_mode="block"):
    """True when a hand inside a drawn zone should be ignored unconditionally."""
    return bool(in_zone and zone_mode == "block")


def effective_palm_only(global_palm_only, in_zone, zone_mode="block"):
    """Require palm-side orientation globally or inside drawn zones when zone_mode=='palm'."""
    return bool(global_palm_only or (in_zone and zone_mode == "palm"))


def vk_label(vk):
    """Human-readable label for a Win32 virtual-key code."""
    vk = int(vk)
    if vk in VK_NAMES:
        return VK_NAMES[vk]
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
        return chr(vk)
    return f"Key {hex(vk)}"


def load_settings(path=SETTINGS_STORE):
    import json
    cfg = dict(DEFAULT_SETTINGS)
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return cfg
        if raw.get("side") in ("Right", "Left"):
            cfg["side"] = raw["side"]
        for key in ("swipe_on", "pointer_hand_on", "spatial_switch_on", "show_video_on", "click_hints_on", "park_after_click", "palm_only_on", "debug_log_on", "use_gpu_on", "gestures_ui"):
            if key in raw and isinstance(raw[key], bool):
                cfg[key] = raw[key]
        if "hint_vk" in raw and isinstance(raw["hint_vk"], int):
            vk = raw["hint_vk"]
            if 0x08 <= vk <= 0xFE and vk not in RESERVED_VKS:
                cfg["hint_vk"] = vk
        if "pointer_speed" in raw:
            try:
                cfg["pointer_speed"] = round(min(2.0, max(.5, float(raw["pointer_speed"]))), 1)
            except (TypeError, ValueError):
                pass
        if raw.get("range_name") in RANGE_MAP:
            cfg["range_name"] = raw["range_name"]
            cfg["min_palm_px"] = int(round(RANGE_MAP[cfg["range_name"]]))
        if "min_palm_px" in raw:
            try:
                cfg["min_palm_px"] = int(round(min(100, max(0, float(raw["min_palm_px"])))))
            except (TypeError, ValueError):
                pass
        if raw.get("lang") in VALID_LANGS:
            cfg["lang"] = raw["lang"]
        if raw.get("cam_res") in VALID_CAM_RES:
            cfg["cam_res"] = raw["cam_res"]
        if isinstance(raw.get("cam_id"), str) and raw["cam_id"]:
            cfg["cam_id"] = raw["cam_id"]
            cfg["cam_name"] = str(raw.get("cam_name") or raw["cam_id"])
        if raw.get("detector") in VALID_DETECTORS:
            cfg["detector"] = raw["detector"]
        if raw.get("zone_mode") in VALID_ZONE_MODES:
            cfg["zone_mode"] = raw["zone_mode"]
    except (OSError, ValueError, TypeError):
        pass
    return cfg


def park_cursor_pos(width, height):
    """Harmless right-edge midpoint away from close buttons, taskbar, and hot corners."""
    return (max(0, int(width) - 1), max(0, int(height) // 2))


def should_park_cursor(current_pt, clicked_pt, max_move=16.0):
    """Only park if the user hasn't already moved the physical mouse away."""
    if current_pt is None or clicked_pt is None:
        return False
    return math.hypot(current_pt[0] - clicked_pt[0], current_pt[1] - clicked_pt[1]) <= max_move


def apply_hardware_defaults(cfg, *, has_dgpu, has_saved_file):
    """On a fresh integrated-GPU laptop without settings.json, keep UniGaze + GPU ON
    (DirectML on Intel Iris Xe is 2-4x faster than CPU) and only cap default camera
    resolution to 720p to save continuous MJPG decode power."""
    if has_saved_file or has_dgpu:
        return cfg
    out = dict(cfg)
    out["cam_res"] = "720p"
    return out


def save_settings(cfg, path=SETTINGS_STORE):
    import json
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


def in_ignore_zones(x_norm, y_norm, zones):
    """True when normalized mirrored preview coordinates (x, y) lie inside any ignore box."""
    for x0, y0, x1, y1 in zones:
        if x0 <= x_norm <= x1 and y0 <= y_norm <= y1:
            return True
    return False


def load_ignore_zones(path=ZONES_STORE):
    import json
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        out = []
        for box in data:
            if len(box) == 4:
                x0, y0, x1, y1 = (float(v) for v in box)
                if 0. <= x0 < x1 <= 1. and 0. <= y0 < y1 <= 1.:
                    out.append((x0, y0, x1, y1))
        return out
    except (OSError, ValueError, TypeError):
        return []


def save_ignore_zones(zones, path=ZONES_STORE):
    import json
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump([list(z) for z in zones], f)
    except OSError:
        pass


class MotionWake:
    """Ultra-lightweight (~0.05 ms) frame-diff detector to wake from idle on
    the exact frame a hand enters the camera view."""
    PIXEL_DIFF = 18
    AREA_FRAC = .012

    def __init__(self):
        self.prev = None

    def reset(self):
        self.prev = None

    def moved(self, small_gray, active_mask=None):
        import numpy as np
        if self.prev is None or self.prev.shape != small_gray.shape:
            self.prev = small_gray
            return True
        diff = np.abs(small_gray.astype(np.int16) - self.prev.astype(np.int16))
        self.prev = small_gray
        if active_mask is not None:
            active = diff[active_mask]
            if active.size == 0:
                return False
            return float((active > self.PIXEL_DIFF).mean()) >= self.AREA_FRAC
        return float((diff > self.PIXEL_DIFF).mean()) >= self.AREA_FRAC


class DistanceGate:
    """Ignore hands that are too far from the desk/camera, with hysteresis."""
    HYSTERESIS = .85

    def __init__(self):
        self.near = False

    def reset(self):
        self.near = False

    def check(self, palm_px, frame_width, min_px, frame_height=None):
        """Return True if the hand is within active distance.

        Normalizes against vertical sensor height (480 px reference) so 4:3 (640x480)
        and 16:9 (640x360, 1280x720, 1920x1080) modes give the exact same desk distance.
        """
        if min_px <= 0.:
            self.near = True
            return True
        if frame_height is None:
            frame_height = frame_width * 0.75
        ref_h = max(1., min(float(frame_height), float(frame_width) * 0.75))
        norm_px = palm_px * (480. / ref_h)
        limit = min_px * self.HYSTERESIS if self.near else min_px
        self.near = norm_px >= limit
        return self.near


class FaceGuard:
    """Ignore gestures while a hand touches or scratches the face.

    Caches the padded face bounding box for TTL seconds so occlusion by the
    scratching hand cannot defeat the guard, and holds a brief GRACE cooldown
    after leaving the face so lowering the hand does not fire a stray swipe.
    """
    TTL = 2.5
    GRACE = .35
    PAD_X = .18
    PAD_TOP = .15
    PAD_BOT = .22

    def __init__(self):
        self.box = None
        self.seen_at = -math.inf
        self.touched_until = {}

    def reset(self):
        self.box = None
        self.seen_at = -math.inf
        self.touched_until.clear()

    def update(self, box, now):
        """Update face bounding box (x0, y0, x1, y1) in normalized 0..1 coords."""
        if box is None:
            return
        x0, y0, x1, y1 = box
        fw, fh = max(1e-3, x1 - x0), max(1e-3, y1 - y0)
        padded = (
            max(0., x0 - self.PAD_X * fw),
            max(0., y0 - self.PAD_TOP * fh),
            min(1., x1 + self.PAD_X * fw),
            min(1., y1 + self.PAD_BOT * fh),
        )
        if self.box is None or now - self.seen_at > self.TTL:
            self.box = padded
        else:
            self.box = tuple(a + .35 * (b - a) for a, b in zip(self.box, padded))
        self.seen_at = now

    def active_box(self, now):
        return self.box if (self.box is not None and now - self.seen_at <= self.TTL) else None

    def near_face(self, side, points_norm, now):
        """True if any hand point overlaps the padded face box, or during exit grace."""
        box = self.active_box(now)
        if box is not None and points_norm:
            x0, y0, x1, y1 = box
            if any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in points_norm):
                self.touched_until[side] = now + self.GRACE
                return True
        return now < self.touched_until.get(side, -math.inf)

class PalmHold:
    """Hold a key while the other hand shows an open palm.

    Press after the palm has been open for START seconds, release once it
    has been anything else (closed, lowered, out of view) for STOP seconds.
    After any release, the palm must close before the next press.
    """
    START, STOP, LIMIT = .30, .35, 120.

    def __init__(self):
        self.held = False
        self.pressed_at = None
        self.open_since = None
        self.closed_since = None
        self.armed = True

    def step(self, pose, now, active, can_start=True):
        if pose == "open":
            self.closed_since = None
            if self.open_since is None:
                self.open_since = now
        else:
            self.open_since = None
            self.armed = True
            if self.closed_since is None:
                self.closed_since = now
        if self.held:
            if (not active or now - self.pressed_at >= self.LIMIT
                    or (self.closed_since is not None and now - self.closed_since >= self.STOP)):
                return self.release()
            return None
        if (active and can_start and self.armed and self.open_since is not None
                and now - self.open_since >= self.START):
            self.held, self.pressed_at = True, now
            return "press"
        return None

    def release(self):
        if not self.held:
            return None
        self.held, self.armed = False, False
        return "release"


PALM_ACTIVATE_MAX = -.15   # palm side must face camera (dorsal <= -0.15) to activate pointer
PALM_KEEP_MAX = .25        # once active, tolerate edge tilt but drop if flipped to back of hand


def pointer_hold_pose(other_pose, dorsal, held, pinch_closed, palm_only=True):
    """Optionally gate pointer activation on the palm side facing the camera.

    When palm_only is True, prevents touching your face (back of hand facing
    the camera, dorsal > 0) from grabbing the cursor, while keeping pointer
    mode steady across slight edge tilts once active.
    """
    if held:
        if palm_only and dorsal is not None and dorsal > PALM_KEEP_MAX and not pinch_closed:
            return "rest"
        if pinch_closed or other_pose in ("open", "one", "two"):
            return "open"
        return other_pose
    if not palm_only:
        return other_pose
    if other_pose == "open" and dorsal is not None and dorsal <= PALM_ACTIVATE_MAX:
        return "open"
    return "rest" if other_pose == "open" else other_pose


def main_gesture_pose(pose, dorsal, palm_only=True):
    """Optionally gate main-hand gestures on the palm side facing the camera."""
    if not palm_only or pose in ("missing", "rest"):
        return pose
    if dorsal is not None and dorsal <= PALM_ACTIVATE_MAX:
        return pose
    return "rest"


def is_fist(points):
    """True only when all four fingers (including index) are tightly tucked into
    the palm — prevents phantom clicks on a closed fist without blocking pinches
    where middle/ring/little curl naturally."""
    wrist = points[0]
    if math.dist(wrist, points[8]) > math.dist(wrist, points[6]) * .95:
        return False
    for base in (9, 13, 17):
        if math.dist(wrist, points[base + 3]) > math.dist(wrist, points[base + 1]) * 1.02:
            return False
    return True


class Pinch:
    """Spike-tolerant, baseline-adaptive thumb-index pinch detector.

    Triggers immediately on a clear close (< DOWN for FRAMES frames), tolerates
    single-frame MediaPipe jitter bounces without dropping progress, and also
    catches angled/sideways pinches that clearly close from an open hand
    baseline down to SOFT_DOWN for SOFT_FRAMES frames.
    """
    DOWN, UP, FRAMES = .28, .40, 2
    SOFT_DOWN, SOFT_FRAMES, SOFT_RATIO = .33, 3, .54
    SPIKE_SLACK = .05

    def __init__(self):
        self.closed = False
        self.count = 0
        self.soft_count = 0
        self.spike_used = False
        self.open_ref = None

    def step(self, ratio, *, fist=False):
        if ratio is None:
            self.closed, self.count, self.soft_count = False, 0, 0
            self.spike_used, self.open_ref = False, None
            return None
        if not self.closed:
            if ratio >= .45:
                clamped = min(.90, ratio)
                self.open_ref = clamped if self.open_ref is None else self.open_ref + .15 * (clamped - self.open_ref)
            if fist:
                self.count = self.soft_count = 0
                self.spike_used = False
                return None
            if ratio < self.DOWN:
                self.count += 1
                self.spike_used = False
                if self.count >= self.FRAMES:
                    self.closed = True
                    self.count = self.soft_count = 0
                    return "pinch"
            elif self.count > 0 and not self.spike_used and ratio < self.DOWN + self.SPIKE_SLACK:
                self.spike_used = True
            else:
                self.count = 0
                self.spike_used = False
            soft_limit = (min(self.SOFT_DOWN, self.open_ref * self.SOFT_RATIO)
                          if (self.open_ref is not None and self.open_ref >= .50) else 0.)
            if ratio < soft_limit:
                self.soft_count += 1
                if self.soft_count >= self.SOFT_FRAMES:
                    self.closed = True
                    self.count = self.soft_count = 0
                    self.spike_used = False
                    return "pinch"
            else:
                self.soft_count = 0
            return None
        if ratio >= self.UP:
            self.count += 1
            self.spike_used = False
            if self.count >= self.FRAMES:
                self.closed = False
                self.count = self.soft_count = 0
                return "release"
        elif self.count > 0 and not self.spike_used and ratio >= self.UP - self.SPIKE_SLACK:
            self.spike_used = True
        else:
            self.count = 0
            self.spike_used = False
        return None


def pinch_brake(ratio):
    """Smoothly dampen cursor motion as thumb and index approach a pinch."""
    pre = .44
    if ratio is None or ratio >= pre:
        return 1.
    if ratio <= Pinch.DOWN:
        return 0.
    t = (ratio - Pinch.DOWN) / (pre - Pinch.DOWN)
    return t * t


class ClickGate:
    """Lets a pinch click only while the hand is not rapidly dropping, and
    prevents accidental bounce right after a click. Uses net displacement so
    back-and-forth landmark jitter cancels out."""
    COOLDOWN = .28    # s after a click before the next one (allows double-clicks)
    STILL_FOR = .14   # s of palm track checked before a click
    MAX_GAP = .35     # s max age kept for the second sample if FPS temporarily dips
    MAX_SPEED = 2.2   # hand sizes per second; lowering a hand is far faster

    def __init__(self):
        self.track = deque()
        self.last_click = -math.inf

    def step(self, palm, size, now):
        """Record the palm centre (camera px) and hand size; palm None when unseen."""
        if palm is None:
            self.track.clear()
            return
        self.track.append((now, palm[0] / size, palm[1] / size))
        while len(self.track) > 2 and now - self.track[0][0] > self.STILL_FOR:
            self.track.popleft()
        while len(self.track) > 1 and now - self.track[0][0] > self.MAX_GAP:
            self.track.popleft()

    def speed(self):
        pts = list(self.track)
        if len(pts) < 2:
            return math.inf  # just appeared: not known to be still
        # Net displacement cancels out high-frequency MediaPipe landmark jitter
        # while still catching steady hand-lowering motion.
        net = math.dist(pts[0][1:], pts[-1][1:])
        return net / max(pts[-1][0] - pts[0][0], 1e-3)

    def still(self):
        return self.speed() <= self.MAX_SPEED

    def allow(self, now):
        if now - self.last_click < self.COOLDOWN or not self.still():
            return False
        self.last_click = now
        return True


class PinchActions:
    """Tap a pinch to click; hold it and move the hand up or down to scroll.

    The click fires on release, so a held pinch can become a scroll instead.
    Vertical scroll travel is smoothed to remove jitter, and a hand that drops
    out of view or falls fast mid-pinch cancels safely.
    """
    SCROLL_START = .12   # hand sizes of vertical travel before a held pinch scrolls
    NOTCH = .075         # hand sizes of travel per wheel notch (120 units)
    TAP_LIMIT = 1.0      # s: a longer pinch that never scrolled does nothing
    CHUNK = 30           # wheel units sent at a time; smooth enough, few events
    FALL_SPEED = 3.5     # hand sizes per second: faster is the hand dropping, not scrolling
    SMOOTH = .45         # exponential smoothing factor for scroll y

    def __init__(self, gate):
        self.gate = gate
        self.cancel()

    def cancel(self):
        self.start = None    # (time, y, hand was still) when the pinch closed
        self.scrolling = False
        self.last_y = None
        self.smooth_y = None
        self.spill = 0.

    def step(self, event, palm, size, now):
        """event: Pinch.step's result. Returns "click", "ignored", a wheel delta, or None."""
        if palm is None:
            self.cancel()
            return None
        raw_y = palm[1] / size
        if event == "pinch":
            self.cancel()
            self.smooth_y = raw_y
            self.start = (now, raw_y, self.gate.still())
            return None
        if self.start is None:
            return None
        self.smooth_y = raw_y if self.smooth_y is None else self.smooth_y + self.SMOOTH * (raw_y - self.smooth_y)
        y = self.smooth_y
        if event == "release":
            began, _, still_at_close = self.start
            scrolled = self.scrolling
            self.cancel()
            if scrolled or now - began > self.TAP_LIMIT:
                return None
            return "click" if still_at_close and self.gate.allow(now) else "ignored"
        if self.gate.speed() > self.FALL_SPEED:
            if not self.scrolling:
                self.cancel()
            else:
                self.last_y, self.spill = y, 0.
            return None
        if not self.scrolling:
            if abs(y - self.start[1]) < self.SCROLL_START:
                return None
            self.scrolling, self.last_y = True, y
            return None
        self.spill += (self.last_y - y) / self.NOTCH * 120   # hand up scrolls up
        self.last_y = y
        delta = int(self.spill / self.CHUNK) * self.CHUNK
        self.spill -= delta
        return delta or None


def pinch_ratio(image, world, width, height):
    """Thumb-to-index gap over palm size, steady as the hand turns or tilts.

    MediaPipe's 3D depth is a guess that goes wrong when the thumb hides
    behind the index finger, so engine.pinch_gap takes the sideways gap from
    the image and gives depth only half weight.
    """
    xy = [(p.x * width, p.y * height) for p in image]
    xyz = [(p.x, p.y, p.z) for p in world]
    palm = max(math.dist(xyz[5], xyz[17]), math.dist(xyz[0], xyz[9]))
    return pinch_gap(xy, xyz, max(palm, 1e-6))


# 25 stationary dots pushed close to all four edges & corners so RBF-SVR
# interpolates cleanly all the way to title bars, close buttons, sidebars, and taskbars.
CALIBRATION = [(x, y) for y in (.022, .26, .5, .74, .978) for x in (.018, .26, .5, .74, .982)]
CAL_BG, CAL_INK = "#808084", "#101012"
FINISH = [(.5, .5), (.2, .25), (.8, .7), (.5, .85)]  # clicked on the ordinary desktop after calibrating
SETTLE, SAMPLE = 1.0, 0.9  # per calibration dot: settle eyes & head, then record cleanly


def face_missing(waited, frames):
    """After the hotkey: is it time to say the face can't be seen? frames = camera frames without a face so far.
    A blink or a quick head turn must not trigger it, and a camera that sends nothing must not wait forever."""
    return waited > 1.8 or (waited > .8 and frames >= 12)


def end_process():
    """End at once, without the clean-up Windows runs inside each DLL.

    os._exit() kills the camera's helper threads first and then lets OpenCV close the camera,
    which can wait for those threads forever and leave a dead pythonw.exe behind."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel.TerminateProcess(kernel.GetCurrentProcess(), 0)


class LatestFrameGrabber:
    """Continuously drains cap.read() on a tiny reader thread so Media Foundation
    (CAP_MSMF) at 60 fps never queues up 0.5-1.5 s of stale buffered frames."""

    def __init__(self, cap):
        self.cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._last_seq = 0
        self._ok = True
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ok, frame = self.cap.read()
            with self._cond:
                if not ok:
                    self._ok = False
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout=2.0):
        with self._cond:
            if self._seq == self._last_seq and self._ok and not self._stop:
                self._cond.wait(timeout)
            if not self._ok or self._frame is None:
                return False, None
            self._last_seq = self._seq
            return True, self._frame

    def release(self):
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


def configure_camera(cap, cv2_mod, clock=time.monotonic, log=None, pref="auto"):
    """Negotiate the sharpest smooth MJPG mode according to pref ('auto'|'1080p'|'720p'|'480p').

    Sets FOURCC=MJPG BEFORE width/height/fps (setting FOURCC after W/H resets
    many DirectShow drivers back to 640x480), checks cap.get(3) before starting
    the capture graph when supported, and rejects slow YUY2 (< ~14 fps).
    """
    mjpg = cv2_mod.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2_mod.CAP_PROP_BUFFERSIZE, 1)
    if pref == "480p":
        profiles = ()
    elif pref == "720p":
        profiles = ((1280, 720, 60, 1000), (1280, 720, 30, 1000))
    else:
        profiles = (
            (1920, 1080, 60, 1600),
            (1920, 1080, 30, 1600),
            (1280, 720, 60, 1000),
            (1280, 720, 30, 1000),
        )
    chosen = None
    for req_w, req_h, req_fps, min_w in profiles:
        cap.set(cv2_mod.CAP_PROP_FOURCC, mjpg)
        cap.set(3, req_w)
        cap.set(4, req_h)
        cap.set(cv2_mod.CAP_PROP_FPS, req_fps)
        rep_w = cap.get(3) if hasattr(cap, "get") else req_w
        if rep_w and rep_w < min_w:
            if log:
                log(ev="cam_probe", req=[req_w, req_h, req_fps], rep_w=round(rep_w), skip="width")
            continue
        if not any([cap.read()[0] for _ in range(3)]):
            if log:
                log(ev="cam_probe", req=[req_w, req_h, req_fps], skip="no_frames")
            continue        # each failed read can take a second
        t0 = clock()
        ok_count = 0
        last_shape = None
        for _ in range(6):
            ok, frm = cap.read()
            if ok and frm is not None:
                ok_count += 1
                last_shape = frm.shape[:2]
        dt = (clock() - t0) / max(1, ok_count)
        got_w = last_shape[1] if last_shape is not None else 0
        got_h = last_shape[0] if last_shape is not None else 0
        fps = round(1.0 / max(dt, 1e-3)) if ok_count else 0
        if log:
            log(ev="cam_probe", req=[req_w, req_h, req_fps], got=[got_w, got_h, fps], dt_ms=round(dt * 1000))
        if ok_count >= 4 and dt <= .070 and got_w >= min_w:
            chosen = (got_w, got_h, fps)
            break
    if chosen is None:
        cap.set(cv2_mod.CAP_PROP_FOURCC, mjpg)
        cap.set(3, 640)
        cap.set(4, 480)
        cap.set(cv2_mod.CAP_PROP_FPS, 30)
        ok, frm = cap.read()
        if ok and frm is not None:
            chosen = (frm.shape[1], frm.shape[0], 30)
        else:
            chosen = (640, 480, 30)
    return chosen


class Panel(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("TabunKoko")
        self.configure(bg=BG)
        self.resizable(False, False)
        try:
            self._app_icon = make_app_icon(64)
            self.iconphoto(True, self._app_icon)
        except tk.TclError:
            pass
        has_saved = os.path.isfile(SETTINGS_STORE)
        saved = apply_hardware_defaults(load_settings(), has_dgpu=gaze.has_discrete_gpu(), has_saved_file=has_saved)
        self.side = saved["side"]
        self.enabled = False
        self.epoch = 0
        self.stop = threading.Event()
        self.commands = queue.Queue(1)
        self.latest = None
        self.result = None
        self.camera_ready = False
        self.camera_mode = None
        self.toggle_ready = False
        self.keys = [False, False]
        self.visuals = queue.Queue()
        self.hold = None
        self.outlines = queue.Queue()
        self.use_gpu_on = saved["use_gpu_on"]
        self.detector = saved["detector"]
        use_detector(self.detector)
        gaze.engine(use_gpu=self.use_gpu_on)
        self.looks = ScreenGaze()   # one gaze calibration per monitor
        self.screens_at = 0.
        self.screen_cards = []
        self.calibrating = False
        self.cal = None
        self.testing_gaze = False
        self.test_gaze_pt = None
        self.test_smoother = gaze.Smoother(alpha=.30)
        self.refine_target = None
        self.refine_until = 0.
        self.refine_rows = []
        self.space_down = False
        self.face_rows = deque(maxlen=1200)
        self.smoother = gaze.Smoother()
        self.mouse_down = False
        self.finish = None          # the clicks that finish a calibration
        self.refine_state = None
        self.click_learn = None     # (time, x, y) of a mouse click to compare with the gaze
        self.own_click_at = -math.inf
        self.pointer = GazePointer(self.outlines.put, on_click=self.looks.observe)
        self.cursor_state = None
        self.trail_ref = None
        self.trail_rev = 0
        self.hint_cache = (None, 0., (None, None))
        self.hint_hide_at = 0.
        self.esc_down = False
        self.hint_vk = saved["hint_vk"]
        self.hint_key_down = False
        self.binding_hint_key = False
        self.bind_prev_down = set()
        self.hint_mode = None
        self.action = None          # the open list of proposals
        self.scroll = None          # the arrow keys scroll there
        self.practice = None
        self.hold_since = None      # the hint key went down then and may still become a window switch
        self.switch_next = False    # held before the gaze was known
        self.hint_from = None       # where the last hints were looked for
        self.hint_queue = queue.Queue()
        self.hint_gaze_req = False
        self.hint_gaze_since = 0.
        self.main_sure = False     # the chosen hand is clearly that hand, not the other one holding something
        self.hint_no_face = 0      # camera frames without a face since the hotkey was pressed
        self.hint_busy = False
        self.hint_seq = 0
        self.swipe_on = saved["swipe_on"]
        self.pointer_hand_on = saved["pointer_hand_on"]
        self.spatial_switch_on = saved["spatial_switch_on"]
        self.show_video_on = saved["show_video_on"]
        self.gestures_ui = saved["gestures_ui"]
        self.click_hints_on = saved["click_hints_on"]
        self.park_cursor_on = saved["park_after_click"]
        self.palm_only_on = saved["palm_only_on"]
        self.zone_mode = saved["zone_mode"]
        self.face_guard_on = False
        self.pointer_speed = saved["pointer_speed"]
        self.range_name = saved["range_name"]
        self.min_palm_px = float(saved["min_palm_px"])
        self.live_palm_norm = None
        self.lang_pref = saved["lang"]
        self.lang = resolve_lang(self.lang_pref)
        self.debug_log_on = saved["debug_log_on"]
        self.cam_res = saved["cam_res"]
        self.cam_id, self.cam_name = saved["cam_id"], saved["cam_name"]
        self.cam_active = None      # name of the camera in use
        self.shown_failed = False
        self.cam_failed = False     # gave up; choosing a camera or a resolution tries again
        self.cam_reload = threading.Event()
        self.diag = DiagLogger(enabled=self.debug_log_on)
        self.settings_open = False
        self.active_tab = "gesture"
        self.guard = TypingGuard(ignored_vk=self.hint_vk)
        self.guard.quiet = lambda: self.click_hints_on and not self.binding_hint_key
        self.guard.watch()

        self._i18n_labels = {}

        # ── Main window: gaze and click hints only (gestures live in Settings) ──
        body = tk.Frame(self, bg=BG, padx=16, pady=14)
        body.pack(fill="both", expand=True)

        # Header: glowing live dot + status text on left, gear button on right
        header = tk.Frame(body, bg=BG)
        header.pack(fill="x", pady=(0, 12))
        st_left = tk.Frame(header, bg=BG)
        st_left.pack(side="left")
        self.live_dot = LiveDot(st_left, color=WARN, bg=BG)
        self.live_dot.pack(side="left", pady=(2, 0))
        self.state_label = tk.Label(st_left, text=self.t("preparing"), font=ui_font(12, "bold"), bg=BG, fg=TEXT)
        self.state_label.pack(side="left", padx=(8, 0))
        self.settings_btn = PillButton(header, "", self.toggle_settings, variant="secondary",
                                       bg=BG, radius=8, icon="gear")
        self.settings_btn.pack(side="right")
        self.gesture_btn = PillButton(header, self.t("gesture_off"), self.switch, variant="secondary", selected=False,
                                      disabled=True, bg=BG, padx=9, pady=5, radius=8, font=ui_font(8, "bold"))
        if self.gestures_ui:
            self.gesture_btn.pack(side="right", padx=(0, 8))

        self._build_gaze_panel(body)

        # Subtle feedback footer
        self.feedback = self.message_area(body, self.t("footer_default", key=self.hint_key_name()), ui_font(8))

        # ── Tabbed Settings Window (toggled by ⚙) ──
        self._build_settings_window()
        if not gaze.engine().available:
            self.result = self.t("msg_unigaze_missing")
        self._apply_lang()
        self.overlay = Overlay(self, (CARD, BORDER_HI, TEXT, MUTED, ACCENT, WARN))
        self.hint_overlay = CandidateOverlay(self, (CARD, BORDER_HI, TEXT, MUTED, ACCENT, WARN))
        self.path_overlay = action_menu.ActionOverlay(self, (CARD, BORDER_HI, TEXT, MUTED, ACCENT, WARN))
        self.action_overlay = action_menu.ActionOverlay(self, (CARD, BORDER_HI, TEXT, MUTED, ACCENT, WARN))
        self.after(50, lambda: self.apply_dwm_dark(self))
        self.capture_thread = threading.Thread(target=self.run_camera, daemon=True)
        self.capture_thread.start()
        threading.Thread(target=self.dispatch,daemon=True).start()
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.after(30,self.poll)

    def t(self, _key, **fmt):
        return tr(self.lang, _key, **fmt)

    def hint_key_name(self):
        """Hotkey name for sentences: 右Alt / 左Ctrl in Japanese, Right Alt in English."""
        name = vk_label(self.hint_vk)
        return name.replace("Right ", "右").replace("Left ", "左") if self.lang == "ja" else name

    def _lbl(self, parent, key, **kw):
        label = tk.Label(parent, text=self.t(key), **kw)
        self._i18n_labels[key] = label
        return label

    def _build_gaze_panel(self, body):
        """Everything needed to look and click: calibration, gaze model, hints and hotkey."""
        s = dpi_scale(self)
        _lbl = self._lbl
        gw, gh = round(370 * s), round(150 * s)
        self.gaze_viz = tk.Canvas(body, width=gw, height=gh, bg="#0d0d10",
                                  highlightthickness=1, highlightbackground=BORDER, bd=0)
        self.gaze_viz.pack(fill="x")
        self._gaze_viz_size = (gw, gh)
        self._gaze_viz_state = None
        self._sleep_lid, self._sleep_since, self._sleep_photos = .48, time.monotonic(), {}

        self.how_label = tk.Label(body, text="", font=ui_font(10, "bold"), bg=BG, fg=TEXT, anchor="center")
        self.how_label.pack(fill="x", pady=(12, 0))

        btn_row = tk.Frame(body, bg=BG)
        btn_row.pack(fill="x", pady=(12, 0))
        self.cal_btn = PillButton(btn_row, self.t("btn_calibrate"), self.calibrate,
                                  primary=True, bg=BG, padx=14, pady=8, radius=8, expand=True,
                                  font=ui_font(9, "bold"))
        self.cal_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.test_gaze_btn = PillButton(btn_row, self.t("btn_test_gaze"), self.toggle_test_gaze,
                                        variant="secondary", selected=False, bg=BG, padx=14, pady=8, radius=8,
                                        expand=True, font=ui_font(9, "bold"))
        self.test_gaze_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.practice_btn = PillButton(btn_row, self.t("btn_practice"), self.start_practice,
                                       variant="secondary", selected=False, bg=BG, padx=14, pady=8, radius=8,
                                       expand=True, font=ui_font(9, "bold"))
        self.practice_btn.pack(side="left", fill="x", expand=True)

        tk.Frame(body, bg=BORDER, height=1).pack(fill="x", pady=(14, 10))
        r_gpu = tk.Frame(body, bg=BG)
        r_gpu.pack(fill="x", pady=(0, 10))
        _lbl(r_gpu, "lbl_use_gpu", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.gpu_switch = ToggleSwitch(r_gpu, value=self.use_gpu_on, command=self.toggle_use_gpu, bg=BG)
        self.gpu_switch.pack(side="right")

        r_hint = tk.Frame(body, bg=BG)
        r_hint.pack(fill="x", pady=(0, 10))
        _lbl(r_hint, "lbl_click_hints", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.hints_switch = ToggleSwitch(r_hint, value=self.click_hints_on, command=self.toggle_click_hints, bg=BG)
        self.hints_switch.pack(side="right")

        r_park = tk.Frame(body, bg=BG)
        r_park.pack(fill="x", pady=(0, 10))
        _lbl(r_park, "lbl_park_cursor", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.park_switch = ToggleSwitch(r_park, value=self.park_cursor_on, command=self.toggle_park_cursor, bg=BG)
        self.park_switch.pack(side="right")

        r_hk = tk.Frame(body, bg=BG)
        r_hk.pack(fill="x", pady=(0, 10))
        _lbl(r_hk, "lbl_hotkey", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.hint_key_btn = PillButton(r_hk, self.hint_key_name(), self.start_bind_hint_key,
                                       variant="keycap", bg=BG, padx=12, pady=5, radius=7,
                                       font=ui_font(9, "bold", mono=True))
        self.hint_key_btn.pack(side="right")

    def _build_settings_window(self):
        win = tk.Toplevel(self)
        win.title(self.t("settings_title"))
        win.configure(bg=BG)
        win.resizable(False, False)
        s = dpi_scale(win)
        win.minsize(round(410 * s), round(385 * s))
        try:
            win.iconphoto(False, self._app_icon)
        except (AttributeError, tk.TclError):
            pass
        win.protocol("WM_DELETE_WINDOW", lambda: self.toggle_settings(False))
        win.withdraw()
        self.settings_win = win

        # Top tab bar with warm-yellow active underline
        tab_bar = tk.Frame(win, bg=BG, padx=14)
        tab_bar.pack(fill="x", pady=(8, 0))
        self.tab_buttons = {}
        self.tab_lines = {}
        for key in ("gesture", "camera", "general")[0 if self.gestures_ui else 1:]:
            col = tk.Frame(tab_bar, bg=BG)
            col.pack(side="left", padx=(0, 10))
            lbl = tk.Label(col, text=self.t(f"tab_{key}"), font=ui_font(9, "bold"), bg=BG, fg=MUTED, cursor="hand2", padx=4, pady=8)
            lbl.pack()
            line = tk.Frame(col, bg=BG, height=2)
            line.pack(fill="x")
            lbl.bind("<Button-1>", lambda _, k=key: self.select_tab(k))
            self.tab_buttons[key] = lbl
            self.tab_lines[key] = line
        tk.Frame(win, bg=BORDER, height=1).pack(fill="x")

        self.tab_host = tk.Frame(win, bg=BG, padx=20, pady=16)
        self.tab_host.pack(fill="both", expand=True)
        self.tab_pages = {}
        _lbl = self._lbl

        # ── Tab 2: Gestures ──
        p_gest = tk.Frame(self.tab_host, bg=BG)
        self.tab_pages["gesture"] = p_gest
        _lbl(p_gest, "sec_gesture", font=ui_font(11, "bold"), bg=BG, fg=TEXT, anchor="w").pack(fill="x", pady=(0, 12))
        self.toggle = PillButton(p_gest, self.t("preparing"), self.switch, primary=True, disabled=True,
                                 bg=BG, padx=16, pady=9, radius=10, expand=True,
                                 font=ui_font(10, "bold"))
        self.toggle.pack(fill="x")
        self.hand_status = tk.Label(p_gest, text=self.t("standby"), font=ui_font(9), bg=BG, fg=MUTED, anchor="center")
        self.hand_status.pack(fill="x", pady=(8, 12))

        r_sw = tk.Frame(p_gest, bg=BG)
        r_sw.pack(fill="x", pady=(0, 12))
        sw_l = tk.Frame(r_sw, bg=BG)
        sw_l.pack(side="left", fill="x", expand=True)
        _lbl(sw_l, "lbl_appswipe", font=ui_font(10), bg=BG, fg=TEXT, anchor="w").pack(fill="x")
        _lbl(sw_l, "sub_appswipe", font=ui_font(8), bg=BG, fg=DIM, anchor="w").pack(fill="x")
        self.swipe_switch = ToggleSwitch(r_sw, value=self.swipe_on, command=self.toggle_swipe, bg=BG)
        self.swipe_switch.pack(side="right")

        r_mode = tk.Frame(p_gest, bg=BG)
        r_mode.pack(fill="x", pady=(0, 12))
        _lbl(r_mode, "lbl_switch_mode", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        mode_tray = Card(r_mode, bg=CARD_2, border=BORDER, padx=2, pady=2)
        mode_tray.pack(side="right")
        self.mode_buttons = {}
        for is_spatial, k in ((False, "mode_alttab"), (True, "mode_position")):
            b = PillButton(mode_tray, self.t(k), lambda sp=is_spatial: self.choose_switch_mode(sp),
                           variant="segment", selected=(self.spatial_switch_on == is_spatial),
                           bg=CARD_2, padx=10, pady=3, radius=6, font=ui_font(9, "bold"))
            b.pack(side="left")
            self.mode_buttons[is_spatial] = b

        r_hand = tk.Frame(p_gest, bg=BG)
        r_hand.pack(fill="x", pady=(0, 12))
        _lbl(r_hand, "lbl_active_hand", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        hand_tray = Card(r_hand, bg=CARD_2, border=BORDER, padx=2, pady=2)
        hand_tray.pack(side="right")
        self.hand_buttons = {}
        for value, k in (("Right", "hand_right"), ("Left", "hand_left")):
            b = PillButton(hand_tray, self.t(k), lambda v=value: self.choose_side(v),
                           variant="segment", selected=(self.side == value),
                           bg=CARD_2, padx=12, pady=3, radius=6, font=ui_font(9, "bold"))
            b.pack(side="left")
            self.hand_buttons[value] = b

        tk.Frame(p_gest, bg=BORDER, height=1).pack(fill="x", pady=(4, 12))
        r_ptr = tk.Frame(p_gest, bg=BG)
        r_ptr.pack(fill="x", pady=(0, 10))
        self.pointer_label = tk.Label(r_ptr, text="", font=ui_font(10), bg=BG, fg=TEXT)
        self.pointer_label.pack(side="left")
        self.pointer_switch = ToggleSwitch(r_ptr, value=self.pointer_hand_on, command=self.toggle_pointer_hand, bg=BG)
        self.pointer_switch.pack(side="right")

        r_spd = tk.Frame(p_gest, bg=BG)
        r_spd.pack(fill="x", pady=(0, 10))
        _lbl(r_spd, "lbl_pointer_speed", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.speed_label = tk.Label(r_spd, text=f"{round(self.pointer_speed * 100)}%", width=5,
                                    font=ui_font(9, "bold"), bg=BG, fg=MUTED, anchor="e")
        self.speed_label.pack(side="right")
        self.speed_slider = WarmSlider(r_spd, value=self.pointer_speed, min_val=0.5, max_val=2.0, step=0.1,
                                       command=self.set_speed, bg=BG, width=145)
        self.speed_slider.pack(side="right", padx=(0, 8))

        r_palm = tk.Frame(p_gest, bg=BG)
        r_palm.pack(fill="x", pady=(0, 14))
        _lbl(r_palm, "lbl_palm_only", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.palm_switch = ToggleSwitch(r_palm, value=self.palm_only_on, command=self.toggle_palm_only, bg=BG)
        self.palm_switch.pack(side="right")

        self.test_sw_btn = PillButton(p_gest, self.t("btn_test_switch"), self.try_window, variant="secondary", bg=BG,
                                      padx=14, pady=6, radius=8, font=ui_font(9, "bold"))
        self.test_sw_btn.pack(anchor="e")

        # ── Tab 3: Camera ──
        p_cam = tk.Frame(self.tab_host, bg=BG)
        self.tab_pages["camera"] = p_cam
        cam_hdr = tk.Frame(p_cam, bg=BG)
        cam_hdr.pack(fill="x", pady=(0, 12))
        _lbl(cam_hdr, "sec_camera" if self.gestures_ui else "sec_camera_only", font=ui_font(11, "bold"), bg=BG, fg=TEXT, anchor="w").pack(side="left")
        self.cam_mode_label = tk.Label(cam_hdr, text="", font=ui_font(8, "bold", mono=True), bg=BG, fg=DIM)
        self.cam_mode_label.pack(side="right", pady=(3, 0))

        # Hand skeleton or live video; dragging on it adds an ignore zone
        vp_card = Card(p_cam, bg=VIEWPORT_BG, border=BORDER, padx=0, pady=0)
        vp_card.pack(pady=(0, 12))
        preview_area = tk.Frame(vp_card, width=PREVIEW[0], height=PREVIEW[1], bg=VIEWPORT_BG)
        preview_area.pack()
        self.preview = tk.Label(preview_area, bg=VIEWPORT_BG, fg=DIM, font=ui_font(9),
                                text=self.t("init_camera"), anchor="center", cursor="crosshair" if self.gestures_ui else "")
        self.preview.place(relwidth=1, relheight=1)
        self.ignore_zones = load_ignore_zones()
        self.drag_zone = None
        if self.gestures_ui:
            self.preview.bind("<ButtonPress-1>", self._zone_press)
            self.preview.bind("<B1-Motion>", self._zone_drag)
            self.preview.bind("<ButtonRelease-1>", self._zone_release)
            self.preview.bind("<Button-3>", lambda e: self.clear_ignore_zones())

        r_vid = tk.Frame(p_cam, bg=BG)
        if self.gestures_ui:    # without them the video always shows here
            r_vid.pack(fill="x", pady=(0, 12))
        _lbl(r_vid, "lbl_show_video", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.video_switch = ToggleSwitch(r_vid, value=self.show_video_on, command=self.toggle_show_video, bg=BG)
        self.video_switch.pack(side="right")

        r_dev = tk.Frame(p_cam, bg=BG)
        r_dev.pack(fill="x", pady=(0, 12))
        _lbl(r_dev, "lbl_cam_device", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.cam_btn = PillButton(r_dev, self._camera_text(), self.open_camera_menu, variant="secondary", bg=BG,
                                  padx=10, pady=4, radius=7, font=ui_font(8, "bold"))
        self.cam_btn.pack(side="right")
        self.cam_menu = tk.Menu(self.settings_win, tearoff=0, bg=CARD_2, fg=TEXT, activebackground=BORDER_HI,
                                activeforeground=TEXT, selectcolor=ACCENT, bd=0, font=ui_font(9))
        self.cam_pick = tk.StringVar(self, self.cam_id)

        r_res = tk.Frame(p_cam, bg=BG)
        r_res.pack(fill="x", pady=(0, 12))
        _lbl(r_res, "lbl_cam_res", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        res_tray = Card(r_res, bg=CARD_2, border=BORDER, padx=2, pady=2)
        res_tray.pack(side="right")
        self.res_buttons = {}
        for code in VALID_CAM_RES:
            btn = PillButton(res_tray, self.t(f"res_{code}"), lambda c=code: self.choose_cam_res(c),
                             variant="segment", selected=(code == self.cam_res),
                             bg=CARD_2, padx=8, pady=3, radius=6, font=ui_font(8, "bold"))
            btn.pack(side="left")
            self.res_buttons[code] = btn

        p_hand = tk.Frame(p_cam, bg=BG)     # what only matters for hands
        if self.gestures_ui:
            p_hand.pack(fill="x")
        r_rng = tk.Frame(p_hand, bg=BG)
        r_rng.pack(fill="x", pady=(0, 4))
        _lbl(r_rng, "lbl_desk_range", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        self.range_label = tk.Label(r_rng, text=self._range_text(), width=6,
                                    font=ui_font(9, "bold"), bg=BG, fg=MUTED, anchor="e")
        self.range_label.pack(side="right")
        self.range_slider = WarmSlider(r_rng, value=self.min_palm_px, min_val=0, max_val=100, step=2,
                                       command=self.set_range_px, bg=BG, width=155)
        self.range_slider.pack(side="right", padx=(0, 8))
        self.range_hint_label = tk.Label(p_hand, text=self.t("hint_desk_range"), font=ui_font(8),
                                         bg=BG, fg=DIM, anchor="w", justify="left")
        self.range_hint_label.pack(fill="x", pady=(0, 12))

        tk.Frame(p_hand, bg=BORDER, height=1).pack(fill="x", pady=(2, 12))
        r_zn = tk.Frame(p_hand, bg=BG)
        r_zn.pack(fill="x")
        self.zone_label = tk.Label(r_zn, text="", font=ui_font(10), bg=BG, fg=TEXT)
        self.zone_label.pack(side="left")
        z_btns = tk.Frame(r_zn, bg=BG)
        z_btns.pack(side="right")
        self.undo_zone_btn = PillButton(z_btns, self.t("btn_undo"), self.undo_ignore_zone, variant="secondary", bg=BG,
                                        padx=10, pady=4, radius=7, font=ui_font(8, "bold"))
        self.undo_zone_btn.pack(side="left")
        self.clear_zone_btn = PillButton(z_btns, self.t("btn_clear"), self.clear_ignore_zones, variant="secondary", bg=BG,
                                         padx=10, pady=4, radius=7, font=ui_font(8, "bold"))
        self.clear_zone_btn.pack(side="left", padx=(6, 0))

        r_zm = tk.Frame(p_hand, bg=BG)
        r_zm.pack(fill="x", pady=(10, 0))
        _lbl(r_zm, "lbl_zone_mode", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        zm_tray = Card(r_zm, bg=CARD_2, border=BORDER, padx=2, pady=2)
        zm_tray.pack(side="right")
        self.zone_mode_buttons = {}
        for mode_id in VALID_ZONE_MODES:
            btn = PillButton(zm_tray, self.t(f"zmode_{mode_id}"), lambda m=mode_id: self.choose_zone_mode(m),
                             variant="segment", selected=(mode_id == self.zone_mode),
                             bg=CARD_2, padx=9, pady=3, radius=6, font=ui_font(8, "bold"))
            btn.pack(side="left")
            self.zone_mode_buttons[mode_id] = btn
        _lbl(p_hand, "hint_zones", font=ui_font(8), bg=BG, fg=DIM, anchor="w", justify="left").pack(fill="x", pady=(8, 0))

        # ── Tab 4: General ──
        p_gen = tk.Frame(self.tab_host, bg=BG)
        self.tab_pages["general"] = p_gen
        _lbl(p_gen, "sec_general", font=ui_font(11, "bold"), bg=BG, fg=TEXT, anchor="w").pack(fill="x", pady=(0, 12))

        r_lang = tk.Frame(p_gen, bg=BG)
        r_lang.pack(fill="x", pady=(0, 16))
        _lbl(r_lang, "lbl_language", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
        lang_tray = Card(r_lang, bg=CARD_2, border=BORDER, padx=2, pady=2)
        lang_tray.pack(side="right")
        self.lang_buttons = {}
        for code in VALID_LANGS:
            btn = PillButton(lang_tray, self.t(f"lang_{code}"), lambda c=code: self.choose_lang(c),
                             variant="segment", selected=(code == self.lang_pref),
                             bg=CARD_2, padx=10, pady=3, radius=6, font=ui_font(8, "bold"))
            btn.pack(side="left")
            self.lang_buttons[code] = btn

        self.detector_buttons = {}
        if len(available_detectors()) > 1:  # nothing to choose in the public ZIP
            r_det = tk.Frame(p_gen, bg=BG)
            r_det.pack(fill="x", pady=(0, 16))
            _lbl(r_det, "lbl_detector", font=ui_font(10), bg=BG, fg=TEXT).pack(side="left")
            det_tray = Card(r_det, bg=CARD_2, border=BORDER, padx=2, pady=2)
            det_tray.pack(side="right")
            for kind in VALID_DETECTORS:
                btn = PillButton(det_tray, self.t(f"det_{kind}"), lambda k=kind: self.choose_detector(k),
                                 variant="segment", selected=(kind == self.detector),
                                 bg=CARD_2, padx=10, pady=3, radius=6, font=ui_font(8, "bold"))
                btn.pack(side="left")
                self.detector_buttons[kind] = btn

        r_log = tk.Frame(p_gen, bg=BG)
        r_log.pack(fill="x", pady=(0, 14))
        _lbl(r_log, "lbl_debug_log", font=ui_font(9), bg=BG, fg=TEXT).pack(side="left")
        self.log_switch = ToggleSwitch(r_log, value=self.debug_log_on, command=self.toggle_debug_log, bg=BG)
        self.log_switch.pack(side="right")
        self.clear_log_btn = PillButton(r_log, self.t("btn_clear_log"), self.clear_debug_log,
                                        variant="secondary", bg=BG, padx=9, pady=3, radius=6,
                                        font=ui_font(8, "bold"))
        self.clear_log_btn.pack(side="right", padx=(0, 8))

        tk.Frame(p_gen, bg=BORDER, height=1).pack(fill="x", pady=(0, 12))
        _lbl(p_gen, "sec_shortcuts", font=ui_font(10, "bold"), bg=BG, fg=TEXT, anchor="w").pack(fill="x", pady=(0, 8))
        sc_card = Card(p_gen, bg=CARD, border=BORDER, padx=12, pady=10)
        sc_card.pack(fill="x")
        sc_toggle = _lbl(sc_card, "sc_toggle", font=ui_font(9), bg=CARD, fg=MUTED, anchor="w")
        if self.gestures_ui:
            sc_toggle.pack(fill="x", pady=(0, 4))
        self.sc_hints_label = tk.Label(sc_card, text="", font=ui_font(9), bg=CARD, fg=MUTED, anchor="w", justify="left")
        self.sc_hints_label.pack(fill="x")

        self.select_tab("gesture" if self.gestures_ui else "camera")

    def choose_lang(self, pref):
        if pref not in VALID_LANGS:
            return
        self.lang_pref = pref
        self.lang = resolve_lang(pref)
        for code, btn in self.lang_buttons.items():
            btn.style(selected=(code == pref), variant="segment")
        self._apply_lang()
        self.result = self.t("msg_lang", name=self.t(f"lang_{pref}"))
        self._save_settings()

    def _apply_lang(self):
        self.settings_win.title(self.t("settings_title"))
        for k, lbl in self.tab_buttons.items():
            lbl.configure(text=self.t(f"tab_{k}"))
        for k, w in self._i18n_labels.items():
            w.configure(text=self.t(k))
        self.cal_btn.set_text(self.t("btn_calibrate"))
        self.test_gaze_btn.set_text(self.t("btn_stop_test" if self.testing_gaze else "btn_test_gaze"))
        self.practice_btn.set_text(self.t("btn_practice"))
        self.mode_buttons[False].set_text(self.t("mode_alttab"))
        self.mode_buttons[True].set_text(self.t("mode_position"))
        self.hand_buttons["Right"].set_text(self.t("hand_right"))
        self.hand_buttons["Left"].set_text(self.t("hand_left"))
        self.test_sw_btn.set_text(self.t("btn_test_switch"))
        self.range_label.configure(text=self._range_text())
        self._refresh_range_hint()
        self.undo_zone_btn.set_text(self.t("btn_undo"))
        self.clear_zone_btn.set_text(self.t("btn_clear"))
        for mode_id, btn in self.zone_mode_buttons.items():
            btn.set_text(self.t(f"zmode_{mode_id}"))
        for code, btn in self.lang_buttons.items():
            btn.set_text(self.t(f"lang_{code}"))
        for kind, btn in self.detector_buttons.items():
            btn.set_text(self.t(f"det_{kind}"))
        for code, btn in self.res_buttons.items():
            btn.set_text(self.t(f"res_{code}"))
        self.cam_btn.set_text(self._camera_text())
        self.clear_log_btn.set_text(self.t("btn_clear_log"))
        other = self.t("hand_left" if self.side == "Right" else "hand_right")
        self.pointer_label.configure(text=self.t("lbl_other_pointer", other=other))
        self.sc_hints_label.configure(text=self.t("sc_hints", key=self.hint_key_name()))
        if not self.camera_ready:
            self.preview.configure(text=self.t("no_camera" if self.cam_failed else "init_camera"))
        if not self.binding_hint_key:
            self.hint_key_btn.set_text(self.hint_key_name())
        self._refresh_how()
        if not self.result:
            self.feedback.configure(text=self.t("footer_default", key=self.hint_key_name()))
        self._refresh_zone_label()
        self._refresh_gaze_status()
        self._refresh_run_state()

    @property
    def gaze_ready(self):
        return self.looks.ready

    def _draw_gaze_viz(self, gaze_pt):
        c = getattr(self, "gaze_viz", None)
        if c is None:
            return
        if self._sleep_lid > 0.:
            return  # still dozing or waking up
        w, h = self._gaze_viz_size
        ready = self.gaze_ready
        look, spot = (0., 0.), None
        if gaze_pt is not None:
            b = desktop_bounds()
            nx = max(0., min(1., (gaze_pt[0] - b[0]) / max(1, b[2] - b[0])))
            ny = max(0., min(1., (gaze_pt[1] - b[1]) / max(1, b[3] - b[1])))
            look = (round(nx * 2 - 1, 2), round(ny * 2 - 1, 2))
            if self.testing_gaze:
                spot = (round((.04 + .92 * nx) * w), round((.06 + .88 * ny) * h))
        cap = self.t("viz_testing") if self.testing_gaze else (
            self.t("viz_calibrated") if ready else self.t("viz_uncalibrated"))
        state = (look, spot, ready, cap)
        if state == self._gaze_viz_state:
            return
        self._gaze_viz_state = state
        self._eyes_photo = ImageTk.PhotoImage(render_eyes(w, h, look, awake=ready, bg="#0d0d10"))
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._eyes_photo)
        if spot is not None:
            x, y = spot
            c.create_oval(x - 8, y - 8, x + 8, y + 8, outline=ACCENT, width=3)
        c.create_text(w / 2, h - 8, text=cap, fill=MUTED if ready else WARN, font=ui_font(8), anchor="s")

    def _animate_sleep(self):
        """Doze while the camera and models load, then open the eyes."""
        now = time.monotonic()
        if not self.camera_ready:
            if self._sleep_lid <= 0.:
                self._sleep_since = now
            self._sleep_lid = sleepy_lid(now - self._sleep_since)
        elif self._sleep_lid > 0.:
            self._sleep_lid = max(0., self._sleep_lid - .16) if self.gaze_ready else 0.
            if self._sleep_lid <= 0.:
                self._sleep_photos.clear()
                self._gaze_viz_state = None
                self._draw_gaze_viz(None)
                return
        else:
            return
        w, h = self._gaze_viz_size
        step = round(self._sleep_lid * 40)
        if step not in self._sleep_photos:
            self._sleep_photos[step] = ImageTk.PhotoImage(render_eyes(w, h, (0., .55), bg="#0d0d10", lid=step / 40))
        c = self.gaze_viz
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._sleep_photos[step])
        if not self.camera_ready:
            for i in range(3):  # z z z drifting up and away
                p = ((now - self._sleep_since) / 3. + i / 3.) % 1.
                shade = round(0x0d + (0x9e - 0x0d) * math.sin(math.pi * p))
                c.create_text(w * (.78 + .10 * p), h * (.42 - .30 * p), text="z", fill=f"#{shade:02x}{shade:02x}{shade:02x}",
                              font=ui_font(9 + round(6 * p), "bold"))
            c.create_text(w / 2, h - 8, text=self.t("init_camera"), fill=MUTED, font=ui_font(8), anchor="s")

    def _refresh_how(self):
        key = "how_hints" if self.click_hints_on else "how_hints_off"
        self.how_label.configure(text=self.t(key, key=self.hint_key_name()),
                                 fg=TEXT if self.click_hints_on else MUTED)

    def select_tab(self, key):
        self.active_tab = key
        for k, page in self.tab_pages.items():
            page.pack_forget()
        self.tab_pages[key].pack(fill="both", expand=True)
        for k, lbl in self.tab_buttons.items():
            active = (k == key)
            lbl.configure(fg=ACCENT if active else MUTED)
            self.tab_lines[k].configure(bg=ACCENT if active else BG)

    def toggle_settings(self, force=None):
        want = (not self.settings_open) if force is None else bool(force)
        self.settings_open = want
        self.settings_btn.style(selected=want, variant="secondary")
        if want:
            self.update_idletasks()
            self.settings_win.update_idletasks()
            mx, my, mw = self.winfo_x(), self.winfo_y(), self.winfo_width()
            sw = self.settings_win.winfo_reqwidth()
            b = desktop_bounds()
            nx = mx + mw + 14
            if nx + sw > b[2] - 20:
                nx = max(b[0] + 20, mx - sw - 14)
            self.settings_win.geometry(f"+{nx}+{my}")
            self.settings_win.deiconify()
            self.settings_win.lift()
            self.after(30, lambda: self.apply_dwm_dark(self.settings_win))
        else:
            self.settings_win.withdraw()

    def apply_dwm_dark(self, win):
        try:
            hwnd = user.GetAncestor(ctypes.c_void_p(win.winfo_id()), 2)  # GA_ROOT
            dwm = ctypes.windll.dwmapi
            on = ctypes.c_int(1)
            dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), 4)  # immersive dark mode
            round_pref = ctypes.c_int(2)  # DWMWCP_ROUND
            dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(round_pref), 4)
            caption = ctypes.c_int(0x00161414)  # COLORREF of BG (#141416)
            dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), 4)
            border = ctypes.c_int(0x00332d2d)  # COLORREF of BORDER (#2d2d33)
            dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border), 4)
            user.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x37)  # NOSIZE|NOMOVE|NOZORDER|NOACTIVATE|FRAMECHANGED
        except (AttributeError, OSError):
            pass

    def message_area(self, parent, text, font):
        line_height = tkfont.Font(font=font).metrics("linespace")
        area = tk.Frame(parent, bg=BG, width=PREVIEW[0], height=line_height + 6)
        area.pack(fill="x", pady=(8, 0))
        label = tk.Label(area, text=text, font=font, bg=BG, fg=DIM, justify="center", anchor="center")
        label.place(relwidth=1, relheight=1)
        area.bind("<Configure>", lambda event: label.configure(wraplength=max(1, event.width - 6)))
        return label

    def _refresh_gaze_status(self):
        if self.settings_open and self.active_tab == "camera":
            self._refresh_range_hint()
        self.cal_btn.style(primary=not self.gaze_ready, variant="secondary" if self.gaze_ready else None)
        self._refresh_state_label()
        self._draw_gaze_viz(self.test_gaze_pt if self.testing_gaze else None)

    def _refresh_state_label(self):
        """The header says whether looking and pressing the hotkey will work right now."""
        if self.cam_failed:
            dot, key, fg = WARN, "st_no_camera", TEXT
        elif not self.camera_ready:
            dot, key, fg = WARN, "preparing", MUTED
        elif self.testing_gaze:
            dot, key, fg = LIVE, "st_gaze_testing", ACCENT
        elif not self.gaze_ready:
            dot, key, fg = WARN, "st_gaze_uncal", TEXT
        elif not self.click_hints_on:
            dot, key, fg = IDLE, "st_hints_off", MUTED
        else:
            dot, key, fg = LIVE, "st_gaze_ok", TEXT
        self.live_dot.set_color(dot)
        self.state_label.configure(text=self.t(key), fg=fg)

    def _refresh_run_state(self):
        self._refresh_state_label()
        self.gesture_btn.style(selected=self.enabled, variant="secondary", disabled=not self.camera_ready)
        self.gesture_btn.set_text(self.t("gesture_on" if self.enabled else "gesture_off"))
        if not self.camera_ready:
            self.toggle.style(disabled=True)
            self.toggle.set_text(self.t("preparing"), keycap=None)
        elif self.enabled:
            self.toggle.style(primary=False, variant="pause_cta", keycap="F8")
            self.toggle.set_text(self.t("btn_pause"), keycap="F8")
        else:
            self.toggle.style(primary=True, variant="primary", keycap="F8")
            self.toggle.set_text(self.t("btn_enable"), keycap="F8")

    def _save_settings(self):
        save_settings({
            "side": self.side,
            "swipe_on": self.swipe_on,
            "pointer_hand_on": self.pointer_hand_on,
            "spatial_switch_on": self.spatial_switch_on,
            "show_video_on": self.show_video_on,
            "click_hints_on": self.click_hints_on,
            "park_after_click": self.park_cursor_on,
            "hint_vk": self.hint_vk,
            "palm_only_on": self.palm_only_on,
            "pointer_speed": self.pointer_speed,
            "range_name": self.range_name,
            "min_palm_px": int(round(self.min_palm_px)),
            "lang": self.lang_pref,
            "debug_log_on": self.debug_log_on,
            "cam_res": self.cam_res,
            "cam_id": self.cam_id,
            "cam_name": self.cam_name,
            "use_gpu_on": self.use_gpu_on,
            "detector": self.detector,
            "zone_mode": self.zone_mode,
            "gestures_ui": self.gestures_ui,
        })

    def choose_zone_mode(self, mode_id):
        if mode_id not in VALID_ZONE_MODES or mode_id == self.zone_mode:
            return
        self.zone_mode = mode_id
        for m, btn in self.zone_mode_buttons.items():
            btn.style(selected=(m == mode_id), variant="segment")
        self.result = self.t(f"msg_zmode_{mode_id}")
        self._save_settings()

    def toggle_use_gpu(self):
        self.use_gpu_on = bool(self.gpu_switch.get())
        self._warm_detector()
        self.result = self.t("msg_gpu_on" if self.use_gpu_on else "msg_gpu_off")
        self._save_settings()

    def _warm_detector(self):
        """Load and run the detector once off the UI and camera threads (first GPU run: ~2 s)."""
        threading.Thread(target=lambda gpu=self.use_gpu_on: ui_detector(use_gpu=gpu).warmup(), daemon=True).start()

    def choose_detector(self, kind):
        if kind not in VALID_DETECTORS or kind == self.detector:
            return
        self.close_hints()
        self.detector = kind
        use_detector(kind)
        for k, btn in self.detector_buttons.items():
            btn.style(selected=(k == kind), variant="segment")
        self._warm_detector()
        self.result = self.t("msg_detector", name=self.t(f"det_{kind}"))
        self._save_settings()

    def _camera_text(self):
        name = self.cam_name if self.cam_id else self.t("cam_auto")
        if not self.cam_id and self.cam_active:
            name = f"{name} · {self.cam_active}"
        return (name if len(name) <= 30 else name[:29] + "…") + "  ▾"

    def open_camera_menu(self):
        """List the cameras connected right now."""
        menu = self.cam_menu
        menu.delete(0, "end")
        self.cam_pick.set(self.cam_id)
        menu.add_radiobutton(label=self.t("cam_auto"), variable=self.cam_pick, value="",
                             command=lambda: self.choose_camera("", ""))
        found = cameras.list_cameras()
        if found:
            menu.add_separator()
        for cam in found:
            menu.add_radiobutton(label=cam.name, variable=self.cam_pick, value=cam.id,
                                 command=lambda c=cam: self.choose_camera(c.id, c.name))
        try:
            menu.tk_popup(self.cam_btn.winfo_rootx(), self.cam_btn.winfo_rooty() + self.cam_btn.winfo_height())
        finally:
            menu.grab_release()

    def choose_camera(self, cam_id, name):
        if self.calibrating or (cam_id == self.cam_id and not self.cam_failed):
            return
        changed = cam_id != self.cam_id
        self.cam_id, self.cam_name, self.cam_active = cam_id, name, None
        self.cam_btn.set_text(self._camera_text())
        if changed:
            self.looks.offsets.clear()      # measured from where the other camera stands
        key = "msg_cam_device_cal" if changed and self.gaze_ready else "msg_cam_device"
        self.result = self.t(key, name=name or self.t("cam_auto"))
        self._save_settings()
        self.cam_reload.set()

    def choose_cam_res(self, code):
        if code not in VALID_CAM_RES or code == self.cam_res:
            return
        self.cam_res = code
        for c, btn in self.res_buttons.items():
            btn.style(selected=(c == code), variant="segment")
        self.result = self.t("msg_cam_res", name=self.t(f"res_{code}"))
        self._save_settings()
        self.cam_reload.set()

    def toggle_debug_log(self):
        self.debug_log_on = bool(self.log_switch.get())
        self.diag.set_enabled(self.debug_log_on)
        self.result = self.t("msg_log_on" if self.debug_log_on else "msg_log_off")
        self._save_settings()

    def clear_debug_log(self):
        self.diag.clear()
        self.result = self.t("msg_log_cleared")

    def choose_side(self, side, silent=False):
        self.side = side
        self.epoch += 1
        for value, button in self.hand_buttons.items():
            button.style(selected=(value == side), variant="segment")
        other = self.t("hand_left" if side == "Right" else "hand_right")
        self.pointer_label.configure(text=self.t("lbl_other_pointer", other=other))
        if not silent:
            self._save_settings()

    def toggle_swipe(self):
        self.swipe_on = bool(self.swipe_switch.get())
        if self.swipe_on:
            self.result = self.t("msg_swipe_on")
        elif self.pointer_hand_on:
            self.result = self.t("msg_swipe_off")
        else:
            self.result = self.t("msg_swipe_off_lp")
        self._save_settings()

    def toggle_pointer_hand(self):
        self.pointer_hand_on = bool(self.pointer_switch.get())
        self.result = self.t("msg_ptr_on" if self.pointer_hand_on else "msg_ptr_off")
        self._save_settings()

    def choose_switch_mode(self, spatial):
        self.spatial_switch_on = bool(spatial)
        for key, btn in self.mode_buttons.items():
            btn.style(selected=(key == self.spatial_switch_on), variant="segment")
        self.result = self.t("msg_mode_pos" if self.spatial_switch_on else "msg_mode_alt")
        self._save_settings()

    def video_shown(self):
        """Without the gestures, the Camera tab shows the picture for as long as it is open."""
        return self.show_video_on if self.gestures_ui else self.settings_open and self.active_tab == "camera"

    def toggle_show_video(self):
        self.show_video_on = bool(self.video_switch.get())
        self.result = self.t("msg_vid_on" if self.show_video_on else "msg_vid_off")
        self._save_settings()

    def toggle_click_hints(self):
        self.click_hints_on = bool(self.hints_switch.get())
        if not self.click_hints_on:
            self.close_hints()
            self.result = self.t("msg_hints_off")
        else:
            self.result = self.t("msg_hints_on", key=self.hint_key_name())
        self._refresh_how()
        self._refresh_state_label()
        self._save_settings()

    def toggle_park_cursor(self):
        self.park_cursor_on = bool(self.park_switch.get())
        self.result = self.t("msg_park_on" if self.park_cursor_on else "msg_park_off")
        self._save_settings()

    def _park_cursor_after_click(self, clicked_pt):
        if not self.park_cursor_on:
            return
        pt = wintypes.POINT()
        if not user.GetCursorPos(ctypes.byref(pt)):
            return
        if should_park_cursor((pt.x, pt.y), clicked_pt):
            x0, y0, x1, y1 = screen_at(clicked_pt, self.looks.screens).rect
            px, py = park_cursor_pos(x1 - x0, y1 - y0)
            user.SetCursorPos(x0 + px, y0 + py)

    def start_bind_hint_key(self):
        if self.binding_hint_key:
            self.finish_bind_hint_key(None)
            return
        self.close_hints()
        self.binding_hint_key = True
        # Snapshot keys already physically held so we only capture a fresh key press
        # (never stale GetAsyncKeyState 0x0001 latch bits from earlier Esc or typing).
        self.bind_prev_down = {
            vk for vk in (*BINDABLE_VKS, 0x1B, 0x77, 0x78)
            if user.GetAsyncKeyState(vk) & 0x8000
        }
        self.hint_key_btn.set_text(self.t("press_key"))
        self.hint_key_btn.style(selected=True, variant="keycap")
        self.result = self.t("msg_press_key")

    def finish_bind_hint_key(self, vk):
        self.binding_hint_key = False
        self.bind_prev_down = set()
        if vk is not None and vk not in RESERVED_VKS:
            self.hint_vk = int(vk)
            self.guard.ignored_vk = self.hint_vk
            user.GetAsyncKeyState(self.hint_vk)  # drain 0x0001 latch
            self.hint_key_down = True
            self._save_settings()
            self.sc_hints_label.configure(text=self.t("sc_hints", key=self.hint_key_name()))
            self._refresh_how()
            self.result = self.t("msg_hk_set", key=self.hint_key_name())
        else:
            self.result = self.t("msg_hk_kept", key=self.hint_key_name())
        self.hint_key_btn.set_text(self.hint_key_name())
        self.hint_key_btn.style(selected=False, variant="keycap")

    def toggle_palm_only(self):
        self.palm_only_on = bool(self.palm_switch.get())
        self.result = self.t("msg_palm_on" if self.palm_only_on else "msg_palm_off")
        self._save_settings()

    def close_hints(self, message=None):
        self.hint_seq += 1
        self.hint_gaze_req = False
        self.hint_busy = False
        mode, self.hint_mode = self.hint_mode, None
        if mode is not None:
            mode["capture"].stop()
            self._draw_gaze_viz(None)
        self.hint_overlay.hide()
        if self.action is not None:
            self.action["capture"].stop()
            self.action = None
        if self.scroll is not None:
            self.scroll["capture"].stop()
            if self.scroll["move"].used:
                self._park_cursor_after_click(self.scroll["move"].point)
            self.scroll = None
        self.switch_next, self.hint_from = False, None
        self.action_overlay.hide()
        self.path_overlay.hide()
        if message:
            self.result = message

    def open_scroll(self, point, tag=None, idle=action_menu.Scroll.IDLE):
        """Up and Down scroll at this point until another key, a click or Esc."""
        seq = self.hint_seq
        capture = HotkeyCapture([], lambda tag: self.hint_queue.put(("scroll", seq, tag, time.monotonic())),
                                once=False, arrows=("UP", "DOWN"))
        capture.start()
        self.hold_since = None      # an arrow while the hotkey is still down means scrolling, not switching
        self.scroll = {"move": action_menu.Scroll(point, idle), "capture": capture}
        if tag is not None:
            self.scroll_key(tag, time.monotonic())

    def scroll_key(self, tag, at):
        if tag not in ("UP", "DOWN"):
            self.close_hints(self.t("scroll_done"))
            return
        move = self.scroll["move"]
        if not move.used:
            self.diag.log(ev="scroll", ts=round(time.time()))
            self.hint_overlay.show([("\u2195", (*move.point, *move.point))])
            self.result = self.t("scroll_tip", key=self.hint_key_name())
        move.turn(tag, at)

    def poll_scroll(self):
        """The arrow keys go back to the active app as soon as something else is done."""
        if self.scroll is None:
            return
        move, guard = self.scroll["move"], self.guard
        typed = guard.last is not None and guard.last > move.began and guard.last_vk not in (0x26, 0x28)
        if typed or self.mouse_down or time.monotonic() >= move.until:
            self.close_hints(self.t("scroll_done") if move.used else None)

    def open_actions(self, mode, rect, grab=False):
        """Shift + letter: a list of other things to do there."""
        if mode["capture"].thread is not None:
            mode["capture"].thread.join(.3)     # until it lets go of Enter and Space
        point, seq = center(rect), self.hint_seq
        self.looks.observe(mode["gaze"], point)
        capture = HotkeyCapture([], lambda tag: self.hint_queue.put(("action", seq, tag)), once=False,
                                arrows=("LEFT", "UP", "RIGHT", "DOWN"))
        capture.start()
        hwnd = action_menu.window_at(point)
        self.action = {"point": point, "rect": rect, "hwnd": hwnd, "found": self.actions_for(point, hwnd, grab), "chosen": 0,
                       "carry": None, "box": None, "scale": max(1., scale_at(point)), "until": time.monotonic() + 20., "capture": capture}
        self.result = self.t("act_pick")
        self.draw_actions()

    def actions_for(self, point, hwnd, grab=False):
        """The same order everywhere, so that fingers can learn it. Only a place that holds the window differs."""
        name = lambda tool: action_menu.Action(self.t("act_" + tool), tool)
        if hwnd is None:
            return [name(tool) for tool in ("right_click", "double_click", "carry_thing")]
        if not grab and not moves_window(round(point[0]), round(point[1]), hwnd):
            return [name(tool) for tool in ("right_click", "double_click", "carry_thing", "carry_window")]
        moves = {}
        if not user.IsZoomed(wintypes.HWND(hwnd)):
            box = action_menu.frame(hwnd)
            moves = action_menu.same_size_moves(box, action_menu.work_area(center(box)))
        return ([name("carry_window")] + [action_menu.Action(self.t("act_move_" + side), "place_window", (left, box[1]))
                                          for side, left in moves.items()] + [name("double_click"), name("right_click")])

    def draw_actions(self):
        a = self.action
        found = a["found"]
        self.action_overlay.list(a["rect"], [f.label for f in found], a["chosen"], a["scale"], action_menu.work_area(a["point"]))
        to = found[a["chosen"]].to
        if to is None:
            self.path_overlay.hide()
        else:       # the window goes as far as the arrow is long
            left, top = action_menu.frame(a["hwnd"])[:2]
            self.path_overlay.arrow(a["point"], (a["point"][0] + to[0] - left, a["point"][1] + to[1] - top), a["scale"])

    def action_event(self, tag):
        a = self.action
        if tag == "CANCEL":
            self.close_hints(self.t("act_cancel"))
        elif a["carry"] is not None:
            self.carry_key(tag)
        elif tag in ("UP", "DOWN"):
            a["chosen"] = (a["chosen"] + (1 if tag == "DOWN" else -1)) % len(a["found"])
            a["until"] = time.monotonic() + 20.
            self.draw_actions()
        elif tag == "ENTER":
            self.run_action(a["found"][a["chosen"]], a["chosen"])

    def run_action(self, action, rank):
        self.diag.log(ev="action", ts=round(time.time()), did=action.tool, rank=rank)
        if action.tool.startswith("carry_"):
            return self.start_carry(action.tool)
        point, hwnd = self.action["point"], self.action["hwnd"]
        self.close_hints(action.label)
        def work():
            time.sleep(.04)     # the list and the arrow must be gone first
            self.own_click_at = time.monotonic()
            if not action_menu.run(action, point, hwnd):
                self.result = self.t("carry_refused")
            self.own_click_at = time.monotonic()
        threading.Thread(target=work, daemon=True).start()

    def start_carry(self, tool):
        """No model to say where it goes: an outline follows the eyes, Enter puts it there."""
        a = self.action
        rect, hwnd = a["rect"], a["hwnd"]
        if tool == "carry_window":
            kind, size, start = "move", action_menu.window_size(hwnd), center(action_menu.frame(hwnd))
        else:
            kind, start = "drag", a["point"]
            size = max(24, round(rect[2] - rect[0])), max(24, round(rect[3] - rect[1]))
        self.test_smoother.reset()
        self.test_gaze_pt = None
        self.path_overlay.hide()
        a["carry"] = action_menu.Carry(kind, start, size, a["scale"], hwnd)
        self.result = self.t("carry_tip")
        self.poll_carry()

    def carry_key(self, tag):
        carry = self.action["carry"]
        ways = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}
        if tag in ways:
            carry.nudge(*ways[tag])
            return
        if tag != "ENTER":
            return
        self.close_hints()
        def drop():
            time.sleep(.04)     # the outline must be gone before anything is dropped there
            self.own_click_at = time.monotonic()
            done = carry.drop()
            self.own_click_at = time.monotonic()
            self.result = self.t("carry_done" if done else "carry_refused")
        threading.Thread(target=drop, daemon=True).start()

    def poll_carry(self):
        a = self.action
        carry = a["carry"] if a is not None else None
        if carry is None:
            return
        a["until"] = carry.until
        if self.gaze_ready:
            carry.look(self.test_gaze_pt)
        box = carry.box()
        if box != a["box"]:
            a["box"] = box
            self.action_overlay.outline(box, self.t("carry_tip"), carry.scale)

    def carrying(self):
        a = self.action     # one read: the camera thread asks too
        return a is not None and a["carry"] is not None

    def start_hint_search(self, gaze_pt, seq=None):
        seq = self.hint_seq if seq is None else seq
        self.hint_from = gaze_pt
        if self.switch_next:
            self.hint_queue.put(("switch", seq, gaze_pt))
        self.hint_busy = True
        def worker():
            info = {}
            rects = find_candidates(gaze_pt, info=info)
            self.hint_queue.put(("ready", seq, gaze_pt, rects, info))
        threading.Thread(target=worker, daemon=True).start()

    def hold_to_switch(self, point=None):
        """The hint key is still down: go to the window being looked at, never the active one."""
        self.hold_since = None
        if self.practice is not None and self.practice.step != "switch":
            return      # nothing to switch to yet: keep the hints
        point = point or self.hint_from
        if point is None:
            self.switch_next = self.hint_gaze_req
            return
        find = looked_at if self.practice is None else self.practice.look
        target = find(point, max(1., scale_at(point)))
        self.diag.log(ev="hold", ts=round(time.time()), switch=target is not None)
        self.close_hints(" ")
        if target is None:
            self.overlay.show(self.t("no_other_window"), False, None)
        else:
            try:
                self.commands.put_nowait((self.epoch, ("look", target), target, time.monotonic()))
            except queue.Full:
                pass    # still busy with the last switch

    def start_practice(self):
        """Click, switch windows and scroll by eye, on a stage of their own."""
        if self.practice is not None or self.calibrating:
            return
        problem = ("no_camera" if not self.camera_ready else "pr_needs_cal" if not self.gaze_ready
                   else "pr_needs_hints" if not self.click_hints_on else None)
        if problem:
            self.result = self.t(problem)
            return
        self.toggle_test_gaze(False)
        self.end_finish(done=False)
        self.close_screen_cards()
        # The monitor this window is on, unless only another one is calibrated
        here = screen_at((self.winfo_rootx() + self.winfo_width() / 2, self.winfo_rooty() + self.winfo_height() / 2),
                         self.looks.screens)
        screen = here if self.looks.calibrated(here) else next(filter(self.looks.calibrated, self.looks.screens), here)
        self.practice = Practice(self, self.t, self.hint_key_name(), screen.rect, self.screen_scale(screen),
                                 by_hint=lambda: time.monotonic() - self.own_click_at < .4,
                                 scrolling=lambda: self.scroll is not None and self.scroll["move"].used,
                                 clear=self.close_hints, on_end=self.practice_ended)

    def practice_ended(self):
        self.practice = None
        self.result = self.t("pr_ended")

    def set_speed(self, val):
        self.pointer_speed = round(min(2.0, max(.5, float(val))), 1)
        self.speed_label.configure(text=f"{round(self.pointer_speed * 100)}%")
        self.result = self.t("msg_speed", pct=round(self.pointer_speed * 100))
        self._save_settings()

    def _range_text(self):
        v = int(round(self.min_palm_px))
        return self.t("range_Off") if v <= 0 else f"{v}"

    def _refresh_range_hint(self):
        lbl = getattr(self, "range_hint_label", None)
        if lbl is None:
            return
        n = self.live_palm_norm
        lbl.configure(text=self.t("hint_desk_range_live", n=round(n)) if n is not None else self.t("hint_desk_range"))

    def set_range_px(self, val):
        v = int(round(min(100, max(0, float(val)))))
        self.min_palm_px = float(v)
        self.range_label.configure(text=self._range_text())
        self.result = self.t("msg_range", name=self._range_text())
        self._save_settings()

    def _refresh_zone_label(self):
        n = len(self.ignore_zones)
        txt = self.t("lbl_zones_n", n=n) if n else self.t("lbl_zones")
        self.zone_label.configure(text=txt)

    def _norm_preview_pt(self, event):
        x = max(0., min(1., event.x / max(1, PREVIEW[0])))
        y = max(0., min(1., event.y / max(1, PREVIEW[1])))
        return x, y

    def _zone_press(self, event):
        x, y = self._norm_preview_pt(event)
        self.drag_zone = (x, y, x, y)

    def _zone_drag(self, event):
        if self.drag_zone is not None:
            x, y = self._norm_preview_pt(event)
            self.drag_zone = (self.drag_zone[0], self.drag_zone[1], x, y)

    def _zone_release(self, event):
        if self.drag_zone is None:
            return
        x0, y0, _, _ = self.drag_zone
        x1, y1 = self._norm_preview_pt(event)
        self.drag_zone = None
        box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if box[2] - box[0] >= .04 and box[3] - box[1] >= .04:
            self.ignore_zones = [*self.ignore_zones, box]
            save_ignore_zones(self.ignore_zones)
            self._refresh_zone_label()
            self.result = f"Added ignore zone ({len(self.ignore_zones)} total)"

    def undo_ignore_zone(self):
        if self.ignore_zones:
            self.ignore_zones = self.ignore_zones[:-1]
            save_ignore_zones(self.ignore_zones)
            self._refresh_zone_label()
            self.result = f"Removed last ignore zone ({len(self.ignore_zones)} left)"

    def clear_ignore_zones(self):
        if self.ignore_zones:
            self.ignore_zones = []
            save_ignore_zones(self.ignore_zones)
            self._refresh_zone_label()
            self.result = "Cleared all ignore zones"

    def try_window(self):
        if self.commands.empty():
            self.commands.put_nowait((self.epoch, "test", user.GetForegroundWindow(), time.monotonic()))

    def toggle_test_gaze(self, force=None):
        want = (not self.testing_gaze) if force is None else bool(force)
        if want:
            if not self.camera_ready:
                self.result = "Camera not ready"
                return
            if not self.gaze_ready:
                self.result = "Calibrate gaze first"
                return
            if self.calibrating:
                return
            self.test_smoother.reset()
            self.test_gaze_pt = None
            self.refine_target = None
            self.refine_rows = []
            self.testing_gaze = True
            self.test_gaze_btn.set_text(self.t("btn_stop_test"))
            self.test_gaze_btn.style(selected=True, variant="secondary")
            self._refresh_gaze_status()
            self.result = self.t("msg_test_on")
        else:
            self.testing_gaze = False
            self.test_gaze_pt = None
            self.refine_target = None
            self.refine_rows = []
            self.test_gaze_btn.set_text(self.t("btn_test_gaze"))
            self.test_gaze_btn.style(selected=False, variant="secondary")
            self._refresh_gaze_status()
            self.overlay.gaze_dot(None)
            if force is None:
                self.result = self.t("msg_test_off")

    def close(self):
        self.enabled = False
        self.epoch += 1
        self.toggle_test_gaze(False)
        self.close_hints()
        self.pointer.active = False
        self.pointer.stop.set()
        self.stop.set()
        self.guard.stop()
        self.diag.close()
        self.destroy()
        if getattr(self, "_exit_on_close", False):
            self.capture_thread.join(timeout=2.5)    # lets the camera close properly
            end_process()

    def switch(self):
        if not self.camera_ready:
            return
        self.epoch += 1
        self.enabled = not self.enabled
        if not self.enabled:
            self.cursor_state = None
            self.overlay.cursor(None)
            self.overlay.swipe_hints(None, None)
        self.result = self.t("msg_gesture_on" if self.enabled else "msg_gesture_off")
        self._refresh_run_state()

    def _open_camera(self, cv2):
        pref = self.cam_res
        camera, cap, backend, mode = cameras.open_chosen(
            cv2, self.cam_id, lambda c: configure_camera(c, cv2, log=self.diag.log, pref=pref), small_ok=pref == "480p")
        self.cam_active = camera.name
        self.camera_mode = mode
        self.diag.log(ev="cam_mode", backend=backend, pref=pref, w=mode[0], h=mode[1], fps=mode[2])
        return (LatestFrameGrabber(cap), *mode)

    def run_camera(self):
        """Watch the camera. After a failure, wait until a camera or resolution is chosen and try again."""
        while not self.stop.is_set():
            self.cam_reload.clear()
            self.cam_failed = False
            self.capture()
            self.camera_mode = None
            self.cam_failed = not self.stop.is_set()
            while not self.stop.is_set() and not self.cam_reload.wait(.2):
                pass

    def capture(self):
        grabber = None
        try:
            import cv2
            import mp_loader
            mp = mp_loader.load()
            import numpy as np
            grabber, cam_w, cam_h, cam_fps = self._open_camera(cv2)
            idle_every = 12 if cam_fps >= 45 else IDLE_EVERY
            prev_loop_t = None
            last_hand_log = -math.inf
            recog = Gestures()
            side_check = SideCheck()
            tracker = HandTracker()
            main_dist = DistanceGate()
            other_dist = DistanceGate()
            face_guard = FaceGuard()
            motion_wake = MotionWake()
            face_det = (mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5) if self.face_guard_on else None)
            face_tick = 0
            hold = self.hold = PalmHold()
            pinch = Pinch()
            gate = ClickGate()
            actions = PinchActions(gate)
            nudge = HandNudge(user.GetSystemMetrics(0))
            mesh = (mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
                    if self.gaze_ready else None)
            active_gpu = self.use_gpu_on
            gaze_net = gaze.engine(use_gpu=active_gpu)
            gaze_warmup = []
            hint_gaze_warmup = []
            hint_gaze_seq = -1
            click_rows, click_at = [], None
            field_gaze = deque(maxlen=8)
            post_pinch_until = 0.
            epoch = -1
            seen, skipped = 0., 0
            # Pre-warm TFLite delegates once at startup so the very first hand
            # entry or eye jump has zero cold-start stutter.
            blank_hand = np.zeros((max(1, round(cam_h * 640 / max(1, cam_w))), 640, 3), np.uint8)
            blank_hand.flags.writeable = False
            if face_det is not None:
                face_det.process(blank_hand)
            if mesh is not None:
                mesh.process(blank_hand)
            if gaze_net.available:
                gaze_net.warmup()
            self._warm_detector()
            # Full landmark model, two hands: with one, MediaPipe keeps
            # following whichever hand it found first (often the hand on the
            # keyboard) and never notices the selected hand.
            # Light model_complexity=0 on integrated-GPU laptops cuts MediaPipe Hands CPU in half.
            hand_complexity = 1 if gaze.has_discrete_gpu() else 0
            with mp.solutions.hands.Hands(max_num_hands=2, model_complexity=hand_complexity,
                                          min_detection_confidence=0.35,
                                          min_tracking_confidence=0.35) as hands:
                hands.process(blank_hand)
                while not self.stop.is_set():
                    if self.use_gpu_on != active_gpu:
                        active_gpu = self.use_gpu_on
                        gaze_net = gaze.engine(use_gpu=active_gpu)
                        if gaze_net.available:
                            gaze_net.warmup()
                        gaze_net.reset_filters()
                        gaze_warmup.clear()
                        hint_gaze_warmup.clear()
                        click_rows.clear()
                    if self.cam_reload.is_set():
                        self.cam_reload.clear()
                        self.camera_ready = False
                        grabber.release()
                        grabber, cam_w, cam_h, cam_fps = self._open_camera(cv2)
                        gaze_warmup.clear()
                        hint_gaze_warmup.clear()
                        click_rows.clear()
                        idle_every = 12 if cam_fps >= 45 else IDLE_EVERY
                        gaze_net.reset_filters()
                        motion_wake.reset()
                    ok, frame = grabber.read()
                    if not ok:
                        raise RuntimeError("Camera frames unavailable")
                    # While paused or idle with no hand in view, skip most frames
                    # to save CPU — but wake IMMEDIATELY on the first frame motion appears.
                    need_hands = self.enabled and (self.swipe_on or self.pointer_hand_on)
                    busy = (not self.camera_ready or self.calibrating or self.testing_gaze or self.video_shown()
                            or self.drag_zone is not None or self.pointer.active or self.hint_gaze_req or self.carrying()
                            or self.click_learn is not None)
                    now_read = time.monotonic()
                    if not busy and (not self.enabled or not need_hands or now_read - seen > IDLE_AFTER):
                        woke = False
                        if self.enabled and need_hands:
                            # Shrink BEFORE grayscale/flip so idle MotionWake touches 3k px instead of 2M px.
                            small = cv2.flip(
                                cv2.cvtColor(cv2.resize(frame, (64, 48), interpolation=cv2.INTER_NEAREST),
                                             cv2.COLOR_BGR2GRAY), 1)
                            zones_snap = self.ignore_zones
                            if zones_snap and self.zone_mode == "block":
                                mask = np.ones((48, 64), dtype=bool)
                                for zx0, zy0, zx1, zy1 in zones_snap:
                                    mask[round(zy0 * 48):round(zy1 * 48), round(zx0 * 64):round(zx1 * 64)] = False
                                woke = motion_wake.moved(small, active_mask=mask)
                            else:
                                woke = motion_wake.moved(small)
                        if not woke and skipped < idle_every - 1:
                            skipped += 1
                            continue
                    else:
                        motion_wake.reset()
                    skipped = 0
                    full_h, full_w = frame.shape[:2]
                    if full_w > 640:
                        hand_frame = cv2.resize(frame, (640, max(1, round(full_h * 640 / full_w))))
                    else:
                        hand_frame = frame
                    rgb = cv2.cvtColor(cv2.flip(hand_frame, 1), cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    side, frame_epoch = self.side, self.epoch
                    if need_hands:
                        found = hands.process(rgb)
                        now = time.monotonic()
                        assigned = tracker.assign(found, now)
                    else:
                        now = time.monotonic()
                        assigned = {"Right": None, "Left": None}
                    pose, ui_pose, x, y, size = "missing", "missing", 0., 0., 1.
                    right_palm, r_tip, hand_axis = None, None, None
                    too_far = False
                    near_face_main = False
                    # Show either the live mirrored camera feed or pure black warm-yellow skeleton.
                    if self.video_shown():
                        dots = cv2.resize(rgb, PREVIEW, interpolation=cv2.INTER_AREA)
                    else:
                        dots = np.full((PREVIEW[1], PREVIEW[0], 3), (8, 8, 10), np.uint8)
                    zones_now = self.ignore_zones if self.gestures_ui else []
                    zone_mode = self.zone_mode
                    z_col = (245, 200, 75) if zone_mode == "palm" else (220, 90, 90)
                    z_txt_col = (250, 215, 110) if zone_mode == "palm" else (235, 130, 130)
                    z_lbl = "palm only" if zone_mode == "palm" else "ignore"
                    for zx0, zy0, zx1, zy1 in zones_now:
                        ix0, iy0 = round(zx0 * PREVIEW[0]), round(zy0 * PREVIEW[1])
                        ix1, iy1 = round(zx1 * PREVIEW[0]), round(zy1 * PREVIEW[1])
                        if ix1 > ix0 and iy1 > iy0:
                            dots[iy0:iy1, ix0:ix1] = (dots[iy0:iy1, ix0:ix1].astype(np.uint16) * 45 // 100).astype(np.uint8)
                            cv2.rectangle(dots, (ix0, iy0), (ix1, iy1), z_col, 1)
                            cv2.putText(dots, z_lbl, (ix0 + 4, min(iy1 - 4, iy0 + 12)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, z_txt_col, 1, cv2.LINE_AA)
                    drag = self.drag_zone
                    if drag is not None:
                        dx0, dy0 = round(min(drag[0], drag[2]) * PREVIEW[0]), round(min(drag[1], drag[3]) * PREVIEW[1])
                        dx1, dy1 = round(max(drag[0], drag[2]) * PREVIEW[0]), round(max(drag[1], drag[3]) * PREVIEW[1])
                        cv2.rectangle(dots, (dx0, dy0), (dx1, dy1), (255, 190, 90), 2)
                    # Periodically refresh the lightweight face bounding box (~4-5 Hz)
                    # when face guard is enabled.
                    if self.face_guard_on and (assigned[side] is not None or assigned["Left" if side == "Right" else "Right"] is not None):
                        face_tick += 1
                        if face_guard.active_box(now) is None or face_tick >= 6:
                            face_tick = 0
                            if face_det is None:
                                face_det = mp.solutions.face_detection.FaceDetection(
                                    model_selection=0, min_detection_confidence=0.5)
                            dets = face_det.process(rgb).detections
                            if dets:
                                best = max(dets, key=lambda d: d.location_data.relative_bounding_box.width
                                           * d.location_data.relative_bounding_box.height)
                                bb = best.location_data.relative_bounding_box
                                face_guard.update((bb.xmin, bb.ymin, bb.xmin + bb.width, bb.ymin + bb.height), now)
                    fbox = face_guard.active_box(now) if self.face_guard_on else None
                    if fbox is not None:
                        cv2.rectangle(dots, (round(fbox[0] * PREVIEW[0]), round(fbox[1] * PREVIEW[1])),
                                      (round(fbox[2] * PREVIEW[0]), round(fbox[3] * PREVIEW[1])), (46, 50, 54), 1)
                    chosen = assigned[side] if self.swipe_on else None
                    h, w = rgb.shape[:2]
                    min_palm_px = self.min_palm_px
                    palm_only = self.palm_only_on
                    if chosen is not None:
                        image_hand, world_hand = chosen
                        side_check.see(tracker.conf[side], now)
                        pts = image_hand.landmark
                        img_xy = [(p.x * w, p.y * h) for p in pts]
                        raw_size = max(math.hypot(img_xy[9][0] - img_xy[0][0], img_xy[9][1] - img_xy[0][1]),
                                       math.hypot(img_xy[5][0] - img_xy[17][0], img_xy[5][1] - img_xy[17][1]))
                        self.live_palm_norm = raw_size * (480. / max(1., min(float(h), float(w) * 0.75)))
                        r_palm_x = sum(pts[i].x for i in (0, 5, 9, 13, 17)) / 5
                        r_palm_y = sum(pts[i].y for i in (0, 5, 9, 13, 17)) / 5
                        r_check = [(pts[i].x, pts[i].y) for i in (4, 8, 12, 16)] + [(r_palm_x, r_palm_y)]
                        r_in_zone = in_ignore_zones(r_palm_x, r_palm_y, zones_now)
                        if zone_blocks_hand(r_in_zone, zone_mode):
                            ui_pose = "kb"
                            for p in pts:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                        elif self.face_guard_on and face_guard.near_face(side, r_check, now):
                            near_face_main = True
                            for p in pts:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                        elif main_dist.check(raw_size, w, min_palm_px, h):
                            seen = now
                            r_world = [(p.x, p.y, p.z) for p in world_hand.landmark]
                            raw_pose = finger_pose(r_world, img_xy)
                            main_dorsal = palm_dorsal(img_xy, r_world, side)
                            eff_palm_only = effective_palm_only(palm_only, r_in_zone, zone_mode)
                            pose = main_gesture_pose(raw_pose, main_dorsal, palm_only=eff_palm_only)
                            main_palm_ok = (not eff_palm_only) or (main_dorsal <= PALM_ACTIVATE_MAX)
                            ui_pose = pose if main_palm_ok else "back"
                            right_palm = (sum(img_xy[i][0] for i in (0, 5, 9, 13, 17)) / 5,
                                          sum(img_xy[i][1] for i in (0, 5, 9, 13, 17)) / 5)
                            r_tip = img_xy[8]
                            hand_axis = (img_xy[9][0] - img_xy[0][0], img_xy[9][1] - img_xy[0][1])
                            if pose == "open":
                                # Track the palm while waving: finger flexion alone
                                # should not change windows.
                                x, y = right_palm
                            else:
                                x, y = img_xy[8]
                            size = max(14., raw_size)
                            if main_palm_ok:
                                for a, b in HAND_BONES:
                                    cv2.line(dots, (round(pts[a].x * PREVIEW[0]), round(pts[a].y * PREVIEW[1])),
                                             (round(pts[b].x * PREVIEW[0]), round(pts[b].y * PREVIEW[1])),
                                             BONE_COLOR, 2, cv2.LINE_AA)
                                for p in pts:
                                    cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 3, DOT, -1, cv2.LINE_AA)
                                cv2.circle(dots, (round(x * PREVIEW[0] / w), round(y * PREVIEW[1] / h)), 6, DOT, 2, cv2.LINE_AA)
                            else:
                                for p in pts:
                                    cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                        else:
                            too_far = True
                            for p in pts:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                    else:
                        self.live_palm_norm = None
                        main_dist.reset()
                    # The other hand drives the gaze-first pointer: open palm turns it
                    # on (gaze jumps once), smooth hand movement fine-tunes, pinch clicks/scrolls.
                    other_pose, ratio, palm, other_size, o_fist, other_dorsal = "missing", None, None, 1., False, None
                    other_side = "Left" if side == "Right" else "Right"
                    other = assigned[other_side] if self.pointer_hand_on else None
                    if not self.pointer_hand_on and hold.release():
                        self.pointer_mode(False)
                    if other is not None:
                        o = other[0].landmark
                        o_xy = [(p.x * w, p.y * h) for p in o]
                        raw_other = max(math.hypot(o_xy[9][0] - o_xy[0][0], o_xy[9][1] - o_xy[0][1]),
                                        math.hypot(o_xy[5][0] - o_xy[17][0], o_xy[5][1] - o_xy[17][1]))
                        o_palm_x = sum(o[i].x for i in (0, 5, 9, 13, 17)) / 5
                        o_palm_y = sum(o[i].y for i in (0, 5, 9, 13, 17)) / 5
                        o_check = [(o[i].x, o[i].y) for i in (4, 8, 12, 16)] + [(o_palm_x, o_palm_y)]
                        o_in_zone = in_ignore_zones(o_palm_x, o_palm_y, zones_now)
                        if zone_blocks_hand(o_in_zone, zone_mode):
                            for p in o:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                        elif self.face_guard_on and face_guard.near_face(other_side, o_check, now):
                            for p in o:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                        elif other_dist.check(raw_other, w, min_palm_px, h):
                            seen = now
                            o_world = [(p.x, p.y, p.z) for p in other[1].landmark]
                            other_pose = finger_pose(o_world, o_xy)
                            other_dorsal = palm_dorsal(o_xy, o_world, other_side)
                            o_eff_palm = effective_palm_only(palm_only, o_in_zone, zone_mode)
                            o_fist = is_fist(o_world)
                            ratio = pinch_ratio(o, other[1].landmark, w, h)
                            # Ulnar palm core (wrist + middle/ring/pinky MCP) stays steadier
                            # than index MCP when thumb and index close to pinch.
                            palm = (sum(o_xy[i][0] for i in (0, 9, 13, 17)) / 4,
                                    sum(o_xy[i][1] for i in (0, 9, 13, 17)) / 4)
                            other_size = max(14., raw_other)
                            color = (108, 203, 95) if (self.pointer.active and pinch.closed) else (
                                DOT if self.pointer.active else OTHER_DOT)
                            dot_r = 3 if (not o_eff_palm or self.pointer.active or other_dorsal <= PALM_ACTIVATE_MAX) else 2
                            for p in o:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), dot_r, color, -1, cv2.LINE_AA)
                            if self.pointer.active:
                                p_col = ((108, 203, 95) if pinch.closed
                                         else (252, 225, 0) if pinch_brake(ratio) < 1. else OTHER_DOT)
                                cv2.line(dots, (round(o[4].x * PREVIEW[0]), round(o[4].y * PREVIEW[1])),
                                         (round(o[8].x * PREVIEW[0]), round(o[8].y * PREVIEW[1])), p_col, 2, cv2.LINE_AA)
                        else:
                            for p in o:
                                cv2.circle(dots, (round(p.x * PREVIEW[0]), round(p.y * PREVIEW[1])), 2, OTHER_DOT, -1, cv2.LINE_AA)
                    else:
                        other_dist.reset()
                    # Pre-buffer gaze during the second half of left-palm hold so the
                    # eye jump fires instantaneously the moment pointer mode activates.
                    pre_pointer_gaze = (
                        self.enabled and not self.pointer.active
                        and self.gaze_ready and other_pose == "open"
                        and (not palm_only or (other_dorsal is not None and other_dorsal <= PALM_ACTIVATE_MAX))
                        and hold.open_since is not None and now - hold.open_since >= hold.START * .45)
                    need_pointer_gaze = (self.pointer.active and self.gaze_ready
                                         and (not self.pointer.jumped or self.pointer.auto_rejump))
                    need_field_gaze = (self.enabled and pose == "two"
                                       and self.gaze_ready and not recog.latched)
                    need_test_gaze = ((self.testing_gaze or self.carrying()) and self.gaze_ready)
                    need_hint_gaze = (self.click_hints_on and self.hint_gaze_req and self.gaze_ready)
                    # An ordinary mouse click shows where the user is looking: compare the
                    # next few frames with it to follow posture changes.
                    learn = self.click_learn
                    learn_ttl = .65
                    learn_need = 3
                    if learn is not None and (self.calibrating or not self.gaze_ready or now - learn[0] > learn_ttl):
                        self.click_learn = learn = None
                    if (self.calibrating or need_test_gaze or need_hint_gaze or pre_pointer_gaze
                            or need_pointer_gaze or need_field_gaze or learn is not None):
                        if mesh is None:
                            mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
                        # Run FaceMesh on <=640px unmirrored RGB (~5 ms) and warp the
                        # UniGaze face patch from full-resolution unmirrored RGB.
                        mesh_rgb = cv2.cvtColor(hand_frame, cv2.COLOR_BGR2RGB)
                        mesh_rgb.flags.writeable = False
                        face = mesh.process(mesh_rgb).multi_face_landmarks
                        if face:
                            face_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            flm = face[0].landmark
                            fx = [p.x for p in flm]
                            fy = [p.y for p in flm]
                            face_guard.update((1. - max(fx), min(fy), 1. - min(fx), max(fy)), now)
                            row = gaze.features(flm, (full_w, full_h), rgb=face_rgb, net=gaze_net, now=now)
                            if self.calibrating:
                                self.face_rows.append((time.monotonic(), row, gaze.viewing_state(flm, (full_w, full_h), face_rgb)))
                            if self.refine_target is not None:
                                self.refine_rows.append(row)
                                self.refine_state = gaze.viewing_state(flm, (full_w, full_h), face_rgb)
                            if learn is not None:
                                if click_at != learn[0]:
                                    click_rows, click_at = [], learn[0]
                                click_rows.append(row)
                                if len(click_rows) >= learn_need:
                                    trusted = self.finish is not None
                                    learned = self.looks.learn(click_rows, learn[1:], trusted)
                                    if learned is not None:
                                        raw, shown, used = learned
                                        self.diag.log(ev="gaze_click", t=round(now, 3), raw=[round(float(v)) for v in raw],
                                                      shown=[round(v) for v in shown], click=list(learn[1:]), used=used, finish=trusted,
                                                      state=gaze.viewing_state(flm, (full_w, full_h), face_rgb))
                                    if self.click_learn is learn:
                                        self.click_learn = None
                            if need_test_gaze:
                                pt = self.test_smoother.step(self.looks.point([row], follow=True))
                                b = desktop_bounds()
                                gx = max(b[0], min(b[2] - 1, float(pt[0])))
                                gy = max(b[1], min(b[3] - 1, float(pt[1])))
                                self.test_gaze_pt = (gx, gy)
                            if need_hint_gaze:
                                cur_seq = self.hint_seq
                                if cur_seq != hint_gaze_seq:
                                    hint_gaze_warmup.clear()
                                    hint_gaze_seq = cur_seq
                                hint_gaze_warmup.append(row)
                                # Single frames scatter by ~170 px, so average 7; during brief CPU spikes, fire as soon as >=1
                                # frame is ready past 0.28 s instead of stalling or timing out.
                                if len(hint_gaze_warmup) >= 7 or (now - self.hint_gaze_since >= .28 and hint_gaze_warmup):
                                    seen = list(hint_gaze_warmup)
                                    hint_gaze_warmup.clear()
                                    self.hint_gaze_req = False
                                    if self.looks.elsewhere(seen):
                                        self.hint_queue.put(("elsewhere", cur_seq))
                                    else:
                                        self.start_hint_search(self.looks.point(seen), seq=cur_seq)
                            if pre_pointer_gaze:
                                pred = self.looks.point([row], follow=True)
                                gaze_warmup.append(pred)
                                if len(gaze_warmup) > 8:
                                    del gaze_warmup[:-8]
                            elif need_pointer_gaze:
                                pred = self.looks.point([row], follow=True)
                                if not self.pointer.jumped:
                                    gaze_warmup.append(pred)
                                    if len(gaze_warmup) >= 7:
                                        med = np.median(np.asarray(gaze_warmup), axis=0)
                                        self.pointer.gaze = self.smoother.step(med)
                                        gaze_warmup.clear()
                                else:
                                    self.pointer.gaze = self.smoother.step(pred)
                            elif need_field_gaze:
                                field_gaze.append(self.looks.point([row], follow=True))
                        else:
                            gaze_net.reset_filters()
                            if need_hint_gaze:
                                self.hint_no_face += 1
                            if need_test_gaze:
                                self.test_gaze_pt = None
                    else:
                        if other_pose != "open":
                            gaze_warmup.clear()
                        hint_gaze_warmup.clear()
                    if not need_field_gaze and pose not in ("two", "missing"):
                        field_gaze.clear()
                    if frame_epoch != self.epoch:
                        continue
                    if epoch != self.epoch:
                        if hold.release():
                            self.pointer_mode(False)
                        epoch, recog, side_check = self.epoch, Gestures(), SideCheck()
                        tracker.reset()
                        gaze_warmup.clear()
                    now = time.monotonic()
                    typing = self.guard.active(now)
                    gate.step(palm, other_size, now)
                    event = pinch.step(ratio, fist=o_fist)
                    if event == "pinch" and self.pointer.active:
                        self.pointer.begin_pinch(now)
                    elif event == "release" and self.pointer.active:
                        post_pinch_until = now + .10
                    # Start requires an open palm facing the camera (never back of hand);
                    # once active, keep alive across open/one/two/pinch and slight edge tilts.
                    hold_pose = pointer_hold_pose(other_pose, other_dorsal, hold.held, pinch.closed, palm_only=palm_only)
                    change = hold.step(hold_pose, now, self.enabled, not typing)
                    if change:
                        init_gaze = None
                        if change == "press" and len(gaze_warmup) >= 2:
                            med = np.median(np.asarray(gaze_warmup), axis=0)
                            init_gaze = (float(med[0]), float(med[1]))
                        gaze_warmup.clear()
                        self.pointer_mode(change == "press", initial_gaze=init_gaze)
                    nudge.sensitivity = self.pointer_speed
                    if self.pointer.active:
                        active_hand = palm if other_pose in ("open", "one", "two") else None
                        held = pinch.closed or now < post_pinch_until
                        dx, dy = nudge.step(active_hand, held, size=other_size, now=now, brake=pinch_brake(ratio))
                        self.pointer.nudge(dx, dy)
                    else:
                        nudge.step(None)
                        self.pointer.cancel_pinch()
                    act = actions.step(event, palm, other_size, now) if self.pointer.active else actions.cancel()
                    if act == "click":
                        self.pointer.click()
                        self.result = "Pinch → click"
                    elif act == "ignored":
                        self.pointer.cancel_pinch()
                        self.result = "Pinch ignored: hand moving or just clicked"
                    elif act:
                        self.pointer.cancel_pinch()
                        self.pointer.scroll(act)
                        self.result = "Pinch and move → scroll"
                    diag = {} if self.diag.enabled else None
                    action = recog.step(pose, x, y, size, now, typing or near_face_main,
                                        palm_xy=right_palm, hand_axis=hand_axis, tip_xy=r_tip, diag=diag)
                    seen_action = action
                    action = side_check.gate(action, now)
                    self.main_sure = side_check.sure(now)
                    if self.diag.enabled:
                        dt_ms = round((now - prev_loop_t) * 1000) if prev_loop_t is not None else 0
                        prev_loop_t = now
                        if chosen is not None or action:
                            last_hand_log = now
                        if chosen is not None or action or (now - last_hand_log < .40):
                            rec = {"ev": "fire" if action else "frame", "t": round(now, 3), "dt_ms": dt_ms,
                                   "en": self.enabled, "pose": pose, "ui": ui_pose}
                            if chosen is not None:
                                rec["palm_px"] = round(raw_size * 640. / max(1., w), 1)
                            if right_palm is not None:
                                rec["pxy"] = [round(right_palm[0], 1), round(right_palm[1], 1)]
                            if r_tip is not None:
                                rec["txy"] = [round(r_tip[0], 1), round(r_tip[1], 1)]
                                rec["conf"] = round(tracker.conf[side], 2)
                            if seen_action and not action:
                                rec["held"] = seen_action
                            if too_far:
                                rec["gate"] = "too_far"
                            elif ui_pose == "kb":
                                rec["gate"] = "ignore_zone"
                            elif ui_pose == "back":
                                rec["gate"] = "back_of_hand"
                            elif near_face_main:
                                rec["gate"] = "near_face"
                            if recog.arm_at > now:
                                rec["entry_ms"] = round((recog.arm_at - now) * 1000)
                            if diag:
                                rec["d"] = diag
                            if action:
                                rec["act"] = action
                            self.diag.log(**rec)
                    else:
                        prev_loop_t = None
                    if self.enabled and action:
                        self.result = {"left":"Swipe left","right":"Swipe right","field":"Two fingers"}[action] + " detected"
                        cmd = action
                        if action in ("left", "right") and self.spatial_switch_on:
                            cmd = ("spatial", action)
                        elif action == "field" and field_gaze:
                            med = np.median(np.asarray(field_gaze), axis=0)
                            cmd = ("field", (float(med[0]), float(med[1])))
                            field_gaze.clear()
                        try:
                            self.commands.put_nowait((epoch, cmd, user.GetForegroundWindow(), time.monotonic()))
                        except queue.Full:
                            pass
                    self.cursor_state = (("pinch" if pinch.closed
                                          else "brake" if pinch_brake(ratio) < 1. else "aim")
                                         if self.pointer.active else None)
                    self.latest = Image.fromarray(dots), ui_pose, recog.latched, typing, self.pointer.active, too_far, near_face_main
                    self.camera_ready = True
        except cameras.CameraMissing:
            self.result = self.t("cam_missing", name=self.cam_name)
        except cameras.CameraSilent:
            self.result = self.t("cam_silent", name=self.cam_name or self.t("sec_camera_any"))
        except Exception as exc:
            self.result = str(exc)
        finally:
            if self.hold is not None and self.hold.release():
                self.pointer_mode(False)
            self.camera_ready = False
            self.enabled = False
            self.epoch += 1
            if grabber is not None:
                grabber.release()

    def pointer_mode(self, on, initial_gaze=None):
        if on == self.pointer.active:
            return
        self.smoother.reset()
        if on:
            self.pointer.start(initial_gaze=initial_gaze)
        else:
            self.pointer.end()
        self.outlines.put(None)
        if not on:
            text = "Pointer off"
        elif not self.gaze_ready:
            text = "Hand pointer on (calibrate gaze to jump by looking)"
        else:
            text = "Eye pointer on: look, move hand, pinch"
        self.result = text
        self.visuals.put((text, True, None))

    def calibrate(self):
        if not self.camera_ready or self.calibrating:
            self.result = "Camera not ready" if not self.camera_ready else self.result
            return
        self.toggle_test_gaze(False)
        self.close_hints()
        self.end_finish(done=False)
        self.close_screen_cards()
        self.looks.refresh()
        if len(self.looks.screens) > 1:
            self.open_screen_cards()
        else:
            self.calibrate_screen(self.looks.screens[0])

    def open_screen_cards(self):
        """With several monitors: a card in the middle of each one, to choose which to calibrate."""
        self.close_screen_cards()
        for screen in self.looks.screens:
            done = self.looks.calibrated(screen)
            win = tk.Toplevel(self, bg=BORDER_HI)
            win.withdraw()
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            box = tk.Frame(win, bg=CARD)
            box.pack(padx=1, pady=1)
            inner = tk.Frame(box, bg=CARD)
            inner.pack(padx=36, pady=28)
            tk.Label(inner, text=self.t("scr_done" if done else "scr_ask"), font=ui_font(15, "bold"), bg=CARD, fg=TEXT).pack()
            tk.Label(inner, text=self.t("scr_tip"), font=ui_font(10), bg=CARD, fg=MUTED, justify="center").pack(pady=(8, 18))
            row = tk.Frame(inner, bg=CARD)
            row.pack()
            PillButton(row, self.t("scr_again" if done else "scr_start"), lambda s=screen: self.calibrate_screen(s),
                       primary=not done, bg=CARD).pack(side="left", padx=(0, 10))
            PillButton(row, self.t("scr_close"), self.close_screen_cards, bg=CARD).pack(side="left")
            win.bind("<Escape>", lambda e: self.close_screen_cards())
            win.update_idletasks()
            x0, y0, x1, y1 = screen.rect
            cw, ch = win.winfo_reqwidth(), win.winfo_reqheight()
            win.geometry(f"{cw}x{ch}+{x0 + (x1 - x0 - cw) // 2}+{y0 + (y1 - y0 - ch) // 2}")
            win.deiconify()
            win.lift()
            self.screen_cards.append(win)

    def close_screen_cards(self):
        cards, self.screen_cards = self.screen_cards, []
        for win in cards:
            win.destroy()

    def calibrate_screen(self, screen):
        self.close_screen_cards()
        if not self.camera_ready or self.calibrating:
            return
        x0, y0, x1, y1 = screen.rect
        width, height = x1 - x0, y1 - y0
        win = tk.Toplevel(self)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry(f"{width}x{height}+{x0}+{y0}")
        # Mid grey: a dark screen lights the face differently and widens the pupils,
        # so what is learned on it does not hold on an ordinary desktop.
        canvas = tk.Canvas(win, bg=CAL_BG, highlightthickness=0, cursor="none")
        canvas.pack(fill="both", expand=True)
        win.bind("<Escape>", lambda e: self.finish_calibration(None))
        win.focus_force()
        self.cal = {"win": win, "canvas": canvas, "screen": screen, "size": (width, height), "samples": {}, "repeats": {}, "states": [],
                    # Shuffled, so slow slouching during calibration is not learned as screen position.
                    "dots": random.sample(CALIBRATION, len(CALIBRATION))}
        self.face_rows.clear()
        self.calibrating = True
        canvas.create_text(width/2, height/2, fill=CAL_INK, font=ui_font(15), justify="center",
                           text=self.t("cal_intro"))
        self.after(2600, lambda: self.calibration_dot(0))

    def screen_scale(self, screen):
        """Size factor for what is drawn on a monitor. Tk itself only knows the primary one's."""
        main = self.looks.screens[0]
        return self.winfo_fpixels("1i") / 96 * (1. if screen.primary else screen.dpi / main.dpi)

    def calibration_dot(self, index, started=None):
        cal = self.cal
        if not self.calibrating or cal is None:
            return
        if index == len(CALIBRATION) and "errors" not in cal:
            # Measure again the dots that do not fit the others: a blink, a glance
            # away or a missed face, and the area around them. The error itself is only logged, not shown.
            scale_px = cal["size"][0] / 3840
            again, cal["errors"] = gaze.dots_to_recheck(cal["samples"], scale_px)
            cal["dots"] += [(x / cal["size"][0], y / cal["size"][1]) for x, y in again]
            started = None  # the check takes a moment; time the next dot from now
        if index == len(cal["dots"]):
            return self.finish_calibration(cal)
        now = time.monotonic()
        started = now if started is None else started
        width, height = cal["size"]
        x, y = cal["dots"][index][0] * width, cal["dots"][index][1] * height
        scale = self.screen_scale(cal["screen"])
        r = 10 * scale + max(0., SETTLE - (now - started)) * 28 * scale
        c = cal["canvas"]
        c.delete("all")
        c.create_oval(x - r, y - r, x + r, y + r, outline=CAL_INK, width=2)
        c.create_oval(x - 5 * scale, y - 5 * scale, x + 5 * scale, y + 5 * scale, fill=ACCENT, outline=CAL_INK)
        c.create_text(width / 2, height / 2, fill="#5c5c60", font=ui_font(12),
                      text=self.t("cal_progress", cur=index + 1, total=len(cal["dots"])))
        if now - started < SETTLE + SAMPLE:
            return self.after(30, lambda: self.calibration_dot(index, started))
        got = [item for item in list(self.face_rows) if started + SETTLE <= item[0] <= started + SETTLE + SAMPLE]
        rows = [item[1] for item in got]
        cal["states"].extend(item[2] for item in got)
        if index < len(CALIBRATION):
            cal["samples"][(x, y)] = rows
        else:
            dot = min(cal["samples"], key=lambda d: math.hypot(d[0] - x, d[1] - y))
            if math.hypot(dot[0] - x, dot[1] - y) < 2:
                cal["repeats"][dot] = rows
            elif rows:
                cal["samples"][(x, y)] = rows  # a new point in a weak area
        self.calibration_dot(index + 1)

    def finish_calibration(self, cal):
        self.calibrating = False
        current, self.cal = self.cal, None
        if current:
            current["win"].destroy()
        if cal is None:
            self.result = "Calibration canceled"
            return
        samples, scale_px = cal["samples"], cal["size"][0] / 3840
        for dot, rows in cal["repeats"].items():
            gaze.merge_repeat(samples, dot, rows, scale_px)
        if not all(samples.values()) or sum(map(len, samples.values())) < len(CALIBRATION) * 2:
            self.result = "Calibration failed: face not found. Check light and camera view."
            self.visuals.put(("Calibration failed: face not found", False, None))
            return
        import numpy as np
        model = gaze.fit(np.vstack(list(samples.values())),
                         np.vstack([np.tile(d, (len(r), 1)) for d, r in samples.items()]))
        after = gaze.dot_errors(samples)
        self.diag.log(ev="gaze_cal", t=round(time.monotonic(), 3), state=[round(float(v), 4) for v in np.median(cal["states"], axis=0)],
                      added=[[round(v) for v in d] for d in list(samples)[len(CALIBRATION):]], repeated=[[round(v) for v in d] for d in cal["repeats"]],
                      before=round(float(np.median(list(cal["errors"].values())))) if all(map(math.isfinite, cal["errors"].values())) else None,
                      after=round(float(np.median(list(after.values())))),
                      dots=[[round(d[0]), round(d[1]), round(e)] for d, e in after.items()])
        self.looks.set_model(cal["screen"], model)
        self._refresh_gaze_status()
        self.start_finish(cal["screen"])

    def start_finish(self, screen):
        """Four clicks on the ordinary desktop, with the hand on the mouse, take
        out the shift between the calibration screen and normal use."""
        scale = self.screen_scale(screen)
        size = round(56 * scale)
        win = tk.Toplevel(self)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        canvas = tk.Canvas(win, width=size, height=size, bg=CAL_INK, highlightthickness=0, cursor="hand2")
        canvas.pack()
        m, d = size / 2, 6 * scale
        canvas.create_oval(4, 4, size - 4, size - 4, outline=ACCENT, width=2)
        canvas.create_oval(m - d, m - d, m + d, m + d, fill=ACCENT, outline="")
        self.finish = {"win": win, "index": 0, "size": size, "screen": screen.rect,
                       "since": time.monotonic(), "clicked": None}
        canvas.bind("<Button-1>", self.finish_click)
        self.place_finish()
        self.visuals.put((self.t("cal_finish"), True, None))

    def place_finish(self):
        f = self.finish
        (x, y), (x0, y0, x1, y1), size = FINISH[f["index"]], f["screen"], f["size"]
        f["win"].geometry(f"{size}x{size}+{x0 + round(x * (x1 - x0) - size / 2)}+{y0 + round(y * (y1 - y0) - size / 2)}")
        f["win"].lift()
        f["since"], f["clicked"] = time.monotonic(), None

    def finish_click(self, _event=None):
        f = self.finish
        pt = wintypes.POINT()
        if f is None or f["clicked"] is not None or not user.GetCursorPos(ctypes.byref(pt)):
            return
        f["clicked"] = time.monotonic()
        self.click_learn = (f["clicked"], pt.x, pt.y)

    def poll_finish(self):
        """Move to the next point once the camera has read the eyes for this one."""
        f, now = self.finish, time.monotonic()
        if f is None:
            return
        if f["clicked"] is None:
            if now - f["since"] > 20.:
                self.end_finish()
        elif self.click_learn is None or now - f["clicked"] > .6:
            f["index"] += 1
            if f["index"] < len(FINISH):
                self.place_finish()
            else:
                self.end_finish()

    def end_finish(self, done=True):
        f, self.finish = self.finish, None
        if f is None:
            return
        f["win"].destroy()
        if not done:
            return
        self.result = self.t("msg_cal_done", key=self.hint_key_name())
        if not all(map(self.looks.calibrated, self.looks.screens)):
            self.open_screen_cards()    # offer the other monitors
            return
        self.overlay.notice(self.t("msg_cal_toast"), self.t("cal_learns"), awake=True, ms=4500)

    def dispatch(self):
        import comtypes
        comtypes.CoInitialize()
        try:
            actions = FocusActions()
            self.trail_ref = actions.trail
            session = None
            while not self.stop.is_set():
                try:
                    epoch, cmd, hwnd, issued = self.commands.get(timeout=.3)
                except queue.Empty:
                    continue
                def valid():
                    look = isinstance(cmd, tuple) and cmd[0] == "look"      # works without gestures
                    return look or (self.enabled or cmd == "test") and self.epoch == epoch and time.monotonic()-issued < 2
                if valid() and hwnd:
                    try:
                        if session != epoch or cmd == "test":
                            actions.trail = WindowTrail()
                            self.trail_ref = actions.trail
                            session = None if cmd == "test" else epoch
                        if isinstance(cmd, tuple) and cmd[0] == "look":
                            name, arrow = "Hold", "→  "
                            text, rect, ok = actions.activate(cmd[1], valid)
                        elif isinstance(cmd, tuple) and cmd[0] == "activate":
                            name, arrow = "App list", "→  "
                            text, rect, ok = actions.run(cmd, hwnd, valid)
                        elif isinstance(cmd, tuple) and cmd[0] == "spatial":
                            swipe_dir = cmd[1]
                            name = "Swipe left" if swipe_dir == "left" else "Swipe right"
                            arrow = "←  " if swipe_dir == "left" else "→  "
                            text, rect, ok = actions.run(cmd, hwnd, valid)
                        elif isinstance(cmd, tuple) and cmd[0] == "field":
                            name, arrow = "Two fingers", ""
                            text, rect, ok = actions.run(cmd, hwnd, valid)
                        else:
                            name = {"left":"Swipe left","right":"Swipe right","field":"Two fingers","test":"Test switch"}[cmd]
                            text, rect, ok = actions.run("right" if cmd == "test" else cmd, hwnd, valid)
                            arrow = {"left": "←  ", "right": "→  ", "test": "→  "}.get(cmd, "")
                        self.trail_ref = actions.trail
                        self.trail_rev += 1
                        self.result = name + " → " + text
                        self.visuals.put((arrow + text, ok, rect))
                    except Exception:
                        self.result = "Action unavailable in this window"
                        self.visuals.put((self.result, False, None))
        except Exception as exc:
            self.result = str(exc)
        finally:
            comtypes.CoUninitialize()

    def poll(self):
        if self.cam_failed != self.shown_failed:
            self.shown_failed = self.cam_failed
            if self.cam_failed:
                self.cam_mode_label.configure(text="")
            self.preview.configure(text=self.t("no_camera" if self.cam_failed else "init_camera"))
            self._refresh_run_state()
        if self.camera_ready != self.toggle_ready:
            self.toggle_ready = self.camera_ready
            self.cam_btn.set_text(self._camera_text())
            if self.camera_mode is not None:
                cw, ch, cfps = self.camera_mode
                mode_txt = f"{cw}×{ch} · {cfps}fps"
                self.cam_mode_label.configure(text=mode_txt)
            self._refresh_run_state()
        self._animate_sleep()
        now_scr = time.monotonic()
        for i,key in enumerate((0x77,0x78) if self.gestures_ui else ()):
            down = bool(user.GetAsyncKeyState(key) & 0x8000)
            if not self.binding_hint_key and down and not self.keys[i] and (i==0 or self.enabled):
                self.switch()
            self.keys[i] = down
        self.poll_finish()
        if now_scr - self.screens_at > 2. and not self.calibrating and self.finish is None:
            self.screens_at = now_scr
            if self.looks.refresh():
                self.close_screen_cards()
                self._refresh_gaze_status()
        mouse_now = bool(user.GetAsyncKeyState(0x01) & 0x8000)
        if (mouse_now and not self.mouse_down and self.gaze_ready and self.camera_ready
                and not self.calibrating and self.finish is None and not self.pointer.active
                and time.monotonic() - self.own_click_at > .4):
            pt_click = wintypes.POINT()
            if user.GetCursorPos(ctypes.byref(pt_click)):
                self.click_learn = (time.monotonic(), pt_click.x, pt_click.y)
        self.mouse_down = mouse_now
        if self.binding_hint_key:
            esc_now = bool(user.GetAsyncKeyState(0x1B) & 0x8000)
            if esc_now and 0x1B not in self.bind_prev_down:
                self.esc_down = True
                self.finish_bind_hint_key(None)
            else:
                if not esc_now:
                    self.bind_prev_down.discard(0x1B)
                picked = None
                for vk in BINDABLE_VKS:
                    down_now = bool(user.GetAsyncKeyState(vk) & 0x8000)
                    if down_now and vk not in self.bind_prev_down:
                        picked = vk
                        break
                    if not down_now:
                        self.bind_prev_down.discard(vk)
                if picked is not None:
                    self.finish_bind_hint_key(picked)
        else:
            hk_name = vk_label(self.hint_vk)
            hk_state = user.GetAsyncKeyState(self.hint_vk)
            hk_down = bool(hk_state & 0x8000)
            hk_pressed = self.click_hints_on and not self.hint_key_down and bool(hk_state & 0x8001)
            if hk_pressed:
                self.overlay.hide_notice()
                # Pressing hotkey again while hints are open immediately rescans at your new gaze.
                rescan = (self.hint_mode is not None or self.hint_gaze_req or self.hint_busy
                          or self.action is not None or self.scroll is not None)
                if rescan:
                    self.close_hints()
                if not self.camera_ready and self.gaze_ready:
                    self.result = self.t("no_camera")
                    self.overlay.notice(self.t("no_camera"), self.t("no_camera_tip"))
                elif self.gaze_ready:
                    self.hint_no_face = 0
                    self.hint_gaze_req = True
                    self.hint_gaze_since = time.monotonic()
                    self.result = f"{hk_name}: rescanning targets…" if rescan else f"{hk_name}: scanning targets near gaze…"
                else:
                    pt = wintypes.POINT()
                    if user.GetCursorPos(ctypes.byref(pt)):
                        self.start_hint_search((float(pt.x), float(pt.y)))
                        self.result = f"{hk_name}: calibrate gaze to target by eye (using cursor)"
            self.hint_key_down = hk_down
            if hk_pressed:
                self.hold_since = time.monotonic()
            if not hk_down:
                self.hold_since, self.switch_next = None, False
            elif self.hold_since is not None and time.monotonic() - self.hold_since >= HOLD:
                self.hold_to_switch()
        while not self.hint_queue.empty():
            ev = self.hint_queue.get_nowait()
            if ev[0] == "elsewhere":
                if ev[1] == self.hint_seq:
                    self.result = f"{self.t('other_screen')} · {self.t('other_screen_tip')}"
                    self.overlay.notice(self.t("other_screen"), self.t("other_screen_tip"))
            elif ev[0] == "ready":
                _, ev_seq, gaze_pt, rects, info = ev
                if ev_seq != self.hint_seq or not self.click_hints_on:
                    continue
                self.hint_busy = False
                if self.practice is not None:
                    self.practice.hints(rects)
                src = info.pop("src", [])
                self.diag.log(ev="hints", ts=round(time.time()), n={k: src.count(k) for k in ("uia", "text", "model", "cv", "grab")}, **info)
                if not rects:
                    self.result = f"{vk_label(self.hint_vk)}: no clickable targets found"
                    self.overlay.show("No targets found near gaze", False, None)
                    self.open_scroll(gaze_pt, idle=AUTO_TIMEOUT)    # plain text can still be scrolled
                else:
                    items = list(zip(KEYS, rects))
                    self.hint_overlay.show(items, gaze_pt)
                    self._draw_gaze_viz(gaze_pt)
                    cur_seq = self.hint_seq
                    cap_hk = HotkeyCapture([k for k, _ in items], lambda tag, s=cur_seq: self.hint_queue.put(("key", s, tag)),
                                           arrows=("UP", "DOWN"))
                    cap_hk.start()
                    self.hint_mode = {"gaze": gaze_pt, "items": items, "src": src, "det": info.get("det"), "capture": cap_hk,
                                      "until": time.monotonic() + AUTO_TIMEOUT}
                    self.result = f"Press key ({len(items)} targets) or Space/Enter · {vk_label(self.hint_vk)} rescans · Esc cancels"
            elif ev[0] == "action":
                if ev[1] == self.hint_seq and self.action is not None:
                    self.action_event(ev[2])
            elif ev[0] == "scroll":
                if ev[1] == self.hint_seq and self.scroll is not None:
                    self.scroll_key(*ev[2:])
            elif ev[0] == "switch":
                if ev[1] == self.hint_seq:
                    self.hold_to_switch(ev[2])
            elif ev[0] == "key":
                _, ev_seq, tag = ev
                if ev_seq != self.hint_seq:
                    continue
                mode = self.hint_mode
                self.close_hints()
                if tag in ("UP", "DOWN"):
                    if mode is not None:
                        if mode["capture"].thread is not None:
                            mode["capture"].thread.join(.3)     # until it lets go of the arrow keys
                        self.open_scroll(mode["gaze"], tag)
                    continue
                # Shift asks for more, unless it is only down because it is the hotkey itself.
                other = mode is not None and mode["capture"].shift and not (
                    self.hint_vk in (0xA0, 0xA1) and user.GetAsyncKeyState(self.hint_vk) & 0x8000)
                if mode is not None:
                    rank = 0 if tag == "ENTER" else next((i for i, (k, _) in enumerate(mode["items"]) if k == tag), None)
                    self.diag.log(ev="hint_pick", ts=round(time.time()), det=mode["det"], rank=rank,
                                  src=mode["src"][rank] if rank is not None and rank < len(mode["src"]) else None)
                if mode is not None and tag != "CANCEL":
                    items = mode["items"]
                    chosen_rect = items[0][1] if tag == "ENTER" else next((r for k, r in items if k == tag), None)
                    if chosen_rect is not None:
                        if other:
                            grab = rank is not None and rank < len(mode["src"]) and mode["src"][rank] == "grab"
                            self.open_actions(mode, chosen_rect, grab)
                            continue
                        target_pt = center(chosen_rect)
                        release_modifiers()
                        self.own_click_at = time.monotonic()
                        click_at(*target_pt)
                        if self.park_cursor_on:
                            self.after(60, lambda p=target_pt: self._park_cursor_after_click(p))
                        self.looks.observe(mode["gaze"], target_pt)
                        label = items[0][0] if tag == "ENTER" else tag
                        self.result = f"{vk_label(self.hint_vk)} → clicked {label}"
                elif tag == "CANCEL":
                    self.result = "Click hints canceled"
        waited = time.monotonic() - self.hint_gaze_since if self.hint_gaze_req else 0.
        if face_missing(waited, self.hint_no_face):
            self.hint_gaze_req = False
            self.result = f"{self.t('no_face')} · {self.t('no_face_tip')}"
            self.overlay.notice(self.t("no_face"), self.t("no_face_tip"))
        if self.hint_mode is not None and time.monotonic() >= self.hint_mode["until"]:
            self.close_hints("Click hints timed out")
        self.poll_carry()
        self.poll_scroll()
        if self.practice is not None:
            self.practice.poll()
        if self.action is not None and time.monotonic() >= self.action["until"]:
            self.close_hints(self.t("act_cancel"))
        esc = bool(user.GetAsyncKeyState(0x1B) & 0x8000)
        if esc and not self.esc_down and not self.binding_hint_key:
            if self.hint_mode is not None or self.hint_gaze_req or self.hint_busy or self.action is not None or self.scroll is not None:
                self.close_hints("Click hints canceled")
            elif self.practice is not None:
                self.practice.end()
            elif self.testing_gaze:
                self.toggle_test_gaze(False)
                self.result = "Gaze test stopped"
            elif self.finish is not None:
                self.end_finish()
        self.esc_down = esc
        if self.latest:
            frame, pose, latched, typing, pointing, too_far, near_face = self.latest
            if self.settings_open and self.active_tab == "camera":
                self.photo = ImageTk.PhotoImage(frame)
                self.preview.configure(image=self.photo, text="")
            hand_lbl = self.t("hand_right" if self.side == "Right" else "hand_left")
            if not self.swipe_on and not self.pointer_hand_on:
                h_txt, h_col = self.t("st_hand_off"), MUTED
            elif typing:
                h_txt, h_col = self.t("st_hand_typing"), MUTED
            elif pointing:
                h_txt, h_col = self.t("st_hand_ptr"), ACCENT
            elif near_face and pose == "missing":
                h_txt, h_col = self.t("st_hand_face"), MUTED
            elif too_far and pose == "missing":
                h_txt, h_col = self.t("st_hand_far"), MUTED
            elif pose in ("one", "two", "open", "rest"):
                h_txt, h_col = self.t("st_hand_detected", hand=hand_lbl), TEXT
            elif pose == "back":
                h_txt, h_col = self.t("st_hand_back"), MUTED
            elif pose == "kb":
                h_txt, h_col = self.t("st_hand_kb"), MUTED
            else:
                h_txt, h_col = self.t("st_hand_ready", hand=hand_lbl), MUTED
            self.hand_status.configure(text=h_txt, fg=h_col)
        outline, changed = None, False
        while not self.outlines.empty():
            outline, changed = self.outlines.get_nowait(), True
        if changed:
            if outline is None:
                self.overlay.unselect()
            else:
                self.overlay.select(outline)
        visual = None
        while not self.visuals.empty():
            visual = self.visuals.get_nowait()
        if visual:
            self.overlay.show(*visual)
        if self.guard.error and not self.result:
            self.result = self.guard.error
        if self.settings_open and self.active_tab == "camera":
            self._refresh_range_hint()
        if self.testing_gaze:
            sp_state = user.GetAsyncKeyState(0x20)
            sp_down = bool(sp_state & 0x8000)
            if not self.space_down and bool(sp_state & 0x8001) and self.refine_target is None:
                if self.gaze_ready:
                    pt_cur = wintypes.POINT()
                    if user.GetCursorPos(ctypes.byref(pt_cur)):
                        self.refine_rows = []
                        self.refine_target = (float(pt_cur.x), float(pt_cur.y))
                        self.refine_until = time.monotonic() + .9
                else:
                    self.result = "Run Calibrate once first to enable pinpoint refinement"
            self.space_down = sp_down
            if self.refine_target is not None and time.monotonic() >= self.refine_until:
                target_xy, rows_add = self.refine_target, list(self.refine_rows)
                self.refine_target = None
                self.refine_rows = []
                if len(rows_add) >= 4:
                    learned = self.looks.learn(rows_add, target_xy, trusted=True)
                    self.test_smoother.reset()
                    if learned is None:
                        self.overlay.show(self.t("other_screen"), False, None)
                    else:
                        self.diag.log(ev="gaze_align", t=round(time.monotonic(), 3), state=self.refine_state, raw=[round(float(v)) for v in learned[0]], target=[round(v) for v in target_xy])
                        self.overlay.show(f"Gaze realigned at ({round(target_xy[0])}, {round(target_xy[1])})", True, None)
                else:
                    self.overlay.show("Refine failed: keep looking at cursor", False, None)
            self.overlay.gaze_dot(self.test_gaze_pt)
            self._draw_gaze_viz(self.test_gaze_pt)
            if self.refine_target is not None:
                self.feedback.configure(
                    text=f"Refining at ({round(self.refine_target[0])}, {round(self.refine_target[1])}) — keep eyes on cursor…")
            elif self.test_gaze_pt is not None:
                self.feedback.configure(
                    text=f"Gaze test: ({round(self.test_gaze_pt[0])}, {round(self.test_gaze_pt[1])})  ·  Space: refine at cursor  ·  Esc: stop")
            else:
                self.feedback.configure(text="Gaze test: face not found  ·  Esc to stop")
        else:
            self.space_down = bool(user.GetAsyncKeyState(0x20) & 0x8000)
            self.overlay.gaze_dot(None)
            if self.result:
                self.feedback.configure(text=self.result)
        in_ptr = self.enabled and self.pointer.active
        if in_ptr:
            pt = wintypes.POINT()
            if user.GetCursorPos(ctypes.byref(pt)):
                self.overlay.cursor((pt.x, pt.y), self.cursor_state or "aim")
        else:
            self.overlay.cursor(None)
        now_ui = time.monotonic()
        show_hints = (
            self.enabled and self.swipe_on and not in_ptr and self.latest is not None
            and not self.latest[3] and self.latest[1] in ("open", "one") and self.main_sure)
        if show_hints:
            self.hint_hide_at = now_ui + .25
            fg = user.GetForegroundWindow()
            key = (fg, self.spatial_switch_on, self.trail_rev)
            c_key, c_t, c_val = self.hint_cache
            if key != c_key or now_ui - c_t > .40:
                c_val = swipe_preview(self.trail_ref, fg, self.spatial_switch_on)
                self.hint_cache = (key, now_ui, c_val)
            self.overlay.swipe_hints(*c_val)
        elif now_ui >= self.hint_hide_at or not self.enabled or in_ptr:
            self.overlay.swipe_hints(None, None)
        hint_active = self.finish is not None or self.hint_mode is not None or self.hint_gaze_req or self.hint_busy or self.binding_hint_key or self.action is not None or self.scroll is not None
        self.after(20 if (in_ptr or self.testing_gaze or hint_active) else 40, self.poll)


if __name__ == "__main__":
    import os
    import sys
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    user_data.bring_over()
    app = Panel()
    app._exit_on_close = True
    app.mainloop()
    # Camera/COM/hook clean-up must never leave a dead pythonw.exe behind.
    end_process()
