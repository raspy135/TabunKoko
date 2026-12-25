import json
import math
import os
import tempfile
import types
import unittest

import numpy as np

import gaze
import shortcuts
from screens import OUTER_DOT, ScreenGaze, Screen, drift_path, model_path, scale_at, screen_at

LEFT = Screen("left", (-1920, 200, 0, 1280), 96, False)
MAIN = Screen("main", (0, 0, 3840, 2160), 144, True)
RIGHT = Screen("right", (3840, 0, 6400, 1440), 96, False)
# Physical place of each monitor in metres (camera at the origin): top left corner, x axis, y axis.
turn = math.radians(25)
ROOM = {
    "main": ((-.30, .01, 0.), (.60, 0., 0.), (0., .34, 0.)),
    "right": ((.32, .01, 0.), (.55 * math.cos(turn), 0., .55 * math.sin(turn)), (0., .31, 0.)),
    "left": ((-.32 - .5 * math.cos(turn), .05, .5 * math.sin(turn)), (.5 * math.cos(turn), 0., -.5 * math.sin(turn)), (0., .28, 0.)),
}


def look_at(screen, x, y, rng=None, head=(0., .05, .62), noise=.012, shift=(0., 0.)):
    """The numbers UniGaze would give for eyes on pixel (x, y) of a monitor."""
    x0, y0, x1, y1 = screen.rect
    corner, ax, ay = (np.array(v) for v in ROOM[screen.id])
    spot = corner + ax * (x - x0) / (x1 - x0) + ay * (y - y0) / (y1 - y0)
    head = np.array(head)
    way = spot - head
    tan = np.array([way[0], way[1]]) / max(.15 * np.linalg.norm(way), -way[2])
    if rng is not None:
        tan = tan + rng.normal(0, noise, 2)
    tan = tan + shift
    hit = head[:2] + head[2] * tan
    return np.array([hit[0], hit[1], tan[0], tan[1], math.atan(tan[1]), math.atan(tan[0]), *head, 0., 0., 0.], np.float32)


def calibrate(looks, screen, rng):
    w, h = screen.rect[2] - screen.rect[0], screen.rect[3] - screen.rect[1]
    rows, dots = [], []
    for u, v in shortcuts.CALIBRATION:
        for _ in range(12):
            rows.append(look_at(screen, screen.rect[0] + u * w, screen.rect[1] + v * h, rng))
            dots.append((u * w, v * h))
    looks.set_model(screen, gaze.fit(np.array(rows), np.array(dots)))


class ScreenGazeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.now = [1e6]
        self.dir = tempfile.mkdtemp()

    def looks(self, *screens):
        self.attached = tuple(screens)
        return ScreenGaze(self.dir, lister=lambda: self.attached, clock=lambda: self.now[0])

    def frames(self, screen, x, y, n=7, **k):
        return [look_at(screen, x, y, self.rng, **k) for _ in range(n)]

    def spots(self, screen, n=40, edge=.05):
        x0, y0, x1, y1 = screen.rect
        for u, v in self.rng.uniform(edge, 1 - edge, (n, 2)):
            yield x0 + u * (x1 - x0), y0 + v * (y1 - y0)

    def error(self, looks, screen, **k):
        return np.median([math.dist(looks.point(self.frames(screen, *p, **k)), p) for p in self.spots(screen)])

    def test_one_monitor_gives_the_plain_calibration(self):
        looks = self.looks(MAIN)
        calibrate(looks, MAIN, self.rng)
        model, drift = gaze.load(model_path(self.dir, 1)), gaze.DriftCorrector(1., clock=lambda: self.now[0])
        for p in self.spots(MAIN, 12, edge=0.):
            rows = self.frames(MAIN, *p, n=3)
            raw = np.median(gaze.predict(model, np.array(rows)), axis=0)
            shown = drift.apply(raw)
            got = looks.learn(rows, p)
            np.testing.assert_allclose(got[0], raw, atol=1e-6)
            np.testing.assert_allclose(got[1], shown, atol=1e-6)
            self.assertEqual(got[2], drift.learn(raw, p))
            rows = self.frames(MAIN, *p)
            want = np.median([drift.apply(gaze.predict(model, r)[0]) for r in rows], axis=0)
            np.testing.assert_allclose(looks.point(rows), want, atol=1e-6)

    def test_each_monitor_is_told_apart(self):
        looks = self.looks(MAIN, LEFT, RIGHT)
        for s in (MAIN, LEFT, RIGHT):
            calibrate(looks, s, self.rng)
        for s in (MAIN, LEFT, RIGHT):
            right = sum(screen_at(looks.point(self.frames(s, *p)), self.attached).id == s.id for p in self.spots(s, 60))
            self.assertGreaterEqual(right, 57, s.id)
            self.assertLess(self.error(looks, s), 260, s.id)

    def test_clicks_elsewhere_leave_the_main_monitor_alone(self):
        looks = self.looks(MAIN, RIGHT)
        calibrate(looks, MAIN, self.rng)
        before = self.error(looks, MAIN)
        for p in self.spots(RIGHT, 20):
            self.assertIsNone(looks.learn(self.frames(RIGHT, *p, n=3), p))
            self.assertFalse(looks.observe((3700, 900), p))
            self.now[0] += 10
        self.assertEqual(looks.cals[0].drift.samples, [])
        self.assertLess(self.error(looks, MAIN), before + 40)

    def test_says_when_the_eyes_are_on_an_uncalibrated_monitor(self):
        looks = self.looks(MAIN, RIGHT)
        calibrate(looks, MAIN, self.rng)
        far = [(x, y) for x, y in self.spots(RIGHT, 80) if x > 5300]
        self.assertGreater(sum(looks.elsewhere(self.frames(RIGHT, *p)) for p in far), .9 * len(far))
        self.assertEqual(sum(looks.elsewhere(self.frames(MAIN, *p)) for p in self.spots(MAIN, 60, 0.)), 0)
        alone = self.looks(MAIN)
        self.assertFalse(alone.elsewhere(self.frames(RIGHT, 5000, 700)))

    def test_a_new_posture_is_learned_from_clicks(self):
        looks = self.looks(MAIN, RIGHT)
        calibrate(looks, MAIN, self.rng)
        calibrate(looks, RIGHT, self.rng)
        moved = {"shift": (.12, .05)}
        for p in self.spots(MAIN, 10):
            looks.learn(self.frames(MAIN, *p, n=3, **moved), p)
            self.now[0] += 15
        right = sum(screen_at(looks.point(self.frames(s, *p, **moved)), self.attached).id == s.id
                    for s in (MAIN, RIGHT) for p in self.spots(s, 40))
        self.assertGreaterEqual(right, 74)
        self.assertEqual(looks.cals[1].drift.samples, [])

    def test_survives_restart_rearranging_and_unplugging(self):
        looks = self.looks(MAIN, RIGHT)
        calibrate(looks, MAIN, self.rng)
        calibrate(looks, RIGHT, self.rng)
        looks.learn(self.frames(RIGHT, 5000, 700, n=3), (5040, 720), trusted=True)
        self.assertTrue(os.path.isfile(drift_path(self.dir, 2)))
        again = self.looks(MAIN, RIGHT)
        self.assertEqual([c.id for c in again.cals], ["main", "right"])
        self.assertEqual(len(again.cals[1].drift.samples), 1)
        # The right monitor becomes the primary one, now at the origin.
        flipped = Screen("right", (0, 0, 2560, 1440), 96, True), Screen("main", (-3840, 0, 0, 2160), 144, False)
        self.attached = flipped
        self.assertTrue(again.refresh())
        self.assertFalse(again.refresh())
        x, y = again.point(self.frames(RIGHT, 5000, 700))
        self.assertLess(math.dist((x, y), (5000 - 3840, 700)), 300)
        self.attached = (Screen("main", (0, 0, 3840, 2160), 144, True),)
        again.refresh()
        self.assertEqual([s.id for s, _ in again.live], ["main"])

    def test_calibration_from_before_keeps_working(self):
        looks = self.looks(MAIN)
        calibrate(looks, MAIN, self.rng)
        path = model_path(self.dir, 1)
        with open(path, encoding="utf-8") as src:
            old = json.load(src)
        del old["screen"], old["size"]
        with open(path, "w", encoding="utf-8") as out:
            json.dump(old, out)
        rows = self.frames(MAIN, 900, 500)
        want = looks.point(rows)
        looks = self.looks(MAIN)
        np.testing.assert_allclose(looks.point(rows), want, atol=1e-6)
        self.assertEqual(gaze.load(path)["screen"], "main")
        self.assertEqual(gaze.load(path)["size"], [3840, 2160])
        self.assertEqual(shortcuts.CALIBRATION[-1], tuple(OUTER_DOT))
        # The same monitor under another name is still used when it is the only choice.
        looks = self.looks(MAIN._replace(id="renamed"))
        self.assertTrue(looks.ready)
        np.testing.assert_allclose(looks.point(rows), want, atol=1e-6)

    def test_estimate_may_cross_a_border_but_not_leave_the_monitors(self):
        looks = self.looks(MAIN, RIGHT)
        calibrate(looks, MAIN, self.rng)
        cal = looks.cals[0]
        rows = self.frames(MAIN, 3800, 900)
        cal.drift.apply = lambda p: (3950., 900.)
        self.assertEqual(looks.point(rows), (3950., 900.))
        cal.drift.apply = lambda p: (3950., 1900.)      # below the shorter right monitor
        x, y = looks.point(rows)
        self.assertTrue(any(s.rect[0] <= x < s.rect[2] and s.rect[1] <= y < s.rect[3] for s in self.attached), (x, y))
        cal.drift.apply = lambda p: (-300., 900.)
        self.assertEqual(looks.point(rows), (0, 900.))

    def test_targets_on_both_sides_of_a_border_are_found(self):
        import cv2
        import gaze_click
        import mss
        import screens
        import switcher
        from unittest import mock
        desktop = np.full((1440, 6400, 4), 245, np.uint8)
        for x in (3700, 3900):
            cv2.rectangle(desktop, (x, 700), (x + 90, 740), (40, 40, 40, 255), 2)
            cv2.putText(desktop, "Open", (x + 16, 728), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20, 255), 2)

        class Grab:
            __enter__ = lambda s: s
            __exit__ = lambda s, *a: None
            grab = lambda s, b: desktop[b["top"]:b["top"] + b["height"], b["left"]:b["left"] + b["width"]]
        with mock.patch.object(mss, "MSS", Grab), mock.patch.object(switcher, "desktop_bounds", lambda: (0, 0, 6400, 1440)), \
                mock.patch.object(screens, "list_screens", lambda: (MAIN, RIGHT)), \
                mock.patch.object(gaze_click, "ui_detector", lambda *a: types.SimpleNamespace(available=False)), \
                mock.patch.object(gaze_click, "_target_window", lambda *a: (None, None)), \
                mock.patch.object(gaze_click, "_uia_candidates", lambda *a, **k: ([], [])):
            found = gaze_click.find_candidates((3830, 720))
        middles = [(r[0] + r[2]) / 2 for r in found]
        self.assertTrue(any(m < 3840 for m in middles) and any(m > 3840 for m in middles), found)

    def test_nothing_calibrated(self):
        looks = self.looks(MAIN, RIGHT)
        self.assertFalse(looks.ready)
        self.assertIsNone(looks.point(self.frames(MAIN, 900, 500)))
        self.assertIsNone(looks.learn(self.frames(MAIN, 900, 500), (900, 500)))
        self.assertFalse(looks.observe((900, 500), (900, 500)))

    def test_scale_follows_the_monitor(self):
        self.assertEqual(scale_at((5000, 100), (MAIN, RIGHT._replace(dpi=192))), 2.)
        self.assertEqual(screen_at((-1, 700), (MAIN, LEFT)).id, "left")
        self.assertEqual(screen_at((-50, 100), (MAIN,)).id, "main")


class ParkCursorTests(unittest.TestCase):
    def test_cursor_goes_to_the_edge_of_the_clicked_monitor(self):
        class User:
            at, moved = (5000, 700), None

            def GetCursorPos(self, ref):
                ref._obj.x, ref._obj.y = self.at
                return True

            def SetCursorPos(self, x, y):
                self.moved = (x, y)
        fake, real = User(), shortcuts.user
        panel = types.SimpleNamespace(park_cursor_on=True, looks=types.SimpleNamespace(screens=(MAIN, RIGHT)))
        shortcuts.user = fake
        try:
            shortcuts.Panel._park_cursor_after_click(panel, (5001, 701))
            self.assertEqual(fake.moved, (6399, 720))
            fake.moved = None
            shortcuts.Panel._park_cursor_after_click(panel, (5200, 701))     # the user already moved the mouse
            self.assertIsNone(fake.moved)
            panel.park_cursor_on = False
            shortcuts.Panel._park_cursor_after_click(panel, (5001, 701))
            self.assertIsNone(fake.moved)
        finally:
            shortcuts.user = real


if __name__ == "__main__":
    unittest.main()
