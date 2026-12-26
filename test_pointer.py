import os
import tempfile
import unittest
import numpy as np
import gaze
from pointer import choose, gap
from shortcuts import Pinch


class PinchTests(unittest.TestCase):
    def test_one_click_per_pinch(self):
        p = Pinch()
        ratios = [.6, .5, .2, .18, .2, .3, .35, .5, .6, .2, .2]
        events = [p.step(r) for r in ratios]
        self.assertEqual(events.count("pinch"), 2)
        self.assertEqual(events.index("pinch"), 3)   # two frames below DOWN

    def test_hysteresis_ignores_wobble(self):
        p = Pinch()
        events = [p.step(r) for r in [.2, .2, .3, .38, .3, .25, .39]]
        self.assertEqual(events.count("pinch"), 1)

    def test_lost_hand_resets(self):
        p = Pinch()
        [p.step(r) for r in (.2, .2)]
        self.assertTrue(p.closed)
        p.step(None)
        self.assertFalse(p.closed)


class TargetTests(unittest.TestCase):
    rects = [(100, 100, 140, 120), (400, 100, 440, 120), (0, 600, 1000, 640)]

    def test_gap(self):
        self.assertEqual(gap((0, 0, 10, 10), (5, 5)), 0)
        self.assertEqual(gap((0, 0, 10, 10), (13, 14)), 5)

    def test_picks_nearest(self):
        self.assertEqual(choose(self.rects, (150, 110)), self.rects[0])
        self.assertEqual(choose(self.rects, (390, 130)), self.rects[1])

    def test_nothing_out_of_range(self):
        self.assertIsNone(choose(self.rects, (2000, 2000)))

    def test_sticky_current_target(self):
        # Slightly closer to the second, but not by enough to move on.
        self.assertEqual(choose(self.rects, (280, 110), current=self.rects[0]), self.rects[0])
        self.assertEqual(choose(self.rects, (380, 110), current=self.rects[0]), self.rects[1])


class GazeModelTests(unittest.TestCase):
    def test_fit_save_load_geometric_fallback(self):
        import os, tempfile
        rng = np.random.default_rng(1)
        rows = rng.random((90, 7))
        targets = np.repeat(rng.random((9, 2)) * 1000, 10, axis=0)
        rows[:, :2] = targets / 1000 + rng.normal(0, .01, (90, 2))
        model = gaze.fit(rows, targets)
        path = os.path.join(tempfile.mkdtemp(), "g.json")
        gaze.save(model, path)
        again = gaze.load(path)
        self.assertEqual(again["version"], gaze.VERSION)
        self.assertEqual(again["kind"], "geo")
        err = np.abs(gaze.predict(again, rows) - gaze.predict(model, rows)).max()
        self.assertLess(err, 1e-6)
        self.assertLess(np.abs(gaze.predict(model, rows) - targets).mean(), 100)

    def test_fit_save_load_wide_features_krr_and_blink_rejection(self):
        import os, tempfile
        rng = np.random.default_rng(3)
        dots = np.array([[x, y] for y in (200., 1080., 1960.) for x in (300., 1920., 3540.)])
        rows, targets, clean_eval = [], [], []
        for x, y in dots:
            base = np.zeros(258, dtype=np.float32)
            base[0] = (x - 1920.) / 120.
            base[1] = (y - 1080.) / 120.
            base[2:18] = rng.normal(0, 0.2, 16)
            good = base + rng.normal(0, 0.08, (12, 258)).astype(np.float32)
            blinks = base + rng.normal(0, 0.08, (3, 258)).astype(np.float32)
            blinks[:, :2] = np.array([35., -35.], dtype=np.float32)  # blink/glance outlier
            rows.append(np.vstack([good, blinks]))
            targets.append(np.repeat([[x, y]], 15, axis=0))
            clean_eval.append(base)
        model = gaze.fit(np.vstack(rows), np.vstack(targets))
        self.assertEqual(model["kind"], "krr")
        path = os.path.join(tempfile.mkdtemp(), "g_krr.json")
        gaze.save(model, path)
        again = gaze.load(path)
        self.assertEqual(again["version"], gaze.VERSION)
        eval_arr = np.array(clean_eval)
        err_roundtrip = np.abs(gaze.predict(again, eval_arr) - gaze.predict(model, eval_arr)).max()
        self.assertLess(err_roundtrip, 1e-4)
        mean_err = np.linalg.norm(gaze.predict(again, eval_arr) - dots, axis=1).mean()
        self.assertLess(mean_err, 80.0)

    def test_calibration_grid_reaches_all_four_edges(self):
        from shortcuts import CALIBRATION
        xs = [p[0] for p in CALIBRATION]
        ys = [p[1] for p in CALIBRATION]
        self.assertEqual(len(CALIBRATION), 25)
        self.assertLessEqual(min(xs), 0.02)
        self.assertGreaterEqual(max(xs), 0.98)
        self.assertLessEqual(min(ys), 0.025)
        self.assertGreaterEqual(max(ys), 0.975)

    def test_calibration_repeats_only_the_dots_that_do_not_fit(self):
        rng = np.random.default_rng(5)
        mix = rng.normal(size=(2, 40))
        look = lambda x, y: [np.array([x / 1900. - 1., y / 1000. - 1.]) @ mix + rng.normal(0, .02, 40) for _ in range(10)]
        dots = [(x, y) for x in (70., 1000., 1920., 2840., 3770.) for y in (50., 560., 1080., 1600., 2110.)]
        samples = {d: look(*d) for d in dots}
        self.assertEqual(gaze.dots_to_recheck(samples)[0], [])         # nothing extra to look at
        wandered, unseen = (1920., 1080.), (2840., 560.)
        samples[wandered], samples[unseen] = look(3000., 200.), []
        redo = gaze.dots_to_recheck(samples)[0]
        self.assertEqual(set(redo[:2]), {wandered, unseen})
        self.assertEqual(len(redo), 3)                                 # plus one point in the weak area
        self.assertNotIn(redo[2], samples)
        for d in redo[:2]:
            gaze.merge_repeat(samples, d, look(*d))
        self.assertLess(max(gaze.dot_errors(samples).values()), 350.)
        good = samples[wandered]
        gaze.merge_repeat(samples, wandered, look(200., 1900.))   # a bad repeat is not used
        self.assertIs(samples[wandered], good)

    def test_fit_save_load_unigaze_ray_and_extrapolation(self):
        rng = np.random.default_rng(11)
        dots = np.array([[x, y] for y in (100., 560., 1080., 1600., 2060.)
                         for x in (100., 1000., 1920., 2840., 3740.)])
        rows, targets, eval_clean = [], [], []
        for x, y in dots:
            # Physically consistent ray coordinates: linear map to screen + mild quadratic bow.
            xh = -(x - 1920.) / 6000.
            yh = (y - 1080.) / 6000. + 0.015 * xh * xh
            base = np.array([xh, yh, xh / 0.6, yh / 0.6, yh * 1.1, -xh * 1.1,
                             0.02, -0.05, 0.60, 0.01, -0.02, 0.0], dtype=np.float32)
            good = base + rng.normal(0, 0.002, (10, 12)).astype(np.float32)
            blinks = base.copy() + rng.normal(0, 0.002, (2, 12)).astype(np.float32)
            blinks[:, :2] += np.array([0.8, -0.8], dtype=np.float32)  # blink outlier
            rows.append(np.vstack([good, blinks]))
            targets.append(np.repeat([[x, y]], 12, axis=0))
            eval_clean.append(base)
        model = gaze.fit(np.vstack(rows), np.vstack(targets))
        self.assertEqual(model["kind"], "ray")
        path = os.path.join(tempfile.mkdtemp(), "g_ray.json")
        gaze.save(model, path)
        again = gaze.load(path)
        self.assertEqual(again["kind"], "ray")
        eval_arr = np.array(eval_clean)
        self.assertLess(np.abs(gaze.predict(again, eval_arr) - gaze.predict(model, eval_arr)).max(), 1e-4)
        mean_err = np.linalg.norm(gaze.predict(again, eval_arr) - dots, axis=1).mean()
        self.assertLess(mean_err, 40.0)
        # Head translation / slouch (+10cm px/py/pz) while staring at the same screen point
        # (same 3D ray hit xh, yh) must produce zero spurious drift.
        shifted = eval_arr.copy()
        shifted[:, 6:9] += np.array([0.10, 0.08, -0.10], dtype=np.float32)
        shifted[:, 2:6] += np.array([0.15, -0.12, -0.10, 0.14], dtype=np.float32)
        self.assertLess(np.abs(gaze.predict(again, shifted) - gaze.predict(again, eval_arr)).max(), 1e-6)

    def test_unigaze_extract_on_synthetic_frame(self):
        import types
        eng = gaze.engine()
        if not eng.available:
            self.skipTest("UniGaze ONNX model not installed")
        lm = [types.SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        pts = {
            33: (.40, .44), 133: (.46, .44), 362: (.54, .44), 263: (.60, .44),
            75: (.47, .55), 305: (.53, .55),
        }
        for k, (x, y) in pts.items():
            lm[k].x, lm[k].y = x, y
        rgb = np.full((720, 1280, 3), 130, dtype=np.uint8)
        vec = gaze.features(lm, (1280, 720), rgb=rgb, net=eng, now=1.0)
        self.assertEqual(vec.shape, (12,))
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertGreater(vec[8], 0.05)  # positive face depth pz (meters)

    def test_ort_providers_respects_use_gpu_flag(self):
        self.assertEqual(gaze.ort_providers(use_gpu=False), ["CPUExecutionProvider"])
        provs = gaze.ort_providers(use_gpu=True)
        self.assertIn("CPUExecutionProvider", provs)

    def test_hardware_defaults_select_lightweight_mode_on_igpu_laptops(self):
        from shortcuts import DEFAULT_SETTINGS, apply_hardware_defaults
        igpu = apply_hardware_defaults(DEFAULT_SETTINGS, has_dgpu=False, has_saved_file=False)
        self.assertTrue(igpu["use_gpu_on"])
        self.assertEqual(igpu["cam_res"], "720p")
        dgpu = apply_hardware_defaults(DEFAULT_SETTINGS, has_dgpu=True, has_saved_file=False)
        self.assertTrue(dgpu["use_gpu_on"])
        self.assertEqual(dgpu["cam_res"], "auto")
        saved_igpu = apply_hardware_defaults(DEFAULT_SETTINGS, has_dgpu=False, has_saved_file=True)
        self.assertEqual(saved_igpu["cam_res"], "auto")

    def test_smoother(self):
        s = gaze.Smoother(alpha=.5)
        s.step((0, 0))
        self.assertEqual(list(s.step((10, 0))), [5, 0])

    def test_drift_corrector_converges_and_ignores_outliers(self):
        dc = gaze.DriftCorrector()
        for _ in range(10):
            jumped = dc.apply((500., 400.))
            dc.observe(jumped, (600., 400.))
        self.assertGreater(dc.apply((500., 400.))[0], 580.)
        self.assertLessEqual(dc.apply((500., 400.))[0], 601.)
        before = dc.apply((500., 400.))
        self.assertFalse(dc.observe(before, (1500., 400.)))                    # looked elsewhere
        self.assertFalse(dc.observe(before, (before[0] + 5., before[1] + 2.)))  # jitter
        self.assertEqual(dc.apply((500., 400.)), before)
        dc.reset()
        self.assertEqual(dc.apply((500., 400.)), (500., 400.))

    def test_one_alignment_fixes_a_large_shift_across_the_screen(self):
        dc = gaze.DriftCorrector()
        dc.align((994., 1376.), (1776., 1677.))  # measured: 782 px too far left
        for raw in ((994., 1376.), (100., 200.), (2900., 1900.)):
            x, y = dc.apply(raw)
            self.assertLess(abs(x - raw[0] - 782.), 200.)
            self.assertLess(abs(y - raw[1] - 301.), 80.)

    def test_alignments_at_top_and_bottom_do_not_erase_each_other(self):
        dc = gaze.DriftCorrector()
        dc.align((1240., 0.), (1790., 70.))
        dc.align((1240., 1520.), (1790., 2120.))
        self.assertEqual(len(dc.samples), 2)
        top, bottom = dc.apply((1240., 0.))[1], dc.apply((1240., 1520.))[1] - 1520.
        self.assertLess(top, bottom)               # the bottom gets the larger correction
        dc.align((3000., 1000.), (1500., 1000.))   # contradicts everything: new posture
        self.assertEqual(len(dc.samples), 1)

    def test_repeated_clicks_on_one_spot_do_not_replace_the_correction(self):
        dc = gaze.DriftCorrector()
        for x, y in ((500, 500), (2000, 900), (3000, 1500)):
            dc.learn((x, y), (x + 100, y + 50))
        for raw in ((2272, 1025), (2369, 1066), (2247, 1042), (2300, 1050)):     # another program at (691, 625)
            self.assertFalse(dc.learn(raw, (691, 625)))
        self.assertEqual(len(dc.samples), 3)

    def test_clicks_recover_a_large_shift_only_when_they_agree(self):
        dc = gaze.DriftCorrector()
        self.assertFalse(dc.learn((500., 500.), (1500., 500.)))
        self.assertFalse(dc.learn((2500., 900.), (300., 1900.)))
        self.assertFalse(dc.learn((900., 1500.), (1000., 200.)))
        self.assertEqual(dc.apply((500., 500.)), (500., 500.))
        self.assertFalse(dc.learn((500., 500.), (1500., 520.)))
        self.assertFalse(dc.learn((1500., 900.), (2450., 880.)))
        self.assertTrue(dc.learn((2000., 1500.), (2990., 1530.)))
        self.assertGreater(dc.apply((1000., 1000.))[0], 1600.)

    def test_drift_survives_restart(self):
        path = os.path.join(tempfile.mkdtemp(), "drift.json")
        gaze.DriftCorrector(path=path).align((500., 500.), (900., 450.))
        again = gaze.DriftCorrector(path=path)
        self.assertGreater(again.apply((500., 500.))[0], 850.)
        again.reset()
        self.assertEqual(gaze.DriftCorrector(path=path).apply((5., 5.)), (5., 5.))

    def test_stale_drift_fades_after_stepping_away(self):
        t = [1000.0]
        dc = gaze.DriftCorrector(clock=lambda: t[0])
        dc.align((500., 500.), (900., 900.))
        self.assertGreater(dc.apply((500., 500.))[0], 850.)
        # Step away for 90 minutes -> stale offset fades near zero instead of biasing return
        t[0] += 5400.0
        cx, cy = dc.correction((500., 500.))
        self.assertLess(abs(cx), 20.)
        self.assertLess(abs(cy), 20.)
        # First click back immediately replaces stale samples with the new posture
        self.assertTrue(dc.learn((500., 500.), (520., 480.)))
        self.assertEqual(len(dc.samples), 1)


if __name__ == "__main__":
    unittest.main()


import math
import threading
from pointer import GazePointer, HandNudge


class HandNudgeTests(unittest.TestCase):
    def test_still_hand_does_not_move(self):
        n = HandNudge(3840, 640)
        moves = [n.step((100 + .2 * (i % 2), 100)) for i in range(20)]
        self.assertTrue(all(m == (0., 0.) for m in moves))

    def test_slow_is_finer_than_fast(self):
        def travel(step_px):
            n = HandNudge(3840, 640)
            return sum(n.step((100 + step_px * i, 100))[0] for i in range(30)) / (step_px * 29)
        self.assertLess(travel(1.), travel(12.))

    def test_hold_and_lost_hand_reset(self):
        n = HandNudge(3840, 640)
        n.step((100, 100)); n.step((110, 100))
        self.assertEqual(n.step((200, 100), hold=True), (0., 0.))
        self.assertEqual(n.step((300, 100)), (0., 0.))  # no jump after the hold

    def test_distance_invariant_scaling(self):
        def travel(hand_size):
            n = HandNudge(3840, 640)
            step = .04 * hand_size
            return sum(n.step((100 + step * i, 100), size=hand_size, dt=1/30)[0] for i in range(25))
        near, far = travel(120.), travel(60.)
        self.assertAlmostEqual(near, far, delta=1e-6)

    def test_pre_pinch_brake_dampens_and_stops(self):
        n1, n2 = HandNudge(3840, 640), HandNudge(3840, 640)
        for i in range(10):
            dx1, _ = n1.step((100 + 3 * i, 100), size=80., dt=1/30, brake=1.0)
            dx2, _ = n2.step((100 + 3 * i, 100), size=80., dt=1/30, brake=0.25)
        self.assertGreater(dx1, 0)
        self.assertAlmostEqual(dx2, dx1 * .25, delta=1e-6)
        self.assertEqual(n1.step((140, 100), size=80., dt=1/30, brake=0.0), (0., 0.))

    def test_glitch_teleport_ignored(self):
        n = HandNudge(3840, 640)
        n.step((100, 100), size=80., dt=1/30)
        self.assertEqual(n.step((220, 100), size=80., dt=1/30), (0., 0.))


def frozen_pointer():
    p = GazePointer.__new__(GazePointer)   # no worker thread
    p.active, p.target, p.gaze = True, None, None
    p.aim, p.moved_at, p.away_since, p.jumped = (1000, 1000), 0., None, False
    p.frozen_until = math.inf              # never touches the real cursor
    p.lock = threading.Lock()
    p._bounds = lambda: (0, 0, 3840, 2160)  # not the real active window
    p.drift = (0., 0., 0.)
    p.auto_rejump = False
    p.constrain_to_window = False
    from collections import deque
    p.history = deque()
    p.pinch_anchor = None
    return p


class GazeJumpTests(unittest.TestCase):
    def test_first_gaze_jumps_at_once(self):
        p = frozen_pointer()
        p.gaze = (2000, 1200)
        p._follow_gaze(10.)
        self.assertEqual(p.aim, (2000, 1200))

    def test_default_gaze_never_fights_hand_after_initial_jump(self):
        p = frozen_pointer()
        p.gaze = (2000, 1200)
        p._follow_gaze(10.)
        self.assertEqual(p.aim, (2000, 1200))
        p.gaze = (3200, 1800)
        for t in (10.5, 11.0, 12.0, 15.0):
            p._follow_gaze(t)
        self.assertEqual(p.aim, (2000, 1200))
        p.rejump()
        p._follow_gaze(15.1)
        self.assertEqual(p.aim, (3200, 1800))

    def test_later_jumps_need_distance_and_dwell(self):
        p = frozen_pointer()
        p.auto_rejump = True
        p.jumped = True
        p.gaze = (1200, 1000)          # nearby: stay
        p._follow_gaze(10.)
        self.assertEqual(p.aim, (1000, 1000))
        p.gaze = (2500, 1000)          # far: wait for the dwell
        p._follow_gaze(10.)
        self.assertEqual(p.aim, (1000, 1000))
        p._follow_gaze(10. + GazePointer.DWELL + 1e-6)
        self.assertEqual(p.aim, (2500, 1000))

    def test_no_jump_while_hand_moves(self):
        p = frozen_pointer()
        p.auto_rejump = True
        p.jumped, p.moved_at = True, 10.
        p.gaze = (2500, 1000)
        for t in (10.1, 10.25, 10. + GazePointer.QUIET - .01):
            p._follow_gaze(t)
        self.assertEqual(p.aim, (1000, 1000))

    def test_jump_soon_after_hand_stops(self):
        p = frozen_pointer()
        p.auto_rejump = True
        p.jumped, p.moved_at = True, 10.
        p.gaze = (2500, 1000)
        t = 10.
        while p.aim == (1000, 1000) and t < 12:
            t += .015
            p._follow_gaze(t)
        self.assertEqual(p.aim, (2500, 1000))
        self.assertLess(t - 10., .7)


class DeliberateMotionTests(unittest.TestCase):
    def setUp(self):
        self.p = frozen_pointer()
        self.p.drift = (0., 0., 0.)

    def test_tremor_is_not_motion(self):
        # A raised palm shakes a few pixels back and forth every frame.
        moving = [self.p.deliberate(6 * (-1) ** i, 4 * (-1) ** (i // 2), i / 27, 3840) for i in range(60)]
        self.assertFalse(any(moving))

    def test_real_travel_is_motion(self):
        moving = [self.p.deliberate(8., 0., i / 27, 3840) for i in range(12)]
        self.assertTrue(moving[-1])

    def test_slow_creep_fades(self):
        # One pixel per frame never adds up to deliberate travel.
        self.assertFalse(any(self.p.deliberate(1., 0., i / 27, 3840) for i in range(200)))


from pointer import clamp, visible_part


class ActiveWindowTests(unittest.TestCase):
    window = (500, 300, 1500, 900)

    def test_clamp_keeps_point_inside(self):
        self.assertEqual(clamp((2500, 100), self.window), (1499, 300))
        self.assertEqual(clamp((800, 600), self.window), (800, 600))

    def test_partly_offscreen_window(self):
        self.assertEqual(visible_part((-200, 100, 900, 700), (0, 0, 3840, 2160)), (0, 100, 900, 700))
        self.assertEqual(visible_part((3830, 100, 4800, 700), (0, 0, 3840, 2160)), (0, 0, 3840, 2160))

    def test_gaze_and_hand_stay_in_window(self):
        p = frozen_pointer()
        p._bounds = lambda: self.window
        p.aim, p.jumped = (1000, 600), False
        p.gaze = (3000, 2000)              # looking outside the active window
        p._follow_gaze(10.)
        self.assertEqual(p.aim, (1499, 899))
        p.frozen_until, p.active = 0., True
        import pointer
        moved, pointer.user.SetCursorPos = pointer.user.SetCursorPos, lambda x, y: None
        try:
            p.nudge(-5000, 0)
        finally:
            pointer.user.SetCursorPos = moved
        self.assertEqual(p.aim, (500, 899))


class PinchStabilizationTests(unittest.TestCase):
    def test_begin_pinch_rolls_back_small_twitch_not_large_move(self):
        p = frozen_pointer()
        p._put(1000, 500, now=1.00)
        p._put(1018, 505, now=1.12)  # small pre-pinch twitch
        p.begin_pinch(now=1.13)
        self.assertEqual(p.pinch_anchor[0], (1000, 500))
        self.assertEqual(p.aim, (1000, 500))

        p.history.clear()
        p._put(1000, 500, now=2.00)
        p._put(1180, 500, now=2.12)  # deliberate large move
        p.begin_pinch(now=2.13)
        self.assertEqual(p.pinch_anchor[0], (1180, 500))

    def test_click_inside_target_uses_exact_aim_and_edge_snaps(self):
        import pointer
        p = frozen_pointer()
        p.frozen_until = 0.
        moves, events = [], []
        orig_pos, orig_evt = pointer.user.SetCursorPos, pointer.user.mouse_event
        pointer.user.SetCursorPos = lambda x, y: moves.append((x, y))
        pointer.user.mouse_event = lambda f, *a: events.append(f)
        try:
            p.target = (100, 100, 500, 140)
            p.aim = (130, 120)  # inside wide target: click exact aim, not center (300, 120)
            p.click()
            self.assertEqual(moves, [(130, 120)])
            self.assertEqual(events, [0x0002, 0x0004])

            moves.clear(); events.clear()
            p.frozen_until = 0.
            p.aim = (85, 120)  # just outside target: snap to center (300, 120), then restore
            p.click()
            self.assertEqual(moves, [(300, 120), (85, 120)])
        finally:
            pointer.user.SetCursorPos, pointer.user.mouse_event = orig_pos, orig_evt
