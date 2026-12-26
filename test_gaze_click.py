import unittest
import cv2
import numpy as np
from gaze_click import merge_candidates, visual_candidates


class GazeClickTests(unittest.TestCase):
    def test_visual_candidates_detects_bordered_and_colored_buttons(self):
        img = np.full((300, 400, 4), (32, 32, 32, 255), dtype=np.uint8)
        cv2.rectangle(img, (40, 50), (150, 90), (210, 210, 210, 255), 2)
        cv2.rectangle(img, (210, 140), (320, 182), (255, 140, 20, 255), -1)
        boxes = visual_candidates(img, (100, 200), scale=1.0)
        self.assertTrue(any(130 <= b[0] <= 150 and 240 <= b[1] <= 260 for b in boxes), boxes)
        self.assertTrue(any(300 <= b[0] <= 320 and 330 <= b[1] <= 350 for b in boxes), boxes)

    def test_visual_candidates_detects_plain_clickable_text_rows(self):
        # Simulate a dark-mode sidebar session list WITH a vertical sidebar border nearby.
        img = np.full((300, 360, 4), (28, 30, 34, 255), dtype=np.uint8)
        cv2.line(img, (248, 0), (248, 299), (68, 70, 76, 255), 1)
        rows_y = (60, 115, 170)
        for idx, y in enumerate(rows_y):
            cv2.putText(img, f"Session item {idx + 1}  now", (24, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 224, 230, 255), 1, cv2.LINE_AA)
        boxes = visual_candidates(img, (0, 0), scale=1.0)
        # Every plain text session row should be detected cleanly without fusing to the sidebar divider.
        for y in rows_y:
            hit = [b for b in boxes if b[1] <= y - 6 and b[3] >= y - 2 and b[2] - b[0] >= 70]
            self.assertTrue(hit, f"Missing text row near y={y}; got {boxes}")

    def test_invisible_hover_buttons_and_nested_row_buttons_are_deduplicated(self):
        from gaze_click import filter_invisible_uia
        # Flat dark screenshot with one visible icon at (40, 40) and empty pixels at (330, 90).
        img = np.full((220, 420, 4), (24, 26, 30, 255), dtype=np.uint8)
        cv2.circle(img, (50, 50), 8, (220, 220, 220, 255), 2)
        visible_icon = (36, 36, 64, 64)
        invisible_hover = (325, 86, 355, 114)
        filtered = filter_invisible_uia([visible_icon, invisible_hover], img, (0, 0), scale=1.0)
        self.assertEqual(filtered, [visible_icon])

        # A wide single-line session row absorbs nested tiny hover buttons inside it.
        row = (4, 80, 400, 122)
        nested_pin = (325, 86, 355, 114)
        nested_arch = (364, 86, 394, 114)
        merged = merge_candidates([row, nested_pin, nested_arch], [], (375, 100), scale=1.0)
        self.assertEqual(merged, [row])

    def test_merge_candidates_prioritizes_uia_and_ranks_nearest_gaze_first(self):
        uia = [(100, 100, 260, 132)]
        uia_text = [(108, 106, 220, 126), (100, 160, 240, 186)]  # 1st is inside uia row, 2nd is standalone text
        vis = [(102, 101, 258, 131), (100, 220, 240, 248)]       # 1st duplicates uia row, 2nd is new visual item
        merged = merge_candidates(uia, vis, (170, 172), uia_text_rects=uia_text)
        self.assertEqual(len(merged), 3)
        # Nearest to gaze (170, 172) is the standalone clickable text item (100, 160, 240, 186)
        self.assertEqual(merged[0], (100, 160, 240, 186))
        self.assertIn((100, 100, 260, 132), merged)
        self.assertIn((100, 220, 240, 248), merged)

    def test_visual_candidates_detects_outline_and_toolbar_icons_not_sentence_chars(self):
        # Light-mode sidebar + toolbar with thin outline icons (magnifier, bell, emoji)
        # alongside a text sentence whose individual letters must NOT be treated as icons.
        img = np.full((260, 420, 4), (250, 250, 252, 255), dtype=np.uint8)
        # Thin outline magnifier icon at (40, 50)
        cv2.circle(img, (38, 48), 8, (30, 30, 35, 255), 2, cv2.LINE_AA)
        cv2.line(img, (44, 54), (51, 61), (30, 30, 35, 255), 2, cv2.LINE_AA)
        # Multi-color icon (e.g. Gmail-like) at (40, 120)
        cv2.line(img, (28, 128), (28, 112), (40, 60, 220, 255), 2)
        cv2.line(img, (28, 112), (40, 122), (40, 60, 220, 255), 2)
        cv2.line(img, (40, 122), (52, 112), (40, 180, 60, 255), 2)
        cv2.line(img, (52, 112), (52, 128), (220, 110, 40, 255), 2)
        # Text sentence on the right
        cv2.putText(img, "This is a normal sentence", (120, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 35, 255), 1, cv2.LINE_AA)
        boxes = visual_candidates(img, (0, 0), scale=1.0)
        self.assertTrue(any(24 <= (b[0] + b[2]) / 2 <= 56 and 36 <= (b[1] + b[3]) / 2 <= 66 for b in boxes), boxes)
        self.assertTrue(any(24 <= (b[0] + b[2]) / 2 <= 56 and 106 <= (b[1] + b[3]) / 2 <= 134 for b in boxes), boxes)

    def test_merge_candidates_respects_limit(self):
        from gaze_click import KEYS
        rects = [(0, i * 40, 120, i * 40 + 28) for i in range(35)]
        merged = merge_candidates(rects, [], (60, 100))
        self.assertEqual(len(merged), len(KEYS))
        self.assertEqual(len(KEYS), 26)

    def test_hotkey_bindings_cover_shift_and_alt_modifiers(self):
        from gaze_click import HotkeyCapture, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT
        bindings = HotkeyCapture.bindings_for(["A", "S"])
        mods_for_a = {mod for tag, mod, _ in bindings if tag == "A"}
        self.assertEqual(mods_for_a, {
            MOD_NOREPEAT,
            MOD_NOREPEAT | MOD_SHIFT,
            MOD_NOREPEAT | MOD_ALT,
            MOD_NOREPEAT | MOD_CONTROL,
            MOD_NOREPEAT | MOD_SHIFT | MOD_ALT,
        })

    def test_omni_detector_loads_and_detects_ui_elements(self):
        from gaze_click import omni_detector
        det = omni_detector()
        if not det.available:
            self.skipTest("OmniParser ONNX weights not installed")
        img = np.full((320, 420, 4), (245, 246, 248, 255), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (160, 84), (220, 120, 30, 255), -1)
        cv2.putText(img, "Submit", (62, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (260, 62), 18, (40, 40, 45, 255), 2, cv2.LINE_AA)
        boxes = det.detect(img, (100, 200), scale=1.0)
        self.assertTrue(len(boxes) >= 1, "Expected OmniParser to detect button/icon")
        for b in boxes:
            self.assertEqual(len(b), 4)
            self.assertGreater(b[2], b[0])
            self.assertGreater(b[3], b[1])

    def test_aether_detector_finds_button_and_ignores_empty_screen(self):
        import cv2
        import numpy as np
        from gaze_click import AetherDetector
        det = AetherDetector(use_gpu=False)
        if not det.available:
            self.skipTest("AetherUI ONNX weights not installed")
        img = np.full((600, 800, 4), 245, dtype=np.uint8)
        self.assertEqual(det.detect(img, (0, 0), 1.0, conf=.5), [])
        cv2.rectangle(img, (300, 250), (480, 300), (200, 90, 20, 255), -1)
        cv2.putText(img, "Submit", (335, 284), cv2.FONT_HERSHEY_SIMPLEX, 1., (255, 255, 255, 255), 2)
        boxes = det.detect(img, (1000, 500), 1.0)   # origin is added back
        self.assertTrue(any(1300 <= (b[0] + b[2]) / 2 <= 1480 and 750 <= (b[1] + b[3]) / 2 <= 800 for b in boxes), boxes)

    def test_backup_rects_yield_to_detector_but_keep_thumbnails_clickable(self):
        button, icon_in_button = (100, 100, 260, 140), (110, 108, 134, 132)
        thumb, cat_ear, far = (300, 100, 660, 300), (400, 150, 430, 180), (800, 100, 860, 130)
        merged = merge_candidates([], [button, thumb], (420, 160), scale=1.0,
                                  backup_rects=[icon_in_button, cat_ear, far])
        self.assertNotIn(icon_in_button, merged)
        self.assertEqual(set(merged), {button, thumb, cat_ear, far})

    def test_find_candidates_does_not_block_when_uia_hangs(self):
        import time
        from unittest.mock import patch
        import gaze_click

        def slow_uia(*_args, **_kwargs):
            time.sleep(1.5)
            return [(10, 10, 90, 40)], []

        img = np.full((240, 240, 4), (245, 246, 248, 255), dtype=np.uint8)
        img[90:130, 60:180, :3] = (230, 110, 20)

        class FakeMSS:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def grab(self, _): return img

        gaze_click.ui_detector().warmup()  # as the app does at startup; exclude one-time DirectML session cold init
        t0 = time.monotonic()
        with patch.object(gaze_click, "_uia_candidates", side_effect=slow_uia), \
             patch("mss.MSS", FakeMSS):
            rects = gaze_click.find_candidates((120, 110), uia_timeout=0.12)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.7)
        self.assertTrue(len(rects) >= 1)

    def test_grab_spot_is_free_and_near_the_gaze(self):
        from gaze_click import pick_grab_spot
        row = [(x, 16) for x in range(0, 600, 12)]
        x0, y0, x1, y1 = pick_grab_spot([row], [], (300, 200), 1.)
        self.assertEqual(((x0 + x1) / 2, (y0 + y1) / 2), (300, 16))
        spot = pick_grab_spot([row], [(200, 0, 400, 30)], (310, 200), 1.)   # a button is there: beside it
        self.assertGreater(spot[0], 400)
        self.assertIsNone(pick_grab_spot([row], [(0, 0, 600, 30)], (300, 200), 1.))
        self.assertIsNone(pick_grab_spot([[(0, 16), (24, 16)], []], [], (0, 0), 1.))    # gaps between: too narrow
        self.assertEqual(pick_grab_spot([[], row], [], (300, 200), 1.)[1], 10)          # the second row helps

    def test_park_cursor_helpers(self):
        from shortcuts import park_cursor_pos, should_park_cursor
        self.assertEqual(park_cursor_pos(3840, 2160), (3839, 1080))
        self.assertTrue(should_park_cursor((500, 400), (504, 398)))
        self.assertFalse(should_park_cursor((620, 400), (500, 400)))
        self.assertFalse(should_park_cursor(None, (500, 400)))

    def test_models_never_use_the_gpu_at_the_same_time(self):
        import threading
        import time
        import gaze
        import gaze_click
        busy, overlaps = [], []

        class Session:
            def run(self, *_):
                if busy:
                    overlaps.append(1)
                busy.append(1)
                time.sleep(.004)
                busy.pop()

        look = gaze.UniGazeNet(model_path="missing", use_gpu=False)
        find = gaze_click.AetherDetector(model_path="missing", use_gpu=False)
        look.sess = find.session = Session()
        find.input_name = "images"
        self.assertIs(look.lock, find.lock)
        threads = [threading.Thread(target=lambda f=f: [f() for _ in range(12)]) for f in (look.warmup, find.warmup)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(overlaps, [])

    def test_face_missing_waits_for_blinks_but_not_forever(self):
        from shortcuts import face_missing
        self.assertFalse(face_missing(0., 0))          # hotkey not pressed
        self.assertFalse(face_missing(.5, 30))         # too early, may be a blink
        self.assertFalse(face_missing(1.2, 3))         # face seen in most frames
        self.assertTrue(face_missing(.9, 27))
        self.assertTrue(face_missing(1.9, 0))          # camera sends no frames

    def test_notice_texts_exist_in_both_languages(self):
        from i18n import STRINGS
        for lang in ("en", "ja"):
            for key in ("no_face", "no_face_tip", "no_camera", "no_camera_tip", "msg_cal_toast", "cal_learns"):
                self.assertTrue(STRINGS[lang][key])

    def test_merge_candidates_prioritizes_active_window_over_background(self):
        active_rect = (500, 0, 1500, 1000)
        bg_btn = (420, 300, 480, 340)       # 50px left of gaze, but in background window
        fg_far_btn = (520, 520, 580, 560)   # 210px below gaze, inside active window
        merged = merge_candidates([], [bg_btn, fg_far_btn], (530, 320), limit=1, scale=1.0,
                                  prefer_rect=active_rect)
        self.assertEqual(merged, [fg_far_btn])

    def test_tighten_uia_rects_moves_badge_onto_visible_pill_and_preserves_full_rows(self):
        from gaze_click import tighten_uia_rects
        # White 400x200 crop with:
        # 1) Full-width 360px sidebar link whose icon+label ("Chat") only spans x=20..140
        # 2) Full-width 360px row with title on left (x=20..120) and timestamp on right (x=340..370)
        img = np.full((200, 400, 4), 255, dtype=np.uint8)
        img[30:55, 25:140, :3] = 30        # "Chat" icon + label on left
        img[120:145, 25:130, :3] = 30      # left title
        img[120:145, 340:370, :3] = 90     # right timestamp

        pill_row = (10, 20, 370, 65)
        full_row = (10, 110, 370, 155)
        tight = tighten_uia_rects([pill_row, full_row], img, (0, 0), scale=1.0)
        # Pill row trims empty right whitespace so click lands squarely on "Chat" (cx ~ 82)
        self.assertLess(tight[0][2], 165)
        cx = (tight[0][0] + tight[0][2]) / 2.0
        self.assertTrue(50 <= cx <= 115, f"expected center on visible pill, got {cx}")
        # Full row spanning left title + right timestamp stays full width
        self.assertEqual(tight[1], full_row)


if __name__ == "__main__":
    unittest.main()
