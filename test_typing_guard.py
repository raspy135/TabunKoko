import unittest
from shortcuts import Gestures
from typing_guard import RAWKEYBOARD, RI_KEY_BREAK, RI_KEY_E0, TypingGuard, _matches_raw_vk, _should_quiet


class TypingGuardTests(unittest.TestCase):
    def test_pause_window(self):
        guard = TypingGuard(pause=.5)
        self.assertFalse(guard.active(10))
        guard.pressed(10)
        self.assertTrue(guard.active(10.49))
        self.assertFalse(guard.active(10.5))

    def test_typing_cancels_a_swipe_in_progress(self):
        g = Gestures()
        frames = [(0, False), (14, False), (30, True), (45, False), (60, False)]
        events = [g.step("open", x, 0, 80, t/30, typing) for t, (x, typing) in enumerate(frames)]
        self.assertEqual(events, [None]*5)

    def test_hold_after_typing_needs_a_relaxed_hand(self):
        g = Gestures()
        # Fingers happen to be in the two-finger pose while typing stops.
        events = [g.step("two", 0, 0, 80, t/30, t < 10) for t in range(40)]
        self.assertNotIn("field", events)
        # Relax briefly, then hold two fingers: it fires once.
        events = [g.step("rest" if t < 45 else "two", 0, 0, 80, t/30) for t in range(40, 70)]
        self.assertEqual(events.count("field"), 1)

    def test_no_typing_keeps_existing_timing(self):
        g = Gestures()
        events = [g.step("two", 0, 0, 80, t/30, False) for t in range(30)]
        self.assertEqual(events.index("field"), 11)

    def test_matches_raw_vk_handles_lr_modifiers_and_regular_keys(self):
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x12, Flags=RI_KEY_E0), 0xA5))
        self.assertFalse(_matches_raw_vk(RAWKEYBOARD(VKey=0x12, Flags=0), 0xA5))
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x12, Flags=0), 0xA4))
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x11, Flags=RI_KEY_E0), 0xA3))
        self.assertFalse(_matches_raw_vk(RAWKEYBOARD(VKey=0x11, Flags=0), 0xA3))
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x10, MakeCode=0x36), 0xA1))
        self.assertFalse(_matches_raw_vk(RAWKEYBOARD(VKey=0x10, MakeCode=0x2A), 0xA1))
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x10, MakeCode=0x2A), 0xA0))
        self.assertTrue(_matches_raw_vk(RAWKEYBOARD(VKey=0x73), 0x73))
        self.assertFalse(_matches_raw_vk(RAWKEYBOARD(VKey=0x73), 0x74))

    def test_only_a_press_of_an_alt_or_win_hotkey_is_quieted(self):
        right_alt = RAWKEYBOARD(VKey=0x12, Flags=RI_KEY_E0)
        self.assertTrue(_should_quiet(right_alt, 0xA5))
        self.assertFalse(_should_quiet(RAWKEYBOARD(VKey=0x12, Flags=RI_KEY_E0 | RI_KEY_BREAK), 0xA5))
        self.assertFalse(_should_quiet(RAWKEYBOARD(VKey=0x12, Flags=0), 0xA5))      # the other Alt stays normal
        self.assertFalse(_should_quiet(RAWKEYBOARD(VKey=0x11, Flags=RI_KEY_E0), 0xA3))
        self.assertFalse(TypingGuard().quiet())


if __name__ == "__main__":
    unittest.main()
