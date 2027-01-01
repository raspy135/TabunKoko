import unittest
from unittest import mock

import action_menu
from action_menu import Action, same_size_moves


class ActionTests(unittest.TestCase):
    def test_each_tool_does_its_own_thing(self):
        with mock.patch.object(action_menu, "click") as click, mock.patch.object(action_menu, "move_window", return_value=False) as move:
            self.assertTrue(action_menu.run(Action("a", "right_click"), (1, 2)))
            click.assert_called_once_with((1, 2), "right")
            action_menu.run(Action("a", "double_click"), (1, 2))
            click.assert_called_with((1, 2), times=2)
            self.assertFalse(action_menu.run(Action("a", "place_window", (9, 8)), (1, 2), 77))
            move.assert_called_once_with(77, (9, 8))
            action_menu.run(Action("a", "format_disk"), (1, 2))
            self.assertEqual((click.call_count, move.call_count), (2, 1))


class SameSizeMoveTests(unittest.TestCase):
    AREA = (0, 0, 3840, 2088)

    def test_left_and_right_are_offered_in_the_middle(self):
        got = same_size_moves((1300, 100, 2500, 1500), self.AREA)       # 1200 wide
        self.assertEqual(got, {"left": 38, "right": 3840 - 38 - 1200})

    def test_only_real_moves_are_offered(self):
        self.assertEqual(set(same_size_moves((38, 0, 1238, 900), self.AREA)), {"middle", "right"})
        self.assertEqual(same_size_moves((0, 0, 3800, 900), self.AREA), {})     # fills the width
        self.assertEqual(set(same_size_moves((1000, 0, 4350, 900), self.AREA)), {"left", "right"})  # hardly any room


class CarryTests(unittest.TestCase):
    SCREEN = (0, 0, 3840, 2100)

    def test_window_stays_on_the_screen(self):
        fit = action_menu.fit
        self.assertEqual(fit((800, 600), (100, 50), self.SCREEN), (0, 0, 800, 600))
        self.assertEqual(fit((800, 600), (3800, 2090), self.SCREEN), (3040, 1500, 3840, 2100))
        self.assertEqual(fit((5000, 600), (1000, 1000), self.SCREEN)[0], 0)     # too wide: the left edge shows

    def test_carried_window_follows_the_eyes_until_an_arrow_key(self):
        c = action_menu.Carry("move", (1000, 1000), (800, 600), area=lambda p: self.SCREEN)
        c.look((1040, 1030))                    # eyes wander: it stays
        self.assertEqual(c.at, (1000, 1000))
        c.look((2000, 1200))
        self.assertEqual(c.box(), (1600, 900, 2400, 1500))
        c.look((-50, 1200))                     # past the edge
        c.nudge(1, 0)                           # moves at once from where it is shown
        self.assertEqual(c.box()[0], action_menu.STEP)
        c.look((3000, 300))
        self.assertEqual(c.box()[0], action_menu.STEP)
        c.look(None)

    def test_dropping_a_dragged_thing(self):
        c = action_menu.Carry("drag", (100, 100), (40, 20))
        c.look((900, 500))
        with mock.patch.object(action_menu, "drag") as drag:
            self.assertTrue(c.drop())
        drag.assert_called_once_with((100, 100), (900, 500))


class ScrollTests(unittest.TestCase):
    def test_up_and_down_turn_the_wheel(self):
        s = action_menu.Scroll((100, 100))
        self.assertEqual(s.step("UP", 10.), 120)
        self.assertEqual(s.step("DOWN", 10.05), -120)     # the other way is a new press

    def test_a_held_key_goes_in_smaller_steps(self):
        s = action_menu.Scroll((100, 100))
        self.assertEqual([s.step("DOWN", t) for t in (10., 10.5, 10.53, 10.56)], [-120, -120, -60, -60])

    def test_a_tap_after_holding_still_moves_a_whole_notch(self):
        for tag, total in (("UP", 120), ("DOWN", -240)):    # from half a notch down
            s = action_menu.Scroll((100, 100))
            units = [s.step("DOWN", 10.), s.step("DOWN", 10.03), s.step(tag, 11.)]
            self.assertEqual(units[:2], [-120, -60])
            self.assertEqual(units[1] + units[2], total)
            self.assertEqual(s.step("UP", 12.), 120)

    def test_each_press_keeps_it_going(self):
        s = action_menu.Scroll((100, 100), idle=7.)
        self.assertAlmostEqual(s.until - s.began, 7.)
        s.step("UP", s.began + 5.)
        self.assertAlmostEqual(s.until - s.began, 25.)

    def test_the_cursor_goes_there_once(self):
        with mock.patch.object(action_menu, "user") as user, mock.patch.object(action_menu, "release_modifiers") as release:
            s = action_menu.Scroll((100.4, 200.6))
            s.turn("DOWN", 10.)
            s.turn("DOWN", 11.)
        user.SetCursorPos.assert_called_once_with(100, 201)
        release.assert_called_once_with()
        self.assertEqual([c.args[3] for c in user.mouse_event.call_args_list], [-120, -120])


class ScrollModeTests(unittest.TestCase):
    """The part of the window that decides how long the arrow keys belong to scrolling."""
    def panel(self):
        import queue
        import types
        from shortcuts import Panel
        p = mock.MagicMock()
        p.hint_seq, p.hint_queue, p.hint_mode, p.action, p.scroll = 3, queue.Queue(), None, None, None
        p.mouse_down, p.guard = False, types.SimpleNamespace(last=None, last_vk=None)
        for name in ("open_scroll", "scroll_key", "poll_scroll", "close_hints"):
            setattr(p, name, types.MethodType(getattr(Panel, name), p))
        return p

    def setUp(self):
        for target in ("shortcuts.HotkeyCapture", "action_menu.user", "action_menu.release_modifiers"):
            patch = mock.patch(target)
            patch.start()
            self.addCleanup(patch.stop)

    def test_arrow_keys_do_not_end_it_but_typing_does(self):
        p = self.panel()
        p.open_scroll((100, 100), "DOWN")
        began = p.scroll["move"].began
        p.guard.last, p.guard.last_vk = began + 1, 0x28
        p.poll_scroll()
        self.assertIsNotNone(p.scroll)
        p.guard.last_vk = 0x41
        capture = p.scroll["capture"]
        p.poll_scroll()
        self.assertIsNone(p.scroll)
        capture.stop.assert_called_once_with()

    def test_a_click_ends_it(self):
        p = self.panel()
        p.open_scroll((100, 100), "UP")
        p.mouse_down = True
        p.poll_scroll()
        self.assertIsNone(p.scroll)

    def test_esc_ends_it(self):
        p = self.panel()
        p.open_scroll((100, 100), "UP")
        p.scroll_key("CANCEL", 1.)
        self.assertIsNone(p.scroll)

    def test_nothing_moves_before_an_arrow_key(self):
        p = self.panel()
        p.open_scroll((100, 100), idle=7.)
        action_menu.user.SetCursorPos.assert_not_called()
        p.scroll["move"].until = 0.
        p.poll_scroll()
        self.assertIsNone(p.scroll)
        p._park_cursor_after_click.assert_not_called()


class LookTests(unittest.TestCase):
    FRONT, BACK, HIDDEN = (1, (0, 0, 1000, 1000)), (2, (500, 200, 1600, 900)), (3, (100, 100, 400, 400))

    def look(self, x, y, layout=None, active=1):
        from focus_actions import choose_looked_at
        return choose_looked_at([self.FRONT, self.BACK, self.HIDDEN] if layout is None else layout, active, (x, y), 120)

    def test_the_window_in_sight_is_meant(self):
        self.assertEqual(self.look(1300, 500), 2)
        self.assertEqual(self.look(930, 500), 2)        # on the active one, but close to the other
        self.assertEqual(self.look(300, 300, active=2), 1)

    def test_the_active_window_never_counts(self):
        self.assertEqual(self.look(200, 200), 3)        # hidden right behind it
        self.assertEqual(self.look(700, 500), 2)
        self.assertNotEqual(self.look(50, 950), 1)

    def test_the_nearest_when_nothing_is_there(self):
        self.assertEqual(self.look(3000, 500), 2)
        self.assertIsNone(self.look(500, 500, [self.FRONT]))
        self.assertIsNone(self.look(500, 500, []))


class HiddenGestureTests(unittest.TestCase):
    def test_gestures_stay_hidden_unless_asked_for(self):
        import json
        import os
        import tempfile
        from shortcuts import load_settings, save_settings
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "s.json")
            self.assertFalse(load_settings(path)["gestures_ui"])
            with open(path, "w", encoding="utf-8") as out:
                json.dump({"gestures_ui": True}, out)
            cfg = load_settings(path)
            self.assertTrue(cfg["gestures_ui"])
            save_settings(cfg, path)
            self.assertTrue(load_settings(path)["gestures_ui"])


if __name__ == "__main__":
    unittest.main()
