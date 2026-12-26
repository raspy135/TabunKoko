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
