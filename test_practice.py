import re
import unittest
from unittest import mock

import practice
from i18n import STRINGS
from practice import ROUNDS, Practice, button_boxes, touches


def stage(step="click", screen=(0, 0, 1920, 1080)):
    """A practice without its window."""
    p = Practice.__new__(Practice)
    p.t, p.key, p.screen, p.scale = (lambda _key, **fmt: _key), "Right Alt", screen, 1.
    p.step, p.round, p.misses, p.next_at, p.wanted, p.order, p.ended = step, 0, 0, None, None, [], False
    p.size = screen[2] - screen[0], screen[3] - screen[1]
    p.by_hint, p.scrolling = mock.Mock(return_value=True), mock.Mock(return_value=False)
    p.canvas, p.text, p.clear, p.on_end, p.win = (mock.MagicMock() for _ in range(5))
    p.canvas.bbox.return_value = None
    p.boxes = button_boxes(0, screen, 1.)
    p.note, p.say, p.go, p.draw_button = mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()
    return p


def at(box):
    return mock.Mock(x=(box[0] + box[2]) / 2, y=(box[1] + box[3]) / 2)


class ButtonTests(unittest.TestCase):
    def test_buttons_fit_and_stay_apart(self):
        for screen, scale in (((0, 0, 1920, 1080), 1.), ((0, 0, 3840, 2160), 2.), ((-1366, 0, 0, 768), 1.)):
            for number in range(len(ROUNDS)):
                boxes = button_boxes(number, screen, scale)
                for i, a in enumerate(boxes):
                    self.assertTrue(0 <= a[0] and a[2] <= screen[2] - screen[0] and a[3] <= screen[3] - screen[1])
                    self.assertFalse(any(touches(a, b) for b in boxes[i + 1:]), (screen, number))


class ClickTests(unittest.TestCase):
    def test_a_letter_on_the_button_counts(self):
        p = stage()
        p.click(at(p.boxes[0]))
        self.assertIsNotNone(p.next_at)
        p.poll(p.next_at)
        p.go.assert_called_once_with("click")      # the smaller buttons
        self.assertEqual(p.round, 1)

    def test_the_mouse_or_another_button_does_not(self):
        p = stage()
        p.click(at(p.boxes[1]))
        p.by_hint.return_value = False
        p.click(at(p.boxes[0]))
        self.assertIsNone(p.next_at)
        self.assertEqual([c.args[0] for c in p.note.call_args_list], ["pr_wrong", "pr_by_mouse"])

    def test_letters_beside_the_button_twice_suggest_calibrating(self):
        p = stage(screen=(1920, 0, 3840, 1080))     # a second monitor: hints count from the desktop corner
        on_it = tuple(v + 1920 * (i % 2 == 0) for i, v in enumerate(p.boxes[0]))
        p.hints([on_it])
        p.note.assert_not_called()
        p.hints([])
        p.hints([p.boxes[0]])
        self.assertEqual([c.args[0] for c in p.note.call_args_list], ["pr_click_again", "pr_far"])


class SwitchTests(unittest.TestCase):
    def test_there_and_back(self):
        p = stage("switch")
        p.order = [1, 2]
        rects = {1: (0, 0, 800, 800), 2: (600, 100, 1400, 900)}
        with mock.patch.object(practice, "user") as user, mock.patch.object(practice, "frame", rects.get):
            user.GetForegroundWindow.return_value = 1
            self.assertEqual(p.look((1100, 500), 1.), 2)
            p.poll(1.)
            self.assertEqual(p.round, 0)        # not yet in front
            user.GetForegroundWindow.return_value = 2
            p.poll(2.)
            self.assertEqual((p.round, p.order, p.next_at), (1, [2, 1], None))
            self.assertEqual(p.look((100, 400), 1.), 1)
            user.GetForegroundWindow.return_value = 1
            p.poll(3.)
        self.assertIsNotNone(p.next_at)

    def test_a_mouse_click_on_the_window_does_not_count(self):
        p = stage("switch")
        p.order = [1, 2]
        with mock.patch.object(practice, "user") as user:
            user.GetForegroundWindow.return_value = 2
            p.poll(1.)
        self.assertEqual(p.round, 0)

    def test_other_steps_do_not_switch(self):
        self.assertIsNone(stage("click").look((1, 1), 1.))


class ScrollTests(unittest.TestCase):
    def test_only_the_arrow_keys_count(self):
        p = stage("scroll")
        p.text.dlineinfo.return_value = (0, 0, 1, 1, 1)
        p.poll(1.)
        self.assertIsNone(p.next_at)
        p.scrolling.return_value = True
        p.text.dlineinfo.return_value = None
        p.poll(1.)
        self.assertIsNone(p.next_at)
        p.text.dlineinfo.return_value = (0, 0, 1, 1, 1)
        p.poll(1.)
        p.poll(p.next_at)
        p.go.assert_called_once_with("done")


class EndTests(unittest.TestCase):
    def test_it_ends_once(self):
        p = stage()
        p.end()
        p.end()
        p.on_end.assert_called_once_with()

    def test_skipping_goes_to_the_next_step(self):
        p = stage()
        p.advance()
        p.go.assert_called_once_with("switch")


class TextTests(unittest.TestCase):
    def test_every_text_exists_in_both_languages(self):
        source = open(practice.__file__, encoding="utf-8").read()
        keys = set(re.findall(r'"(pr_\w+)"', source)) | {"btn_practice", "pr_needs_cal", "pr_needs_hints", "pr_ended"}
        for lang in ("en", "ja"):
            self.assertEqual({k for k in keys if k not in STRINGS[lang]}, set())


if __name__ == "__main__":
    unittest.main()
