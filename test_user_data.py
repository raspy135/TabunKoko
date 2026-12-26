import os
import tempfile
import unittest

import user_data


class UserDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.env = {"LOCALAPPDATA": self.path("local"), "USERPROFILE": self.path("home")}
        self.data = self.path("local", "TabunKoko")

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def write(self, path, text="{}", age=0):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            out.write(text)
        stamp = 1_700_000_000 - age
        os.utime(path, (stamp, stamp))

    def copy_of_app(self, folder, **saved):
        for name in ("shortcuts.py", "gaze.py", os.path.join("python", "python311._pth")):
            self.write(os.path.join(folder, name), "")
        for name, (text, age) in saved.items():
            self.write(os.path.join(folder, name + ".json"), text, age)
        return folder

    def bring(self, app):
        return user_data.bring_over(user_data.data_folder(app, self.env), app, self.env)

    def saved(self):
        out = {}
        for path in user_data.files_in(self.data):
            with open(path, encoding="utf-8") as src:
                out[os.path.basename(path)] = src.read()
        return out

    def test_source_checkout_keeps_its_own_folder(self):
        app = self.path("src")
        self.write(os.path.join(app, "settings.json"))
        self.assertEqual(user_data.data_folder(app, self.env), app)
        self.assertIsNone(self.bring(app))
        self.assertFalse(os.path.exists(self.path("local")))

    def test_every_file_comes_from_the_folder_explorer_made_beside_this_one(self):
        old = self.copy_of_app(self.path("dl [1]", "TabunKoko-win64", "TabunKoko"), gaze_unigaze=("a", 0),
                               gaze_unigaze_screen2=("b", 0), gaze_unigaze_drift=("c", 0), settings=("d", 0),
                               ignore_zones=("e", 0), other=("x", 0))
        new = self.copy_of_app(self.path("dl [1]", "TabunKoko-win64 (1)", "TabunKoko"))
        self.assertEqual(self.bring(new), old)
        self.assertEqual(self.saved(), {"gaze_unigaze.json": "a", "gaze_unigaze_screen2.json": "b",
                                        "gaze_unigaze_drift.json": "c", "settings.json": "d", "ignore_zones.json": "e"})
        self.assertTrue(os.path.isfile(os.path.join(old, "settings.json")))     # the old copy still works
        self.assertEqual(len(os.listdir(self.data)), 5)

    def test_extracted_over_the_old_copy(self):
        app = self.copy_of_app(self.path("a", "TabunKoko"), gaze_unigaze=("mine", 0))
        self.assertEqual(self.bring(app), app)
        self.assertEqual(self.saved(), {"gaze_unigaze.json": "mine"})

    def test_found_in_downloads_from_elsewhere(self):
        old = self.copy_of_app(self.path("home", "Downloads", "TabunKoko"), settings=("s", 0))
        self.assertEqual(self.bring(self.copy_of_app(self.path("x", "y", "z", "TabunKoko"))), old)

    def test_calibrated_copy_wins_then_the_latest(self):
        self.copy_of_app(self.path("p", "one"), gaze_unigaze=("old", 500))
        best = self.copy_of_app(self.path("p", "two"), gaze_unigaze=("new", 100))
        self.copy_of_app(self.path("p", "three"), settings=("never calibrated", 0), gaze_unigaze_drift=("d", 0))
        self.assertEqual(self.bring(self.copy_of_app(self.path("p", "four"))), best)

    def test_saved_files_are_never_overwritten(self):
        self.write(os.path.join(self.data, "settings.json"), "current")
        self.copy_of_app(self.path("p", "one"), gaze_unigaze=("old", 0), settings=("old", 0))
        self.assertIsNone(self.bring(self.copy_of_app(self.path("p", "two"))))
        self.assertEqual(self.saved(), {"settings.json": "current"})

    def test_other_folders_are_not_touched_and_a_first_install_starts_clean(self):
        self.write(self.path("p", "someapp", "settings.json"), "not ours")
        self.assertIsNone(self.bring(self.copy_of_app(self.path("p", "TabunKoko"))))
        self.assertEqual(self.saved(), {})
        self.assertTrue(os.path.isdir(self.data))   # ready for the first save


if __name__ == "__main__":
    unittest.main()
