import os
import tempfile
import unittest

import numpy as np

import cameras
from cameras import Camera

WEBCAM = r"\\?\usb#vid_046d&pid_0825#7&1#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
WEBCAM_MF = r"\\?\USB#VID_046D&PID_0825#7&1#{e5323777-f976-4f5b-9b55-b94699c46e44}\global"
BOARD = r"\\?\usb#vid_07ca&pid_0570#8&2#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
BOARD_MF = r"\\?\usb#vid_07ca&pid_0570#8&2#{e5323777-f976-4f5b-9b55-b94699c46e44}\global"


class FakeCV2:
    """Cameras by (number, api): width of the picture, 0 for one that never sends any."""
    CAP_DSHOW, CAP_MSMF = 700, 1400

    def __init__(self, widths):
        self.widths, self.open, self.log = widths, set(), []

    def VideoCapture(self, number, api):
        return FakeCap(self, (number, api))


class FakeCap:
    def __init__(self, cv2, key):
        self.cv2, self.key = cv2, key
        cv2.log.append(key)
        self.works = key in cv2.widths and not cv2.open     # one program part at a time
        if self.works:
            cv2.open.add(key)

    def isOpened(self):
        return self.works

    def read(self):
        width = self.cv2.widths.get(self.key, 0) if self.works else 0
        return (True, np.zeros((4, width, 3), np.uint8)) if width else (False, None)

    def release(self):
        self.cv2.open.discard(self.key)
        self.works = False


def configure(cap):
    return cap.cv2.widths[cap.key] or 640, 480, 30


D, M = FakeCV2.CAP_DSHOW, FakeCV2.CAP_MSMF


class CamerasTest(unittest.TestCase):
    def test_numbers_are_matched_by_device_not_by_order(self):
        found = cameras.merge([(0, "OBS Virtual Camera", ""), (1, "C270", WEBCAM), (2, "Board", BOARD)],
                              [BOARD_MF, WEBCAM_MF])
        self.assertEqual([(c.name, c.dshow, c.msmf) for c in found],
                         [("OBS Virtual Camera", 0, None), ("C270", 1, 1), ("Board", 2, 0)])
        self.assertEqual(found[1].id, WEBCAM)

    def test_same_names_can_be_told_apart(self):
        found = cameras.merge([(0, "C270", WEBCAM), (1, "C270", BOARD), (3, "", "")], [])
        self.assertEqual([c.name for c in found], ["C270", "C270 (2)", "Camera 4"])
        self.assertEqual(len({c.id for c in found}), 3)

    def test_automatic_skips_virtual_cameras_unless_there_is_nothing_else(self):
        virtual, webcam = Camera("OBS", "OBS", 0, None), Camera(WEBCAM, "C270", 1, 0)
        self.assertEqual(cameras.to_try([virtual, webcam], ""), [webcam])
        self.assertEqual(cameras.to_try([virtual], ""), [virtual])
        self.assertEqual(cameras.to_try([], ""), [cameras.FIRST])

    def test_automatic_moves_on_when_a_camera_opens_without_a_picture(self):
        found = [Camera(WEBCAM, "C270", 0, 0), Camera(BOARD, "Board", 1, 1)]
        cv2 = FakeCV2({(0, D): 0, (0, M): 0, (1, D): 1280})
        camera, cap, backend, mode = cameras.open_chosen(cv2, "", configure, cameras=found)
        self.assertEqual((camera.name, backend, mode[0]), ("Board", "DSHOW", 1280))
        self.assertEqual(cv2.open, {(1, D)})

    def test_chosen_camera_is_never_swapped_for_another(self):
        found = [Camera(WEBCAM, "C270", 0, 0), Camera(BOARD, "Board", 1, 1)]
        cv2 = FakeCV2({(0, D): 1280, (1, D): 0, (1, M): 0})
        with self.assertRaises(cameras.CameraSilent):
            cameras.open_chosen(cv2, BOARD, configure, cameras=found)
        self.assertNotIn((0, D), cv2.log)
        self.assertEqual(cv2.open, set())
        with self.assertRaises(cameras.CameraMissing):
            cameras.open_chosen(cv2, "unplugged", configure, cameras=found)

    def test_media_foundation_helps_with_its_own_number(self):
        cam = Camera(WEBCAM, "C270", 2, 0)
        cv2 = FakeCV2({(2, D): 0, (0, M): 1280})      # DirectShow opens but stays silent
        self.assertEqual(cameras.open_camera(cv2, cam, configure)[1], "MSMF")
        cv2 = FakeCV2({(2, D): 640, (0, M): 1920})    # only a small picture
        self.assertEqual(cameras.open_camera(cv2, cam, configure)[1], "MSMF")
        cv2 = FakeCV2({(2, D): 640, (0, M): 0})       # no better there: back to DirectShow
        self.assertEqual(cameras.open_camera(cv2, cam, configure)[1], "DSHOW")
        self.assertEqual(cv2.open, {(2, D)})
        cv2 = FakeCV2({(2, D): 640, (0, M): 1920})
        self.assertEqual(cameras.open_camera(cv2, cam, configure, small_ok=True)[1], "DSHOW")

    def test_choice_is_saved(self):
        from shortcuts import DEFAULT_SETTINGS, load_settings, save_settings
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            save_settings({**DEFAULT_SETTINGS, "cam_id": WEBCAM, "cam_name": "C270"}, path)
            got = load_settings(path)
            self.assertEqual((got["cam_id"], got["cam_name"]), (WEBCAM, "C270"))
            save_settings({"cam_id": 3}, path)
            self.assertEqual(load_settings(path)["cam_id"], "")


if __name__ == "__main__":
    unittest.main()
