"""Where the settings and the calibration are kept, so that an update never loses them.

A copy from the release ZIP keeps them in %LOCALAPPDATA%\\TabunKoko, whatever folder it runs
from. Up to v0.1.2 they were in the app's own folder: the first start copies them from there.
A checkout of the source keeps them next to the code.
"""
import glob
import os
import shutil

APP = os.path.dirname(os.path.abspath(__file__))
NAMES = ("gaze_unigaze*.json", "ignore_zones.json", "settings.json")


def data_folder(app=APP, env=os.environ):
    local = env.get("LOCALAPPDATA")
    if local and os.path.isfile(os.path.join(app, "python", "python311._pth")):
        return os.path.join(local, "TabunKoko")
    return app


FOLDER = data_folder()


def files_in(folder):
    return [path for name in NAMES for path in glob.glob(os.path.join(glob.escape(folder), name))
            if os.path.isfile(path)]


def _subfolders(folder):
    try:
        with os.scandir(folder) as entries:
            return [e.path for e in entries if e.is_dir()]
    except OSError:
        return []


def old_copies(app=APP, env=os.environ):
    """Folders of TabunKoko with saved files: this one, those near it and in the usual places."""
    parent = os.path.dirname(app)
    near = [parent, os.path.dirname(parent)]
    for home in (env.get("USERPROFILE"), env.get("OneDrive")):
        if home:
            near += [os.path.join(home, name) for name in ("Downloads", "Desktop", "Documents")]
    folders = [app, *near]
    for base in dict.fromkeys(near):
        for sub in _subfolders(base):
            folders += [sub, os.path.join(sub, "TabunKoko")]   # Explorer extracts into a folder of its own
    return [f for f in dict.fromkeys(os.path.normpath(f) for f in folders)
            if os.path.isfile(os.path.join(f, "shortcuts.py")) and os.path.isfile(os.path.join(f, "gaze.py"))
            and files_in(f)]


def _worth(folder):
    """A calibrated copy first, then the one used last."""
    files = files_in(folder)
    calibrated = any(os.path.basename(p).startswith("gaze_") and not p.endswith("_drift.json") for p in files)
    return calibrated, max(os.path.getmtime(p) for p in files)


def bring_over(folder=FOLDER, app=APP, env=os.environ):
    """Copy the files of the older version on the first start. Returns the folder they came from."""
    if os.path.normcase(folder) == os.path.normcase(app):
        return None
    try:
        os.makedirs(folder, exist_ok=True)
        if files_in(folder):
            return None
        found = old_copies(app, env)
        if not found:
            return None
        source = max(found, key=_worth)
        parts = []
        for path in files_in(source):
            target = os.path.join(folder, os.path.basename(path))
            shutil.copy2(path, target + ".part")
            parts.append(target)
        for target in parts:    # only once everything is here
            os.replace(target + ".part", target)
        return source
    except OSError:
        return None     # the app still starts, with nothing saved yet
