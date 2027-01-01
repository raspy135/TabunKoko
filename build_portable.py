"""Build a self-contained portable Windows x64 ZIP (no Python install required).

Packages TabunKoko source files, runtime Python 3.11 + Tk, minimal site-packages
(excluding unused jax/scipy/sympy/pip bloat), DirectML ONNX Runtime, MediaPipe,
and pre-converted local models into `dist/TabunKoko-win64.zip`.
"""
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.join(ROOT, "dist")
STAGE = os.path.join(DIST, "TabunKoko")
ZIP_PATH = os.path.join(DIST, "TabunKoko-win64.zip")

APP_FILES = (
    "TabunKoko.vbs",
    "Start.cmd",
    "README.md",
    "assets/header.svg",
    "requirements.txt",
    "shortcuts.py",
    "engine.py",
    "action_menu.py",
    "assist.py",
    "cameras.py",
    "gaze.py",
    "gaze_click.py",
    "gaze_check.py",
    "focus_actions.py",
    "overlay.py",
    "pointer.py",
    "practice.py",
    "screens.py",
    "switcher.py",
    "typing_guard.py",
    "ui_widgets.py",
    "user_data.py",
    "i18n.py",
    "diag_log.py",
    "mp_loader.py",
)

# Exact runtime packages (keeps MediaPipe, OpenCV, DirectML ORT, Pillow, MSS, Comtypes)
KEEP_PACKAGES = (
    "PIL",
    "_cffi_backend.cp311-win_amd64.pyd",
    "_sounddevice.py",
    "_sounddevice_data",
    "absl",
    "attr",
    "attrs",
    "cffi",
    "comtypes",
    "contourpy",
    "cv2",
    "cycler",
    "dateutil",
    "flatbuffers",
    "fontTools",
    "google",
    "kiwisolver",
    "matplotlib",
    "mediapipe",
    "mpl_toolkits",
    "mss",
    "numpy",
    "numpy.libs",
    "onnxruntime",
    "packaging",
    "pycparser",
    "pyparsing",
    "sounddevice.py",
    "tzdata",
)

# Distributions whose name differs from the folder they install
DIST_INFO_ALIASES = ("protobuf", "opencv", "python_dateutil")

# The ZIP is public: OmniParser (AGPL) stays out, it only serves local comparisons.
MODELS = ("unigaze_b16_joint_fp16.onnx", "aether-v6-nano.onnx")
LICENSES = ("THIRD_PARTY_NOTICES.md", "UniGaze-LICENSE.txt", "AetherUI-LICENSE.txt")

SKIP_PY_LIB_DIRS = {"test", "tests", "idlelib", "ensurepip", "turtledemo", "venv", "lib2to3", "__pycache__"}


def _ignore_pycache(directory, names):
    out = [n for n in names if n == "__pycache__" or n.endswith(".pyc")]
    if os.path.basename(directory).lower() == "lib" and os.path.basename(os.path.dirname(directory)).lower() == "pythoncore-3.11-64":
        out.extend(n for n in names if n in SKIP_PY_LIB_DIRS or n == "site-packages")
    return out


def build():
    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE, exist_ok=True)

    # 0. Never publish without a model or its licence
    for folder, names in (("models", MODELS), ("licenses", LICENSES)):
        for name in names:
            if not os.path.isfile(os.path.join(ROOT, folder, name)):
                raise SystemExit(f"Missing {folder}/{name}")

    # 1. App files
    for f in APP_FILES:
        src = os.path.join(ROOT, f)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(STAGE, f)), exist_ok=True)
            shutil.copy2(src, os.path.join(STAGE, f))

    # 2. Models and their licences
    for folder, names in (("models", MODELS), ("licenses", LICENSES)):
        os.makedirs(os.path.join(STAGE, folder), exist_ok=True)
        for name in names:
            shutil.copy2(os.path.join(ROOT, folder, name), os.path.join(STAGE, folder, name))

    # 3. Portable Python 3.11 runtime (copied from sys.base_prefix)
    base_py = sys.base_prefix
    py_dst = os.path.join(STAGE, "python")
    os.makedirs(py_dst, exist_ok=True)
    for fname in ("python.exe", "pythonw.exe", "python3.dll", "python311.dll",
                  "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        p = os.path.join(base_py, fname)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(py_dst, fname))
    for dname in ("DLLs", "Lib", "tcl"):
        src_d = os.path.join(base_py, dname)
        if os.path.isdir(src_d):
            shutil.copytree(src_d, os.path.join(py_dst, dname), ignore=_ignore_pycache)

    # 4. Minimal site-packages from current .venv
    venv_sp = os.path.join(sys.prefix, "Lib", "site-packages")
    dst_sp = os.path.join(py_dst, "Lib", "site-packages")
    os.makedirs(dst_sp, exist_ok=True)
    for item in KEEP_PACKAGES:
        src = os.path.join(venv_sp, item)
        dst = os.path.join(dst_sp, item)
        if os.path.isdir(src):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif os.path.isfile(src):
            shutil.copy2(src, dst)

    # Copy matching dist-info metadata only for kept packages (needed by importlib.metadata if queried)
    keep_lower = {k.split(".")[0].lower() for k in KEEP_PACKAGES + DIST_INFO_ALIASES}
    packages = []
    for name in os.listdir(venv_sp):
        if name.endswith(".dist-info"):
            stem = name.split("-")[0].lower().replace("_", "")
            if any(stem.startswith(k.replace("_", "")) for k in keep_lower):
                shutil.copytree(os.path.join(venv_sp, name), os.path.join(dst_sp, name),
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                packages.append(name[:-len(".dist-info")])
    notices = os.path.join(STAGE, "licenses", "THIRD_PARTY_NOTICES.md")
    with open(notices, encoding="utf-8") as f:
        text = f.read()
    listing = "\n".join("- {} {}".format(*p.rsplit("-", 1)) for p in sorted(packages, key=str.lower))
    with open(notices, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("<!-- packages -->", listing))

    # 5. Fully isolated portable path config (ignores host Python / Registry / user-site)
    with open(os.path.join(py_dst, "python311._pth"), "w", encoding="utf-8") as f:
        f.write(".\nDLLs\nLib\nLib\\site-packages\n..\n")

    # Report staged uncompressed size
    total = sum(os.path.getsize(os.path.join(r, fn))
                for r, _, fns in os.walk(STAGE) for fn in fns)
    print(f"Staged {STAGE}: {total / (1024 * 1024):.1f} MB uncompressed")


def make_zip():
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for r, _, fns in os.walk(STAGE):
            for fn in fns:
                full = os.path.join(r, fn)
                arc = os.path.relpath(full, DIST)
                zf.write(full, arc)
    print(f"Created {ZIP_PATH}: {os.path.getsize(ZIP_PATH) / (1024 * 1024):.1f} MB")


if __name__ == "__main__":
    build()
    if "--zip" in sys.argv:
        make_zip()
