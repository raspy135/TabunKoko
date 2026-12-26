"""Webcam gaze estimate powered by UniGaze (ViT-B/16, ONNX) with a per-user
calibration that maps the 3D gaze ray to the screen, and a drift correction that
keeps learning from where the user clicks.

Falls back to MediaPipe iris/head geometry if the model is unavailable.
The calibration stores only numbers (model weights), never images.
"""
import json
import math
import os
import threading
import time
import numpy as np

import user_data

ROOT = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(user_data.FOLDER, "gaze_unigaze.json")
DRIFT_STORE = os.path.join(user_data.FOLDER, "gaze_unigaze_drift.json")

VERSION = 7  # UniGaze (12-d ray); older calibrations are ignored

# Exact 6-point 3D face model from ut-vision/UniGaze (face_model.txt rows [20, 23, 26, 29, 15, 19]):
# image-left outer eye, inner eye, image-right inner eye, outer eye, left nostril, right nostril (mm).
UNIGAZE_FACE_MODEL_6 = np.array([
    [-46.50949860, -38.32709503, 36.41600418],
    [-17.76072121, -32.58519745, 29.07615662],
    [ 18.04391098, -30.95682335, 29.06296730],
    [ 44.73758698, -34.10787201, 36.73243713],
    [-10.61166477,  12.95834923, 21.62276459],
    [ 11.28962994,  13.86424446, 21.83790016],
], dtype=np.float64)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _find_unigaze_model():
    for name in ("unigaze_b16_joint_fp16.onnx", "unigaze_b16_joint.onnx", "unigaze_l16_joint.onnx"):
        cand = os.path.join(ROOT, "models", name)
        if os.path.isfile(cand):
            return cand
    return None


_DISCRETE_GPU = None


def has_discrete_gpu(min_vram_mb=2048):
    """Fast (<3 ms) read-only DXGI check for a dedicated GPU (>= 2 GB VRAM).

    Integrated GPUs (e.g. Intel Iris Xe / UHD 128 MB) share a low-wattage power
    budget and the Windows DWM compositor queue, so they get lighter camera and
    hand-tracking defaults. UniGaze itself runs on them through DirectML.
    """
    global _DISCRETE_GPU
    if _DISCRETE_GPU is not None:
        return _DISCRETE_GPU
    try:
        import ctypes
        from ctypes import wintypes as w
        from comtypes import GUID, IUnknown, COMMETHOD, HRESULT

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", w.DWORD), ("HighPart", w.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", w.UINT), ("DeviceId", w.UINT),
                ("SubSysId", w.UINT), ("Revision", w.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID), ("Flags", w.UINT),
            ]

        class IDXGIAdapter1(IUnknown):
            _iid_ = GUID("{29038f61-3839-4626-91fd-086879011a05}")
            _methods_ = [
                COMMETHOD([], HRESULT, "SetPrivateData"),
                COMMETHOD([], HRESULT, "SetPrivateDataInterface"),
                COMMETHOD([], HRESULT, "GetPrivateData"),
                COMMETHOD([], HRESULT, "GetParent"),
                COMMETHOD([], HRESULT, "EnumOutputs"),
                COMMETHOD([], HRESULT, "GetDesc"),
                COMMETHOD([], HRESULT, "CheckInterfaceSupport"),
                COMMETHOD([], HRESULT, "GetDesc1",
                          (["out"], ctypes.POINTER(DXGI_ADAPTER_DESC1), "pDesc")),
            ]

        class IDXGIFactory1(IUnknown):
            _iid_ = GUID("{770aae78-f26f-4dba-a829-253c83d1b387}")
            _methods_ = [
                COMMETHOD([], HRESULT, "SetPrivateData"),
                COMMETHOD([], HRESULT, "SetPrivateDataInterface"),
                COMMETHOD([], HRESULT, "GetPrivateData"),
                COMMETHOD([], HRESULT, "GetParent"),
                COMMETHOD([], HRESULT, "EnumAdapters"),
                COMMETHOD([], HRESULT, "MakeWindowAssociation"),
                COMMETHOD([], HRESULT, "GetWindowAssociation"),
                COMMETHOD([], HRESULT, "CreateSwapChain"),
                COMMETHOD([], HRESULT, "CreateSoftwareAdapter"),
                COMMETHOD([], HRESULT, "EnumAdapters1",
                          (["in"], w.UINT, "Adapter"),
                          (["out"], ctypes.POINTER(ctypes.POINTER(IDXGIAdapter1)), "ppAdapter")),
            ]

        fac = ctypes.POINTER(IDXGIFactory1)()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(IDXGIFactory1._iid_), ctypes.byref(fac)) != 0:
            _DISCRETE_GPU = False
            return False
        max_mb = 0.0
        idx = 0
        while True:
            try:
                ad = fac.EnumAdapters1(idx)
            except Exception:
                break
            desc = ad.GetDesc1()
            if not (desc.Flags & 2):  # ignore software WARP adapter
                max_mb = max(max_mb, desc.DedicatedVideoMemory / (1024.0 * 1024.0))
            idx += 1
        _DISCRETE_GPU = max_mb >= float(min_vram_mb)
    except Exception:
        _DISCRETE_GPU = False
    return _DISCRETE_GPU


# Every model shares this lock, for loading and for running. Two DirectML sessions
# used at the same time from different threads crash inside the GPU driver.
GPU_LOCK = threading.RLock()


def ort_providers(use_gpu=True):
    """Return ordered ONNX Runtime execution providers (GPU first when enabled)."""
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]
    if use_gpu:
        picked = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                  if p in avail]
        if picked:
            return picked
    return ["CPUExecutionProvider"]


def make_ort_session(model_path, use_gpu=True, cpu_threads=4):
    """Create an ONNX Runtime session configured cleanly for DirectML/CUDA or CPU."""
    import onnxruntime as ort
    providers = ort_providers(use_gpu=use_gpu)
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(int(cpu_threads), os.cpu_count() or 4))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "DmlExecutionProvider" in providers:
        # DirectML requires sequential execution and disabled memory pattern for stability.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    with GPU_LOCK:
        return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)

# A generic face (mm, image axes: x right, y down) for geometric fallback.
FACE_POINTS = {1: (0., 0., 0.), 152: (0., 330., -65.), 33: (-225., -170., -135.),
               263: (225., -170., -135.), 61: (-150., 150., -125.), 291: (150., 150., -125.)}


class _OneEuro:
    """Lightweight vector One-Euro filter that steadies the face landmarks."""

    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x = None
        self.dx = None
        self.t = None

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def step(self, value, now):
        v = np.asarray(value, dtype=np.float64)
        if self.x is None or self.t is None or now - self.t > 0.35 or now <= self.t:
            self.x = v.copy()
            self.dx = np.zeros_like(v)
            self.t = now
            return self.x
        dt = now - self.t
        self.t = now
        a_d = self._alpha(self.d_cutoff, dt)
        dx_raw = (v - self.x) / dt
        self.dx = self.dx + a_d * (dx_raw - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        a = 1.0 / (1.0 + tau / dt)
        self.x = self.x + a * (v - self.x)
        return self.x


class UniGazeNet:
    """Local UniGaze ViT-B/16 ONNX gaze estimator with ETH-XGaze perspective normalization.

    Expects an UNMIRRORED RGB image and matching MediaPipe FaceMesh landmarks.
    Outputs a 12-d physically-grounded 3D gaze-ray + head-pose feature vector:
    [x_hit, y_hit, tan_x, tan_y, pitch_n, yaw_n, px, py, pz, h_yaw, h_pitch, h_roll].
    """

    def __init__(self, model_path=None, use_gpu=True):
        self.sess = None
        self.input_name = "image"
        self.model_path = model_path or _find_unigaze_model()
        self.use_gpu = bool(use_gpu)
        self.provider = "CPUExecutionProvider"
        self.lock = GPU_LOCK
        self.f_pts = _OneEuro(2.0, 0.05)
        self._load_session()

    def _load_session(self):
        if not self.model_path or not os.path.isfile(self.model_path):
            self.sess = None
            return
        try:
            sess = make_ort_session(self.model_path, use_gpu=self.use_gpu, cpu_threads=8)
            self.sess = sess
            self.input_name = sess.get_inputs()[0].name
            provs = sess.get_providers()
            self.provider = provs[0] if provs else "CPUExecutionProvider"
        except Exception:
            if self.use_gpu:
                try:
                    sess = make_ort_session(self.model_path, use_gpu=False, cpu_threads=8)
                    self.sess = sess
                    self.input_name = sess.get_inputs()[0].name
                    self.provider = "CPUExecutionProvider"
                    return
                except Exception:
                    pass
            self.sess = None

    def set_use_gpu(self, use_gpu):
        want = bool(use_gpu)
        if want == self.use_gpu and self.sess is not None:
            return
        with self.lock:
            self.use_gpu = want
            self.sess = None
            self._load_session()

    @property
    def available(self):
        return self.sess is not None

    def reset_filters(self):
        self.f_pts.reset()

    def warmup(self):
        with self.lock:
            if self.sess is None:
                return
            self.sess.run(None, {self.input_name: np.zeros((1, 3, 224, 224), dtype=np.float32)})

    def extract(self, rgb, lm, now=None):
        """Normalize face via 6-pt PnP, run UniGaze ViT, and return 12-d ray features."""
        if self.sess is None or rgb is None:
            return None
        import cv2
        h, w = rgb.shape[:2]
        # Auto-orient 6 landmarks so image-left eye comes first even if mirrored.
        ids = (33, 133, 362, 263, 75, 305) if lm[33].x <= lm[263].x else (263, 362, 133, 33, 305, 75)
        pts2d = np.array([[lm[i].x * w, lm[i].y * h] for i in ids], dtype=np.float64)
        eye_span = float(np.hypot(*(pts2d[3] - pts2d[0])))
        if eye_span < 12.0:
            self.reset_filters()
            return None
        if now is not None:
            pts2d = self.f_pts.step(pts2d.reshape(-1), now).reshape(6, 2)

        cam = np.array([[float(w), 0.0, w / 2.0], [0.0, float(w), h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros((1, 5), dtype=np.float64)
        ok, hr, ht = cv2.solvePnP(
            UNIGAZE_FACE_MODEL_6.reshape(6, 1, 3), pts2d.reshape(6, 1, 2), cam, dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None
        ok, hr, ht = cv2.solvePnP(
            UNIGAZE_FACE_MODEL_6.reshape(6, 1, 3), pts2d.reshape(6, 1, 2), cam, dist, hr, ht, True)
        if not ok or float(ht[2, 0]) <= 50.0:
            return None

        hR = cv2.Rodrigues(hr)[0]
        Fc = (hR @ UNIGAZE_FACE_MODEL_6.T) + ht
        face_center = (Fc[:, :4].mean(axis=1) + Fc[:, 4:6].mean(axis=1)) / 2.0
        distance = float(np.linalg.norm(face_center))
        if distance < 50.0:
            return None

        z_scale = 600.0 / distance
        cam_norm = np.array([[960.0, 0.0, 112.0], [0.0, 960.0, 112.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        S = np.diag([1.0, 1.0, z_scale])
        hRx = hR[:, 0]
        forward = face_center / distance
        down = np.cross(forward, hRx)
        dn = float(np.linalg.norm(down))
        if dn < 1e-6:
            return None
        down /= dn
        right = np.cross(down, forward)
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            return None
        right /= rn
        R = np.c_[right, down, forward].T
        Wmat = cam_norm @ S @ R @ np.linalg.inv(cam)
        warped = cv2.warpPerspective(rgb, Wmat, (224, 224), flags=cv2.INTER_LINEAR)

        inp = ((warped.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None, ...]
        with self.lock:
            if self.sess is None:
                return None
            out = self.sess.run(["pred_gaze"], {self.input_name: np.ascontiguousarray(inp)})
        pitch_n, yaw_n = float(out[0][0, 0]), float(out[0][0, 1])

        cp, sp = math.cos(pitch_n), math.sin(pitch_n)
        cy, sy = math.cos(yaw_n), math.sin(yaw_n)
        v_norm = np.array([cp * sy, sp, cp * cy], dtype=np.float64)
        g_cam = -(R.T @ v_norm)
        g_norm = float(np.linalg.norm(g_cam))
        if g_norm < 1e-6:
            return None
        g_cam /= g_norm
        denom = max(0.15, float(-g_cam[2]))
        tan_x = float(g_cam[0] / denom)
        tan_y = float(g_cam[1] / denom)
        px, py, pz = (float(v) / 1000.0 for v in face_center)
        x_hit = px + pz * tan_x
        y_hit = py + pz * tan_y
        h_yaw = float(math.atan2(hR[0, 2], hR[2, 2]))
        h_pitch = float(math.asin(max(-1.0, min(1.0, float(hR[1, 2])))))
        h_roll = float(math.atan2(hR[1, 0], hR[1, 1]))
        return np.array([x_hit, y_hit, tan_x, tan_y, pitch_n, yaw_n,
                         px, py, pz, h_yaw, h_pitch, h_roll], dtype=np.float32)


_ENGINE = None


def engine(use_gpu=None):
    """Return the shared UniGaze estimator (available=False if the model file is absent)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = UniGazeNet(use_gpu=(True if use_gpu is None else use_gpu))
    elif use_gpu is not None:
        _ENGINE.set_use_gpu(use_gpu)
    return _ENGINE


def head_angles(lm, size):
    """Yaw and pitch of the face (radians) from a generic face model."""
    import cv2
    w, h = size
    ids = list(FACE_POINTS)
    image = np.array([[lm[i].x * w, lm[i].y * h] for i in ids], float)
    model = np.array([FACE_POINTS[i] for i in ids], float)
    if lm[33].x > lm[263].x:  # mirrored image: eye corners swap sides
        model[:, 0] *= -1
    camera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], float)
    ok, rvec, _ = cv2.solvePnP(model, image, camera, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0., 0.
    facing = cv2.Rodrigues(rvec)[0] @ np.array([0., 0., 1.])
    return float(np.arctan2(facing[0], facing[2])), float(np.arctan2(facing[1], facing[2]))


def viewing_state(lm, size, rgb):
    """Numbers that can explain a shift: where the face is, how it is turned, how bright it is."""
    w, h = size
    left, right = (np.array([lm[a].x + lm[b].x, lm[a].y + lm[b].y]) / 2 for a, b in ((33, 133), (362, 263)))
    mid = (left + right) / 2
    try:
        yaw, pitch = head_angles(lm, size)
    except Exception:  # OpenCV rejects degenerate landmarks; this is only for the log
        yaw = pitch = 0.
    half = max(4, int(abs(right[0] - left[0]) * w))
    cx, cy = int(mid[0] * w), int(mid[1] * h)
    patch = rgb[max(0, cy - half):cy + half:8, max(0, cx - half):cx + half:8]
    return [round(float(v), 4) for v in (mid[0], mid[1], abs(right[0] - left[0]), yaw, pitch,
                                         patch.mean() if patch.size else 0.)]


def _geo_features(lm, size):
    """Geometric fallback feature vector when UniGaze is unavailable."""
    w, h = size
    aspect = h / max(1., float(w))
    p = lambda i: np.array([lm[i].x, lm[i].y * aspect])
    gx = gy = opening = 0.
    for iris, a, b, top, bottom in ((468, 33, 133, 159, 145), (473, 362, 263, 386, 374)):
        ea, eb = p(a), p(b)
        axis = eb - ea
        width = max(1e-6, np.linalg.norm(axis))
        ux = axis / width
        uy = np.array([-ux[1], ux[0]])
        d = p(iris) - (ea + eb) / 2
        gx += d @ ux / width / 2
        gy += d @ uy / width / 2
        opening += np.linalg.norm(p(top) - p(bottom)) / width / 2
    yaw, pitch = head_angles(lm, size)
    left, right = p(234), p(454)
    hx, hy = (p(1) - (left + right) / 2) / max(1e-6, np.linalg.norm(right - left))
    return np.array([gx, gy, opening, yaw, pitch, hx, hy], dtype=np.float32)


def features(lm, size=(1280, 720), rgb=None, net=None, now=None):
    """Extract gaze features: UniGaze 12-d ray when RGB and the model
    are available, otherwise 7-d iris/head geometry."""
    eng = net if net is not None else (engine() if rgb is not None else None)
    if eng is not None and eng.available and rgb is not None:
        vec = eng.extract(rgb, lm, now=now)
        if vec is not None:
            return vec
    return _geo_features(lm, size)


def _clean_dot(dot_rows, max_keep=18):
    """Reject blink/glance outliers within one calibration dot using MAD on raw gaze."""
    if len(dot_rows) >= 5:
        probe = dot_rows[:, :2]
        med = np.median(probe, axis=0)
        mad = np.median(np.abs(probe - med), axis=0)
        mad[mad < 1e-6] = 1.0
        z = np.abs(probe - med) / (1.4826 * mad)
        keep = z.max(axis=1) <= 2.5
        if keep.sum() >= 3:
            dot_rows = dot_rows[keep]
    if len(dot_rows) > max_keep:
        idx = np.linspace(0, len(dot_rows) - 1, max_keep).round().astype(int)
        dot_rows = dot_rows[idx]
    return dot_rows


def _train_svr(X, y, C=2.0, gamma=0.005, eps=0.001):
    import cv2
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_EPS_SVR)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(float(C))
    svm.setGamma(float(gamma))
    svm.setP(float(eps))
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 10000, 1e-4))
    svm.train(X.astype(np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.float32).reshape(-1, 1))
    sv = svm.getSupportVectors().astype(np.float32)
    rho, alpha, _ = svm.getDecisionFunction(0)
    return sv, np.asarray(alpha, dtype=np.float32).reshape(-1), float(rho)


def design(f):
    """Smooth geometric model (used only without a gaze network)."""
    f = np.atleast_2d(f)
    gx, gy, opening, yaw, pitch = f.T[:5]
    return np.column_stack([np.ones(len(f)), gx, gy, gx*gy, gx*gx, gy*gy, opening, yaw, pitch])


def _local(f):
    f = np.atleast_2d(f)
    return f[:, [0, 1, 2, 5, 6]]


def _kernel(a, b, gamma):
    return np.exp(-gamma * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def _clean_continuous(rows, targets, max_keep=380):
    """Subsample continuous smooth-pursuit calibration data evenly while
    rejecting obvious blink/glitch spikes via local sliding-window MAD."""
    n = len(rows)
    if n >= 9:
        probe = rows[:, :2]
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            lo, hi = max(0, i - 4), min(n, i + 5)
            win = probe[lo:hi]
            med = np.median(win, axis=0)
            mad = np.median(np.abs(win - med), axis=0)
            mad[mad < 0.25] = 0.25
            z = np.abs(probe[i] - med) / (1.4826 * mad)
            if z.max() > 3.5:
                keep[i] = False
        if keep.sum() >= max(20, n // 2):
            rows, targets = rows[keep], targets[keep]
    if len(rows) > max_keep:
        idx = np.linspace(0, len(rows) - 1, max_keep).round().astype(int)
        rows, targets = rows[idx], targets[idx]
    return rows, targets


def _ray_design(f):
    """Pure 3D ray-plane intersection basis for UniGaze features.

    Depends strictly on (x_hit, y_hit) — the 3D gaze-ray intersection with the
    camera plane — and NEVER on raw head coordinates (px, py, pz) or raw angles,
    so sitting back down in a shifted chair/slouch position never explodes error.
    """
    f = np.atleast_2d(f).astype(np.float64)
    xh, yh = f.T[:2]
    return np.column_stack([
        np.ones(len(f)), xh, yh, xh * yh, xh * xh, yh * yh,
    ])


def _ray_design_legacy(f):
    f = np.atleast_2d(f).astype(np.float64)
    xh, yh, tx, ty, pn, yn, px, py, pz = f.T[:9]
    return np.column_stack([
        np.ones(len(f)), xh, yh, tx, ty, xh * yh, xh * xh, yh * yh, pn, yn, px, py, pz,
    ])


def _fit_ray(rows, targets, lam_lin=0.02, width=0.25, lam_krr=0.5):
    """Fit UniGaze 3D ray -> screen mapping: head-invariant ray-plane polynomial + gentle 2D residual."""
    dots, group = np.unique(targets, axis=0, return_inverse=True)
    group = group.ravel()
    dot_means = np.array([rows[group == i].mean(0) for i in range(len(dots))], dtype=np.float64)

    X = _ray_design(dot_means)
    mean = X.mean(0)
    scale = np.maximum(X.std(0), 1e-3)
    mean[0], scale[0] = 0.0, 1.0
    Z = (X - mean) / scale
    reg = np.full(Z.shape[1], float(lam_lin), dtype=np.float64)
    reg[0] = 0.0
    w = np.linalg.solve(Z.T @ Z + np.diag(reg), Z.T @ dots)
    resid = dots - Z @ w

    loc = dot_means[:, :2]
    mu = loc.mean(0)
    sd = np.maximum(loc.std(0), 1e-2)
    centers = (loc - mu) / sd
    d2 = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    med_d2 = float(np.median(d2[np.triu_indices(len(dots), 1)])) if len(dots) > 1 else 1.0
    gamma = float(width) / max(1e-6, med_d2)
    alpha = np.linalg.solve(_kernel(centers, centers, gamma) + float(lam_krr) * np.eye(len(dots)), resid)
    return {
        "version": VERSION, "kind": "ray", "n_features": int(rows.shape[1]),
        "mean": mean.tolist(), "scale": scale.tolist(), "w": w.tolist(),
        "mu": mu.tolist(), "sd": sd.tolist(), "centers": centers.tolist(),
        "alpha": alpha.tolist(), "gamma": float(gamma),
        "cal_rows": np.round(rows, 5).tolist(), "cal_targets": np.round(targets, 1).tolist(),
    }


def _fit_krr(rows, targets, width=.2, lam=.003):
    """Kernel ridge on the mean feature vector of each calibration dot.

    Averaging a dot removes frame noise, and scaling the features stops a few
    large ones from dominating; features that vary more within a dot than between
    dots are turned down. `width` is relative to the typical distance
    between dots. Leaving one dot out of a real calibration, this cut the error
    from 306 to 232 px (3840x2160) compared with the RBF-SVR.
    """
    dots, group = np.unique(targets, axis=0, return_inverse=True)
    group = group.ravel()
    mu, sd = rows.mean(0), rows.std(0) + .25  # the floor keeps near-constant features quiet
    parts = [rows[group == i] for i in range(len(dots))]
    centers = np.array([part.mean(0) for part in parts])
    signal, noise = centers.var(0), np.mean([part.var(0) for part in parts], axis=0)
    sd *= (signal + noise + 1e-9) / (signal + 1e-9)
    centers = (centers - mu) / sd
    d2 = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    gamma = width / max(1e-6, float(np.median(d2[np.triu_indices(len(dots), 1)])) if len(dots) > 1 else 1.)
    offset = dots.mean(0)
    alpha = np.linalg.solve(_kernel(centers, centers, gamma) + lam * np.eye(len(dots)), dots - offset)
    return {
        "version": VERSION, "kind": "krr", "n_features": int(rows.shape[1]), "gamma": float(gamma),
        "mu": mu.tolist(), "sd": sd.tolist(), "centers": centers.tolist(),
        "alpha": alpha.tolist(), "offset": offset.tolist(),
        "cal_rows": np.round(rows, 4).tolist(), "cal_targets": np.round(targets, 1).tolist(),
    }


def fit(rows, targets, C=2.0, gamma=0.005, eps=0.001):
    """Fit the per-user calibration: ray mapping for UniGaze, kernel ridge or
    RBF-SVR for wide feature vectors, or the geometric fallback."""
    rows, targets = np.asarray(rows, np.float64), np.asarray(targets, np.float64)
    dots, group = np.unique(targets, axis=0, return_inverse=True)
    group = group.ravel()

    if len(dots) > 45:
        rows_c, targets_c = _clean_continuous(rows, targets)
        dots_for_bounds = targets_c
    else:
        clean_rows, clean_targets = [], []
        for i in range(len(dots)):
            part = _clean_dot(rows[group == i])
            clean_rows.append(part)
            clean_targets.append(np.repeat(dots[i:i + 1], len(part), axis=0))
        rows_c = np.vstack(clean_rows)
        targets_c = np.vstack(clean_targets)
        dots_for_bounds = dots

    if rows_c.shape[1] >= 20 and len(dots) <= 45:
        return _fit_krr(rows_c, targets_c)

    if rows_c.shape[1] == 12:
        return _fit_ray(rows_c, targets_c)

    if rows_c.shape[1] >= 20:
        t_min = dots_for_bounds.min(0)
        t_span = np.maximum(dots_for_bounds.max(0) - t_min, 1.0)
        y_norm = (targets_c - t_min) / t_span
        sv_x, alpha_x, rho_x = _train_svr(rows_c, y_norm[:, 0], C=C, gamma=gamma, eps=eps)
        sv_y, alpha_y, rho_y = _train_svr(rows_c, y_norm[:, 1], C=C, gamma=gamma, eps=eps)
        return {
            "version": VERSION, "kind": "svr", "n_features": int(rows_c.shape[1]),
            "gamma": float(gamma), "t_min": t_min.tolist(), "t_span": t_span.tolist(),
            "sv_x": sv_x.tolist(), "alpha_x": alpha_x.tolist(), "rho_x": rho_x,
            "sv_y": sv_y.tolist(), "alpha_y": alpha_y.tolist(), "rho_y": rho_y,
            "cal_rows": np.round(rows_c, 4).tolist(),
            "cal_targets": np.round(targets_c, 1).tolist(),
        }

    # Geometric 7-d fallback
    x = design(rows_c)
    mean, scale = x.mean(0), x.std(0)
    mean[0], scale[0] = 0., 1.
    scale[scale == 0] = 1.
    z = (x - mean) / scale
    w = np.linalg.solve(z.T @ z + 1.0 * np.eye(z.shape[1]), z.T @ targets_c)
    local = _local(rows_c)
    mu, sd = local.mean(0), local.std(0)
    sd[sd == 0] = 1.
    _, grp_c = np.unique(targets_c, axis=0, return_inverse=True)
    grp_c = grp_c.ravel()
    centers = np.array([((local[grp_c == i] - mu) / sd).mean(0) for i in range(len(dots))])
    offset = dots.mean(0)
    alpha = np.linalg.solve(_kernel(centers, centers, .1) + .01 * np.eye(len(dots)), dots - offset)
    return {
        "version": VERSION, "kind": "geo", "n_features": int(rows_c.shape[1]),
        "mean": mean.tolist(), "scale": scale.tolist(), "w": w.tolist(),
        "mu": mu.tolist(), "sd": sd.tolist(), "centers": centers.tolist(),
        "alpha": alpha.tolist(), "offset": offset.tolist(), "gamma": .1,
        "cal_rows": np.round(rows_c, 5).tolist(),
        "cal_targets": np.round(targets_c, 1).tolist(),
    }


def dot_errors(samples):
    """How far each calibration dot lands from where the other dots predict it.

    `samples` maps a dot (x, y) to its feature rows; dots without rows are inf.
    """
    seen = [dot for dot in samples if len(samples[dot])]
    errors = {dot: math.inf for dot in samples}
    if len(seen) < 6:
        return errors
    for dot in seen:
        others = [d for d in seen if d != dot]
        model = fit(np.vstack([samples[d] for d in others]),
                    np.vstack([np.tile(d, (len(samples[d]), 1)) for d in others]))
        guess = np.median(predict(model, np.asarray(samples[dot])), axis=0)
        errors[dot] = float(np.hypot(*(guess - dot)))
    return errors


def dots_to_recheck(samples, scale=1., limit=4):
    """Where to look again after the first pass: at most `limit` places, often none.

    Dots without data and dots that clearly do not fit come first. Each one is
    set aside before judging the rest, because a bad dot also spoils its
    neighbours. The other half of the places goes halfway from a bad dot to its worst neighbour,
    so the weak area gets a new point, not only a second try.
    """
    errors = dot_errors(samples)
    chosen = [d for d in samples if not len(samples[d])][:limit]
    left = {d: rows for d, rows in samples.items() if len(rows)}
    misfits, current = [], errors
    while len(chosen) < limit and len(misfits) < limit // 2 and len(left) > 8:
        worst = max(left, key=lambda d: current[d])
        if current[worst] <= max(350. * scale, 1.5 * float(np.median([current[d] for d in left]))):
            break
        chosen.append(worst)
        misfits.append(worst)
        del left[worst]
        current = dot_errors(left)
    for dot in misfits:
        if len(chosen) >= limit:
            break
        near = sorted((d for d in samples if d != dot), key=lambda d: math.dist(d, dot))[:3]
        other = max(near, key=lambda d: errors[d] if math.isfinite(errors[d]) else 0.)
        middle = ((dot[0] + other[0]) / 2, (dot[1] + other[1]) / 2)
        if middle not in chosen:
            chosen.append(middle)
    return chosen, errors


def merge_repeat(samples, dot, again, scale=1.):
    """Use a dot's second measurement, its first, or both when they agree."""
    first = samples[dot]
    if not len(again):
        return
    if not len(first):
        samples[dot] = again
        return
    others = [d for d in samples if d != dot and len(samples[d])]
    model = fit(np.vstack([samples[d] for d in others]),
                np.vstack([np.tile(d, (len(samples[d]), 1)) for d in others]))
    a, b = (np.median(predict(model, np.asarray(rows)), axis=0) for rows in (first, again))
    if np.hypot(*(a - b)) <= 200. * scale:
        samples[dot] = list(first) + list(again)
    elif np.hypot(*(b - dot)) < np.hypot(*(a - dot)):
        samples[dot] = again


def _prep_model(model):
    """Cache numpy arrays on the model dict for sub-millisecond prediction."""
    if "_cache" in model:
        return model["_cache"]
    if model.get("kind") == "svr":
        cache = (
            np.asarray(model["sv_x"], dtype=np.float32),
            np.asarray(model["alpha_x"], dtype=np.float32),
            float(model["rho_x"]),
            np.asarray(model["sv_y"], dtype=np.float32),
            np.asarray(model["alpha_y"], dtype=np.float32),
            float(model["rho_y"]),
            float(model["gamma"]),
            np.asarray(model["t_min"], dtype=np.float64),
            np.asarray(model["t_span"], dtype=np.float64),
        )
    elif model.get("kind") == "krr":
        cache = tuple(np.asarray(model[k], dtype=np.float64) for k in ("mu", "sd", "centers", "alpha", "offset"))
    elif model.get("kind") == "ray":
        cache = tuple(np.asarray(model[k], dtype=np.float64)
                      for k in ("mean", "scale", "w", "mu", "sd", "centers", "alpha"))
    else:
        cache = None
    model["_cache"] = cache
    return cache


def predict(model, f):
    f = np.atleast_2d(f)
    if model.get("kind") == "svr":
        sv_x, alpha_x, rho_x, sv_y, alpha_y, rho_y, gamma, t_min, t_span = _prep_model(model)
        x = f.astype(np.float32)
        # Fast squared-distance RBF kernel: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        x2 = np.sum(x * x, axis=1, keepdims=True)
        d2_x = np.maximum(0.0, x2 + np.sum(sv_x * sv_x, axis=1)[None, :] - 2.0 * (x @ sv_x.T))
        px = np.exp(-gamma * d2_x) @ alpha_x - rho_x
        d2_y = np.maximum(0.0, x2 + np.sum(sv_y * sv_y, axis=1)[None, :] - 2.0 * (x @ sv_y.T))
        py = np.exp(-gamma * d2_y) @ alpha_y - rho_y
        norm_xy = np.column_stack([px, py]).astype(np.float64)
        return norm_xy * t_span + t_min
    if model.get("kind") == "krr":
        mu, sd, centers, alpha, offset = _prep_model(model)
        return _kernel((f - mu) / sd, centers, model["gamma"]) @ alpha + offset
    if model.get("kind") == "ray":
        mean, scale, w, mu, sd, centers, alpha = _prep_model(model)
        des = _ray_design(f) if len(mean) == 6 else _ray_design_legacy(f)
        trend = ((des - mean) / scale) @ w
        z = (f[:, :len(mu)] - mu) / sd
        return trend + _kernel(z, centers, model["gamma"]) @ alpha
    smooth = ((design(f) - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["w"])
    z = (_local(f) - np.array(model["mu"])) / np.array(model["sd"])
    curved = _kernel(z, np.array(model["centers"]), model["gamma"]) @ np.array(model["alpha"]) + np.array(model["offset"])
    return (smooth + curved) / 2


def save(model, path=STORE):
    plain = {k: v for k, v in model.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as out:
        json.dump(plain, out)


def load(path=STORE):
    try:
        with open(path, encoding="utf-8") as src:
            model = json.load(src)
        return model if model.get("version") == VERSION else None
    except (OSError, ValueError):
        return None


class Smoother:
    """Exponential smoothing; webcam gaze jitters by a few centimeters."""

    def __init__(self, alpha=.35):  # about 0.1 s to settle at 27 fps
        self.alpha = alpha
        self.value = None

    def step(self, point):
        point = np.asarray(point, float)
        self.value = point if self.value is None else self.value + self.alpha * (point - self.value)
        return self.value

    def reset(self):
        self.value = None


class DriftCorrector:
    """Corrects the shift that appears when posture changes after calibration.

    Every click the user looks at is a labelled sample: raw estimate -> true
    point. A small Gaussian process turns recent samples into a correction made
    of one offset for the whole screen plus gentle local variation, so a single
    sample already moves everywhere and more samples refine it by region.
    Distances are pixels on a 3840 px wide screen, multiplied by `scale`.
    """
    MIN_ERR = 15.       # observe() skips anything closer
    MAX_ERR = 800.      # a larger miss needs AGREE similar ones in a row
    AGREE = 3
    AGREE_WITHIN = 260.
    AGREE_TIME = 180.   # s
    SAME_SPOT = 80.
    KEEP = 40
    NEW_POSTURE = 800.  # align(): a miss this large means the old samples are obsolete
    BIAS_SD, LOCAL_SD, LENGTH = 400., 150., 1200.
    CLICK_SD, EXACT_SD = 200., 150.  # even a deliberate look scatters this much
    WALK_SD = 2000.      # per sqrt(hour): how quickly old samples stop counting
    IDLE_HALF_LIFE = 900.  # s (15 min): fade stale posture offset after stepping away

    def __init__(self, scale=1., path=None, clock=time.time):
        self.scale, self.path, self.clock = float(scale), path, clock
        self.lock = threading.RLock()
        self.samples = []       # (time, raw x, raw y, error x, error y, sd)
        self.pending = []       # large misses waiting for others that agree
        self.solved = None      # (raw points, weights, last_t)
        if path:
            try:
                with open(path, encoding="utf-8") as src:
                    data = json.load(src)
                self.samples = [tuple(map(float, r)) for r in data["samples"] if len(r) == 6][-self.KEEP:]
                self._solve()
            except (OSError, ValueError, KeyError, TypeError):
                self.samples = []

    def reset(self):
        with self.lock:
            self.samples, self.pending, self.solved = [], [], None
            self._save()

    def _cov(self, a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        s = self.scale
        return (self.BIAS_SD * s) ** 2 + (self.LOCAL_SD * s) ** 2 * np.exp(-d2 / (2 * (self.LENGTH * s) ** 2))

    def _solve(self):
        if not self.samples:
            self.solved = None
            return
        rows = np.asarray(self.samples, dtype=np.float64)
        # Age counts from the newest sample, so a correction never fades by itself.
        hours = np.maximum(0., rows[:, 0].max() - rows[:, 0]) / 3600.
        noise = (rows[:, 5] ** 2 + self.WALK_SD ** 2 * hours) * self.scale ** 2
        points = rows[:, 1:3]
        last_t = float(rows[:, 0].max())
        self.solved = points, np.linalg.solve(self._cov(points, points) + np.diag(noise), rows[:, 3:5]), last_t

    def _save(self):
        if not self.path:
            return
        try:
            with open(self.path, "w", encoding="utf-8") as out:
                json.dump({"samples": self.samples}, out)
        except OSError:
            pass

    def correction(self, raw):
        solved = self.solved
        if solved is None:
            return 0., 0.
        points, weights, last_t = solved
        c = self._cov(np.asarray([raw[:2]], dtype=np.float64), points) @ weights
        idle = max(0., self.clock() - last_t)
        decay = 1.0 / (1.0 + (idle / self.IDLE_HALF_LIFE) ** 2)
        return float(c[0, 0] * decay), float(c[0, 1] * decay)

    def apply(self, point):
        x, y = float(point[0]), float(point[1])
        cx, cy = self.correction((x, y))
        return x + cx, y + cy

    def _add(self, items):
        self.samples = (self.samples + items)[-self.KEEP:]
        self._solve()
        self._save()

    def align(self, raw, target):
        """The user deliberately looked at `target`: accept it at any distance.

        Points add up, so aligning at the top and then at the bottom keeps both.
        """
        with self.lock:
            shown = self.apply(raw)
            if np.hypot(target[0] - shown[0], target[1] - shown[1]) > self.NEW_POSTURE * self.scale:
                self.samples = []
            self.pending = []
            self._add([(self.clock(), float(raw[0]), float(raw[1]),
                        float(target[0]) - float(raw[0]), float(target[1]) - float(raw[1]), self.EXACT_SD)])

    def learn(self, raw, target):
        """A click at `target` while the uncorrected estimate was `raw`."""
        with self.lock:
            now = self.clock()
            if self.samples and now - self.samples[-1][0] > self.IDLE_HALF_LIFE:
                # Returned after stepping away: drop stale posture samples so the
                # very first click back locks onto the new seating position cleanly.
                self.samples, self.pending, self.solved = [], [], None
            shown = self.apply(raw)
            miss = np.hypot(target[0] - shown[0], target[1] - shown[1])
            item = (now, float(raw[0]), float(raw[1]),
                    float(target[0]) - float(raw[0]), float(target[1]) - float(raw[1]), self.CLICK_SD)
            if miss <= self.MAX_ERR * self.scale:
                self.pending = []
                self._add([item])
                return True
            # One big miss usually means the user looked elsewhere. Several that
            # agree mean the estimate itself has shifted.
            # Clicks on one spot count once: a double-click, or another program clicking there, agrees with itself.
            spot = np.array([float(target[0]), float(target[1])])
            others = [r for r in self.pending if now - r[0] <= self.AGREE_TIME
                      and np.hypot(r[1] + r[3] - spot[0], r[2] + r[4] - spot[1]) > self.SAME_SPOT * self.scale]
            self.pending = others[-(self.AGREE - 1):] + [item]
            errors = np.array([r[3:5] for r in self.pending])
            spread = np.linalg.norm(errors - np.median(errors, axis=0), axis=1).max()
            if len(self.pending) < self.AGREE or spread > self.AGREE_WITHIN * self.scale:
                return False
            items, self.pending, self.samples = self.pending, [], []
            self._add(items)
            return True

    def observe(self, jump_point, click_point):
        """A click after the corrected estimate `jump_point` was shown."""
        if jump_point is None or click_point is None:
            return False
        jump = np.array([float(jump_point[0]), float(jump_point[1])])
        err = np.hypot(click_point[0] - jump[0], click_point[1] - jump[1])
        if err < self.MIN_ERR * self.scale or err > self.MAX_ERR * self.scale:
            return False
        with self.lock:
            raw = jump.copy()
            for _ in range(5):  # undo apply(); the correction varies slowly
                raw = jump - np.array(self.correction(raw))
            return self.learn(raw, click_point)
