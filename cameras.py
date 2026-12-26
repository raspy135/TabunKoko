"""Find the connected cameras and open the chosen one.

OpenCV only takes a number, and DirectShow and Media Foundation number the same cameras
differently. So cameras are remembered by their device path, and each one knows its number
in both.
"""
import ctypes
import threading
from collections import namedtuple
from ctypes import wintypes

# id: device path, or the name for a virtual camera without one. msmf is None when Media
# Foundation doesn't have the camera (OBS Virtual Camera, for example).
Camera = namedtuple("Camera", "id name dshow msmf")

FIRST = Camera("", "Camera", 0, 0)   # when Windows won't list them: whatever comes first


class CameraMissing(RuntimeError):
    """The chosen camera isn't connected."""


class CameraSilent(RuntimeError):
    """No camera gave a picture."""


def _dshow_devices():
    """[(number, name, device path)] in the order cv2.CAP_DSHOW counts them."""
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown, CoCreateInstance
    from comtypes.automation import VARIANT
    from comtypes.persist import IPropertyBag

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
        # The first five belong to IPersistStream and are here only to keep the order.
        _methods_ = [COMMETHOD([], HRESULT, name) for name in
                     ("GetClassID", "IsDirty", "Load", "Save", "GetSizeMax", "BindToObject")] + [
            COMMETHOD([], HRESULT, "BindToStorage",
                      (["in"], ctypes.c_void_p, "ctx"), (["in"], ctypes.c_void_p, "left"),
                      (["in"], ctypes.POINTER(GUID), "iid"),
                      (["out"], ctypes.POINTER(ctypes.POINTER(IPropertyBag)), "bag"))]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_ = [COMMETHOD([], HRESULT, "Next",
                               (["in"], wintypes.ULONG, "count"),
                               (["in"], ctypes.POINTER(ctypes.POINTER(IMoniker)), "item"),
                               (["in"], ctypes.POINTER(wintypes.ULONG), "fetched"))]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [COMMETHOD([], HRESULT, "CreateClassEnumerator",
                               (["in"], ctypes.POINTER(GUID), "category"),
                               (["in"], ctypes.POINTER(ctypes.POINTER(IEnumMoniker)), "found"),
                               (["in"], wintypes.DWORD, "flags"))]

    def prop(bag, name):
        try:
            return bag.Read(name, VARIANT(""), None) or ""
        except Exception:
            return ""   # virtual cameras have no DevicePath

    maker = CoCreateInstance(GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}"), interface=ICreateDevEnum)
    found = ctypes.POINTER(IEnumMoniker)()
    maker.CreateClassEnumerator(GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}"), ctypes.byref(found), 0)
    out = []
    if not found:   # S_FALSE: no cameras at all
        return out
    number = 0
    while True:
        item, fetched = ctypes.POINTER(IMoniker)(), wintypes.ULONG()
        found.Next(1, ctypes.byref(item), ctypes.byref(fetched))
        if not fetched.value or not item:
            return out
        try:
            bag = item.BindToStorage(None, None, IPropertyBag._iid_)
            out.append((number, str(prop(bag, "FriendlyName")), str(prop(bag, "DevicePath"))))
        except Exception:
            pass    # unreadable, but it still takes up a number
        number += 1


def _msmf_links():
    """Symbolic links in the order cv2.CAP_MSMF counts them."""
    from comtypes import GUID
    source_type = GUID("{C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3}")
    video_capture = GUID("{8AC3587A-4AE7-42D8-99E0-0A6013EEF90F}")
    link_key = GUID("{58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F}")
    mfplat, mf, ole32 = ctypes.OleDLL("mfplat"), ctypes.OleDLL("mf"), ctypes.OleDLL("ole32")
    ole32.CoTaskMemFree.argtypes, ole32.CoTaskMemFree.restype = [ctypes.c_void_p], None

    def call(obj, slot, *args):
        """Call a COM method by its place in the table (IMFAttributes has 30 of them)."""
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        kinds = [type(a) if isinstance(a, ctypes._SimpleCData) else ctypes.c_void_p for a in args]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *kinds)(table[slot])(obj, *args)

    RELEASE, GET_ALLOCATED_STRING, SET_GUID = 2, 13, 24
    links = []
    mfplat.MFStartup(0x20070, 1)
    try:
        attrs, items, count = ctypes.c_void_p(), ctypes.POINTER(ctypes.c_void_p)(), wintypes.UINT()
        mfplat.MFCreateAttributes(ctypes.byref(attrs), 1)
        try:
            call(attrs, SET_GUID, ctypes.addressof(source_type), ctypes.addressof(video_capture))
            mf.MFEnumDeviceSources(attrs, ctypes.byref(items), ctypes.byref(count))
        finally:
            call(attrs, RELEASE)
        for i in range(count.value):
            obj, text, size = ctypes.c_void_p(items[i]), ctypes.c_void_p(), wintypes.UINT()
            ok = call(obj, GET_ALLOCATED_STRING, ctypes.addressof(link_key),
                      ctypes.addressof(text), ctypes.addressof(size)) >= 0
            links.append(ctypes.wstring_at(text.value) if ok and text.value else "")
            if text.value:
                ole32.CoTaskMemFree(text)
            call(obj, RELEASE)
        if items:
            ole32.CoTaskMemFree(ctypes.cast(items, ctypes.c_void_p))
    finally:
        mfplat.MFShutdown()
    return links


def _device_key(path):
    """The part of a device path both systems agree on (they end in different class GUIDs)."""
    return path.lower().split("#{")[0]


def merge(dshow, links):
    """Join both lists into Cameras. Cameras with the same name get a number."""
    msmf = {_device_key(link): i for i, link in enumerate(links) if link}
    out, seen = [], {}
    for number, name, path in dshow:
        name = name or f"Camera {number + 1}"
        seen[name] = seen.get(name, 0) + 1
        label = name if seen[name] == 1 else f"{name} ({seen[name]})"
        out.append(Camera(path or label, label, number, msmf.get(_device_key(path)) if path else None))
    return out


def list_cameras(timeout=3.):
    """Connected cameras, or [] if there are none or Windows won't say.

    Runs on a thread of its own: COM stays out of the caller's thread, and a camera driver
    that hangs can't take the app with it.
    """
    result = []

    def work():
        import comtypes
        comtypes.CoInitialize()
        try:
            devices = _dshow_devices()
            try:
                links = _msmf_links()
            except Exception:
                links = []   # DirectShow alone is enough
            result.extend(merge(devices, links))
        except Exception:
            pass
        finally:
            comtypes.CoUninitialize()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout)
    return list(result)


def to_try(cameras, cam_id):
    """The chosen camera only, or with no choice ("") the real ones in order.

    A virtual camera is picked on its own only when there is nothing else: it always has some
    picture to show, so it would win whenever the webcam is busy.
    """
    if not cam_id:
        real = [c for c in cameras if c.id != c.name]
        return real or list(cameras) or [FIRST]
    return [c for c in cameras if c.id == cam_id]


def gives_picture(cap, tries=5):
    """Opening isn't enough: some cameras open and then never send a frame."""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return True
    return False


def open_camera(cv2, camera, configure, small_ok=False):
    """Open one camera, DirectShow first. Returns (cap, backend, (w, h, fps)) or None.

    Media Foundation gets a turn when DirectShow has no picture or only a small one
    (small_ok: small was asked for). It must not have the camera open at the same time.
    """
    def start(number, api):
        cap = cv2.VideoCapture(number, api)
        if cap.isOpened():
            mode = configure(cap)
            if gives_picture(cap):
                return cap, mode
        cap.release()
        return None

    first = start(camera.dshow, cv2.CAP_DSHOW)
    if first and (small_ok or first[1][0] >= 1000 or camera.msmf is None):
        return first[0], "DSHOW", first[1]
    if camera.msmf is None:
        return None
    if first:
        first[0].release()
    second = start(camera.msmf, cv2.CAP_MSMF)
    if second and (not first or second[1][0] >= first[1][0]):
        return second[0], "MSMF", second[1]
    if second:
        second[0].release()
    again = start(camera.dshow, cv2.CAP_DSHOW) if first else None
    return (again[0], "DSHOW", again[1]) if again else None


def open_chosen(cv2, cam_id, configure, small_ok=False, cameras=None):
    """Open the chosen camera, or with no choice the first that gives a picture.

    Returns (camera, cap, backend, mode). A chosen camera is never swapped for another one:
    turning on a camera nobody picked would be a nasty surprise.
    """
    picks = to_try(list_cameras() if cameras is None else cameras, cam_id)
    if not picks:
        raise CameraMissing(cam_id)
    for camera in picks:
        opened = open_camera(cv2, camera, configure, small_ok)
        if opened:
            return (camera, *opened)
    raise CameraSilent(cam_id)
