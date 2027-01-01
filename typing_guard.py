"""Pause gestures while the user types.

Raw Input delivers a copy of each key event to a hidden window. Unlike a
low-level keyboard hook it does not sit in the input path, so a busy Python
thread can never delay the user's typing.
"""
import ctypes
from ctypes import wintypes as w
import threading
import time

PAUSE = .5          # seconds after the last key press
IGNORED = {0x77, 0x78}  # F8 and F9 are TabunKoko's own hotkeys

WM_INPUT, WM_QUIT = 0x00FF, 0x0012
RIDEV_INPUTSINK, RID_INPUT, RIM_TYPEKEYBOARD, RI_KEY_BREAK, RI_KEY_E0 = 0x100, 0x10000003, 1, 1, 2
HWND_MESSAGE = -3
MENU_KEYS = {0xA4, 0xA5, 0x5B, 0x5C}    # pressed alone, Alt opens the app's menu and Win the Start menu
QUIET_KEY = 0xE8    # an unassigned key: with it in between, Alt no longer counts as pressed alone


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", w.USHORT), ("usUsage", w.USHORT),
                ("dwFlags", w.DWORD), ("hwndTarget", w.HWND)]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", w.DWORD), ("dwSize", w.DWORD),
                ("hDevice", w.HANDLE), ("wParam", w.WPARAM)]


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [("MakeCode", w.USHORT), ("Flags", w.USHORT), ("Reserved", w.USHORT),
                ("VKey", w.USHORT), ("Message", w.UINT), ("ExtraInformation", w.ULONG)]


class RAWINPUT(ctypes.Structure):
    # Only the keyboard member of the union is read; the padding covers the
    # larger mouse and HID members so the buffer is never too small.
    _fields_ = [("header", RAWINPUTHEADER), ("keyboard", RAWKEYBOARD), ("pad", ctypes.c_byte * 32)]


def _matches_raw_vk(raw_kb, target_vk):
    """True when a Win32 RAWKEYBOARD event corresponds to target_vk (handling L/R modifiers)."""
    if not target_vk:
        return False
    vk = raw_kb.VKey
    is_e0 = bool(raw_kb.Flags & RI_KEY_E0)
    if target_vk == 0xA5:  # VK_RMENU
        return vk == 0x12 and is_e0
    if target_vk == 0xA4:  # VK_LMENU
        return vk == 0x12 and not is_e0
    if target_vk == 0xA3:  # VK_RCONTROL
        return vk == 0x11 and is_e0
    if target_vk == 0xA2:  # VK_LCONTROL
        return vk == 0x11 and not is_e0
    if target_vk == 0xA1:  # VK_RSHIFT
        return vk == 0x10 and raw_kb.MakeCode == 0x36
    if target_vk == 0xA0:  # VK_LSHIFT
        return vk == 0x10 and raw_kb.MakeCode != 0x36
    return vk == target_vk


def _should_quiet(raw_kb, hotkey):
    """True for a press of the hotkey when it is one that opens a menu by itself."""
    return hotkey in MENU_KEYS and not raw_kb.Flags & RI_KEY_BREAK and _matches_raw_vk(raw_kb, hotkey)


class TypingGuard:
    """Remembers the latest key press; active() is true shortly after it."""

    def __init__(self, pause=PAUSE, ignored_vk=0xA5):
        self.pause = pause
        self.ignored_vk = ignored_vk
        self.last = None
        self.last_vk = None
        self.error = None
        self.thread_id = None
        self.quiet = lambda: False      # is the ignored key in use as a hotkey right now?

    def pressed(self, now=None, vk=None):
        self.last_vk = vk       # first: another thread reads it once the time is new
        self.last = time.monotonic() if now is None else now

    def active(self, now=None):
        now = time.monotonic() if now is None else now
        return self.last is not None and now - self.last < self.pause

    def watch(self):
        threading.Thread(target=self._listen, daemon=True).start()

    def stop(self):
        if self.thread_id:
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)

    def _listen(self):
        # A private user32 instance keeps these prototypes away from the
        # shared ctypes.windll used elsewhere.
        user = ctypes.WinDLL("user32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        user.CreateWindowExW.argtypes = (w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
        user.CreateWindowExW.restype = w.HWND
        user.RegisterRawInputDevices.argtypes = (ctypes.POINTER(RAWINPUTDEVICE), w.UINT, w.UINT)
        user.GetRawInputData.argtypes = (w.HANDLE, w.UINT, w.LPVOID, ctypes.POINTER(w.UINT), w.UINT)
        user.GetRawInputData.restype = w.UINT
        user.GetMessageW.argtypes = (ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT)
        user.DispatchMessageW.argtypes = (ctypes.POINTER(w.MSG),)
        user.DestroyWindow.argtypes = (w.HWND,)
        kernel.GetModuleHandleW.argtypes = (w.LPCWSTR,)
        kernel.GetModuleHandleW.restype = w.HMODULE

        self.thread_id = kernel.GetCurrentThreadId()
        # A message-only window of a system class: no visible window, no
        # window procedure of our own. WM_INPUT is read straight from the queue.
        hwnd = user.CreateWindowExW(0, "STATIC", "TabunKoko typing guard", 0, 0, 0, 0, 0,
                                    w.HWND(HWND_MESSAGE), None, kernel.GetModuleHandleW(None), None)
        device = RAWINPUTDEVICE(1, 6, RIDEV_INPUTSINK, hwnd)  # generic desktop / keyboard
        if not hwnd or not user.RegisterRawInputDevices(ctypes.byref(device), 1, ctypes.sizeof(device)):
            self.error = "Typing guard unavailable"
            return
        raw, msg = RAWINPUT(), w.MSG()
        header = ctypes.sizeof(RAWINPUTHEADER)
        try:
            while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_INPUT:
                    size = w.UINT(ctypes.sizeof(raw))
                    got = user.GetRawInputData(w.HANDLE(msg.lParam), RID_INPUT, ctypes.byref(raw),
                                               ctypes.byref(size), header)
                    # At every press and repeat: each one makes Alt "alone" again. Here and not
                    # in the window's timer, which a quick tap slips past.
                    if (got != 0xFFFFFFFF and raw.header.dwType == RIM_TYPEKEYBOARD
                            and _should_quiet(raw.keyboard, self.ignored_vk) and self.quiet()):
                        user.keybd_event(QUIET_KEY, 0, 0, 0)
                        user.keybd_event(QUIET_KEY, 0, 2, 0)
                    # Simulated keys (no device), such as TabunKoko's own key
                    # events, are not the user typing.
                    if (got != 0xFFFFFFFF and raw.header.dwType == RIM_TYPEKEYBOARD and raw.header.hDevice
                            and not raw.keyboard.Flags & RI_KEY_BREAK
                            and raw.keyboard.VKey not in IGNORED
                            and not _matches_raw_vk(raw.keyboard, self.ignored_vk)):
                        self.pressed(vk=raw.keyboard.VKey)
                # DefWindowProc releases the raw input buffer.
                user.DispatchMessageW(ctypes.byref(msg))
        finally:
            user.DestroyWindow(hwnd)
