"""Windows focus actions. All UI Automation calls run on the command worker."""
import ctypes
from ctypes import wintypes as w
import math
import os
import time
import comtypes.client

user = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
user.GetForegroundWindow.restype = w.HWND
user.GetShellWindow.restype = w.HWND
user.GetAncestor.restype = w.HWND
kernel32.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
kernel32.OpenProcess.restype = w.HANDLE
kernel32.CloseHandle.argtypes = (w.HANDLE,)
kernel32.QueryFullProcessImageNameW.argtypes = (w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD))
kernel32.QueryFullProcessImageNameW.restype = w.BOOL
WNDPROC = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
# A pause this long after a switch ends the browse, like releasing Alt: the
# next swipe starts again from Windows' current Alt+Tab order.
IDLE_RESET = 5.0


def window_label(hwnd):
    """Return (app_name, window_title) for hwnd, or None if unnamed."""
    if not hwnd:
        return None
    buf = ctypes.create_unicode_buffer(140)
    user.GetWindowTextW(w.HWND(hwnd), buf, len(buf))
    title = buf.value.strip()
    if not title:
        return None
    app = ""
    pid = w.DWORD()
    user.GetWindowThreadProcessId(w.HWND(hwnd), ctypes.byref(pid))
    if pid.value:
        proc = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if proc:
            try:
                pbuf = ctypes.create_unicode_buffer(512)
                plen = w.DWORD(len(pbuf))
                if kernel32.QueryFullProcessImageNameW(proc, 0, pbuf, ctypes.byref(plen)):
                    stem = os.path.splitext(os.path.basename(pbuf.value))[0]
                    if stem:
                        app = stem[:1].upper() + stem[1:]
            finally:
                kernel32.CloseHandle(proc)
    if not app:
        app = title.split(" - ")[-1][:22]
    return app[:22], title[:48]


def is_switchable_window(ex_style, has_owner, *, win_style=None, layered_alpha=None,
                         size=None, iconic=False, label=None):
    """Pure filter for Alt+Tab-eligible windows; excludes click-through
    overlays, borderless topmost popups (e.g. Claude QuickWrite), fully
    transparent layered windows, tool/no-activate windows, and tiny dummies."""
    # WS_EX_TOOLWINDOW (0x80) | WS_EX_NOACTIVATE (0x08000000) | WS_EX_TRANSPARENT (0x20)
    if ex_style & (0x80 | 0x08000000 | 0x20):
        return False
    # Owned windows only appear in Alt+Tab when WS_EX_APPWINDOW (0x40000) is set.
    if has_owner and not (ex_style & 0x40000):
        return False
    # Borderless topmost floating overlays (not taskbar app windows): e.g. Claude QuickWrite.
    has_frame = True if win_style is None else bool(win_style & (0x00C00000 | 0x00040000))  # WS_CAPTION | WS_THICKFRAME
    if (ex_style & 0x8) and not (ex_style & 0x40000) and not has_frame:
        return False
    # Explicit Claude QuickWrite guard: borderless or topmost bare "Claude" popup
    # (main Claude Desktop always has WS_CAPTION and is not WS_EX_TOPMOST).
    if label is not None:
        app, title = label
        if app.lower() == "claude" and title.strip().lower() in ("claude", "quick entry", "quickwrite"):
            if (ex_style & 0x8) or not has_frame:
                return False
    # Fully transparent layered window (alpha == 0).
    if (ex_style & 0x80000) and layered_alpha is not None and layered_alpha == 0:
        return False
    # Non-minimized tiny helper/dummy windows (e.g. 1x1 hidden hosts).
    if not iconic and size is not None and (size[0] < 60 or size[1] < 40):
        return False
    return True


def windows():
    """Switchable windows, most recently used first, as Alt+Tab lists them.

    EnumWindows walks the Z-order, which Windows updates on every activation
    (Alt+Tab, clicks, taskbar), so it doubles as the system MRU list.
    Minimized windows stay in the list, as they do in Alt+Tab.
    """
    found = []
    @WNDPROC
    def collect(hwnd, unused):
        handle = w.HWND(hwnd)
        if not user.IsWindowVisible(handle) or hwnd == user.GetShellWindow():
            return True
        pid = w.DWORD()
        user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        if pid.value == os.getpid() or not user.GetWindowTextLengthW(handle):
            return True
        style = user.GetWindowLongW(handle, -20)
        win_style = user.GetWindowLongW(handle, -16)
        has_owner = bool(user.GetWindow(handle, 4))
        layered_alpha = None
        if style & 0x80000:  # WS_EX_LAYERED
            a = ctypes.c_ubyte(255)
            flags = w.DWORD(0)
            if user.GetLayeredWindowAttributes(handle, None, ctypes.byref(a), ctypes.byref(flags)):
                if flags.value & 0x2 or a.value == 0:  # LWA_ALPHA or zero-alpha hidden Electron host
                    layered_alpha = int(a.value)
        iconic = bool(user.IsIconic(handle))
        rect = frame(hwnd)
        size = (rect[2] - rect[0], rect[3] - rect[1])
        label = window_label(hwnd)
        if not is_switchable_window(style, has_owner, win_style=win_style, layered_alpha=layered_alpha,
                                    size=size, iconic=iconic, label=label):
            return True
        cloaked = w.DWORD()
        ctypes.windll.dwmapi.DwmGetWindowAttribute(handle, 14, ctypes.byref(cloaked), 4)
        if not cloaked.value:
            found.append(hwnd)
        return True
    user.EnumWindows(collect, 0)
    return found


def choose_looked_at(layout, active, point, reach):
    """The window someone means when they look at a point and want another one than the active.

    layout: [(hwnd, rect)] from front to back. What is seen within reach of the gaze comes first,
    because eyes are never exact; then the window hidden right behind the active one; then the nearest.
    """
    def hit(x, y, skip=None):
        return next((h for h, (x0, y0, x1, y1) in layout if h != skip and x0 <= x < x1 and y0 <= y < y1), None)
    for ring in range(7):
        r = reach * ring / 6
        for turn in range(16 if ring else 1):
            seen = hit(point[0] + r * math.cos(turn * math.pi / 8), point[1] + r * math.sin(turn * math.pi / 8))
            if seen is not None and seen != active:
                return seen
    behind = hit(*point, skip=active)
    if behind is not None:
        return behind
    others = [(math.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1)), n, h)
              for n, (h, (x0, y0, x1, y1)) in enumerate(layout) if h != active]
    return min(others)[2] if others else None


def looked_at(point, scale=1.):
    """The window to switch to from the active one, or None when there is no other."""
    items = windows()
    active = user.GetForegroundWindow()
    if active not in items:     # a dialog belongs to its window
        active = user.GetAncestor(w.HWND(active), 3)
    layout = [(h, frame(h)) for h in items if not user.IsIconic(w.HWND(h))]
    return choose_looked_at(layout, active, point, 120 * scale)


def frame(hwnd):
    """Visible window bounds, without the invisible resize border."""
    rect = w.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(w.HWND(hwnd), 9, ctypes.byref(rect), ctypes.sizeof(rect)):
        user.GetWindowRect(w.HWND(hwnd), ctypes.byref(rect))
    return rect.left, rect.top, rect.right, rect.bottom


class WindowTrail:
    """Keep one Alt+Tab order while the user keeps swiping, and demote
    passed-through windows back behind the origin just like real Alt+Tab.

    The browse ends when the user changes apps externally or pauses for
    IDLE_RESET seconds after the last switch.
    """
    def __init__(self):
        self.order = []
        self.direction = None
        self.current = None
        self.origin = None
        self.passed = []
        self.pending = None
        self.last = None  # time of the last switch request

    def plan(self, items, source, direction, now=None):
        now = time.monotonic() if now is None else now
        if self.last is not None and now - self.last > IDLE_RESET:
            self.order, self.current, self.direction = [], None, None
            self.origin, self.passed, self.pending = None, [], None
        if self.pending:
            target, order, previous_direction = self.pending
            if source == target:
                self.activated(target, order, previous_direction)
            self.pending = None
        handles = list(items)
        if self.current != source or not self.order:
            # Snapshot Windows' MRU order once, like holding Alt. Activation
            # reorders Windows' list, but should not change this browse.
            # Either direction starts at the most recent other window.
            self.origin = source
            self.passed = []
            order = [source] + [h for h in handles if h != source]
        else:
            surviving = [h for h in self.order if h in handles]
            surviving.extend(h for h in handles if h not in surviving)
            if direction != self.direction:
                # First revisit the origin, then revisit intermediate windows
                # in the order in which the user saw them.
                order = [source] + [h for h in surviving if h != source]
            else:
                order = surviving
        if source not in order:
            order.insert(0, source)
        if len(order) < 2:
            return None, order
        return order[(order.index(source) + 1) % len(order)], order

    def demote_plan(self, source, target, handles):
        """If `source` was only passed through (< IDLE_RESET), return (source, anchor)
        so Windows' Z-order tucks `source` behind `anchor` (origin / earlier passed
        windows) instead of promoting a passed-through window to #2."""
        if self.current != source or self.origin is None or source == self.origin:
            return None
        alive = set(handles)
        chain = [self.origin] + list(self.passed)
        for anchor in reversed(chain):
            if anchor in alive and anchor != source and anchor != target:
                return source, anchor
        return None

    def record_demoted(self, source, target):
        if target == self.origin:
            self.passed = []
        elif source != self.origin and source not in self.passed:
            self.passed.append(source)

    def activated(self, target, order, direction):
        self.current, self.order, self.direction = target, order, direction
        self.pending = None

    def peek(self, items, source, direction, now=None):
        """Read-only preview of what plan() would choose, without mutating state."""
        clone = WindowTrail()
        clone.order = list(self.order)
        clone.direction = self.direction
        clone.current = self.current
        clone.origin = self.origin
        clone.passed = list(self.passed)
        clone.pending = self.pending
        clone.last = self.last
        target, _ = clone.plan(items, source, direction, now)
        return target


def demote_behind(hwnd, after_hwnd):
    """Move `hwnd` directly behind `after_hwnd` in Windows' Z-order without
    activating or moving either window (matching real Alt+Tab MRU ordering)."""
    if not hwnd or not after_hwnd or hwnd == after_hwnd:
        return False
    h, a = w.HWND(hwnd), w.HWND(after_hwnd)
    if not user.IsWindow(h) or not user.IsWindow(a):
        return False
    # Never cross the topmost / non-topmost Z-order bands.
    if (user.GetWindowLongW(h, -20) & 0x8) != (user.GetWindowLongW(a, -20) & 0x8):
        return False
    # SWP_NOACTIVATE (0x10) | SWP_NOMOVE (0x02) | SWP_NOSIZE (0x01)
    return bool(user.SetWindowPos(h, a, 0, 0, 0, 0, 0x0013))


def swipe_preview(trail, source, spatial=False):
    """Return ((left_app, left_title) or None, (right_app, right_title) or None)
    showing which app swipe-left and swipe-right will focus next."""
    items = windows()
    if not items:
        return None, None
    visible = set(items)
    if source and source not in visible:
        root = user.GetAncestor(w.HWND(source), 3)  # GA_ROOTOWNER
        if root in visible:
            source = root
    if spatial:
        layout = [(h, frame(h)) for h in items if not user.IsIconic(w.HWND(h))]
        left_hwnd = choose_spatial_window(layout, source, "left")
        right_hwnd = choose_spatial_window(layout, source, "right")
    else:
        t = trail if trail is not None else WindowTrail()
        left_hwnd = t.peek(items, source, -1)
        right_hwnd = t.peek(items, source, 1)
    return window_label(left_hwnd), window_label(right_hwnd)


def _rect_score(rect, point):
    """Edge distance to rect plus a light center tie-breaker for wide fields."""
    x, y = point
    dx = max(rect[0] - x, 0., x - rect[2])
    dy = max(rect[1] - y, 0., y - rect[3])
    cx, cy = (rect[0] + rect[2]) / 2., (rect[1] + rect[3]) / 2.
    return math.hypot(dx, dy) + .15 * math.hypot(cx - x, cy - y)


def choose_field(rects, current, gaze_point=None, recent=()):
    """Pick which editable field to focus when multiple fields exist.

    Without gaze, cycles (current + 1) % n. With rough gaze, jumps directly
    to the field nearest the gaze; if that field is already focused, walks
    outward to the next nearest unvisited field so nearby boxes can be cycled.
    """
    n = len(rects)
    if n == 0:
        return None
    if n == 1:
        return 0
    if gaze_point is None:
        return (current + 1) % n
    order = sorted(range(n), key=lambda i: _rect_score(rects[i], gaze_point))
    if order[0] != current:
        return order[0]
    skip = set(recent) | {current}
    for i in order[1:]:
        if i not in skip:
            return i
    return order[1]


def _uncovered(rect, higher_rects):
    """True if at least one interior sample point of rect is not covered by higher_rects."""
    x0, y0, x1, y1 = rect
    w_px, h_px = x1 - x0, y1 - y0
    if w_px < 40 or h_px < 40:
        return False
    for fx in (.2, .5, .8):
        for fy in (.2, .5, .8):
            px, py = x0 + fx * w_px, y0 + fy * h_px
            if not any(r[0] <= px <= r[2] and r[1] <= py <= r[3] for r in higher_rects):
                return True
    return False


def choose_spatial_window(items, source, swipe_direction):
    """Pick a window based on screen position relative to source.

    items: list of (hwnd, (left, top, right, bottom)) in Z-order (front to back),
           excluding minimized windows.
    swipe_direction: "right" picks a window on the RIGHT side;
                     "left" picks a window on the LEFT side.
    """
    src_rect = next((r for h, r in items if h == source), None)
    if src_rect is None:
        return None
    src_cx = (src_rect[0] + src_rect[2]) / 2.
    src_cy = (src_rect[1] + src_rect[3]) / 2.
    want_left = (swipe_direction == "left")

    visible_cands = []
    all_cands = []
    higher = []
    for z, (hwnd, rect) in enumerate(items):
        if hwnd == source:
            higher.append(rect)
            continue
        w_px, h_px = rect[2] - rect[0], rect[3] - rect[1]
        if w_px < 40 or h_px < 40:
            continue
        cx = (rect[0] + rect[2]) / 2.
        cy = (rect[1] + rect[3]) / 2.
        dx = (src_cx - cx) if want_left else (cx - src_cx)
        if dx >= 40.:
            score = dx + .35 * abs(cy - src_cy) + 25. * z
            all_cands.append((score, hwnd))
            if _uncovered(rect, higher):
                visible_cands.append((score, hwnd))
        higher.append(rect)
    pool = visible_cands or all_cands
    return min(pool)[1] if pool else None


class FocusActions:
    FIELD_CYCLE_RESET = 4.0

    def __init__(self):
        self.trail = WindowTrail()
        self.field_cycle = (0., None, [])  # (last_time, source_hwnd, visited_indices)
        module = comtypes.client.GetModule("UIAutomationCore.dll")
        self.ui = comtypes.client.CreateObject(module.CUIAutomation, interface=module.IUIAutomation)
        prop = self.ui.CreatePropertyCondition
        both = self.ui.CreateAndCondition
        # Web and Electron apps often expose text inputs as other control
        # types (Antigravity's chat box is a ComboBox), so also accept any
        # element with writable text. Requiring the Text pattern skips Win32
        # combo boxes, whose inner Edit is already matched.
        writable = both(both(prop(30043, True), prop(30046, False)), prop(30040, True))
        self.edits = self.ui.CreateOrCondition(prop(30003, 50004), writable)  # Edit, or writable text

    def activate(self, target, valid):
        """Bring a specific top-level window to the foreground (restoring if minimized)."""
        if not target or not user.IsWindow(w.HWND(target)):
            return "Window no longer available", None, False
        if not valid():
            return "Canceled", None, False
        if user.IsIconic(w.HWND(target)):
            user.ShowWindow(w.HWND(target), 9)  # SW_RESTORE
        user.SetForegroundWindow(w.HWND(target))
        if user.GetForegroundWindow() != target:
            try:
                self.ui.ElementFromHandle(target).SetFocus()
            except OSError:
                pass
        for _ in range(20):
            if user.GetForegroundWindow() == target or not valid():
                break
            time.sleep(.02)
        if user.GetForegroundWindow() == target:
            self.trail = WindowTrail()
            name = ctypes.create_unicode_buffer(120)
            user.GetWindowTextW(w.HWND(target), name, len(name))
            return f"Switched: {name.value[:45]}", frame(target), True
        return "Could not activate window", None, False

    def run(self, command, source, valid):
        """Returns (message, screen rectangle to highlight or None, succeeded)."""
        if isinstance(command, tuple) and command[0] == "activate":
            return self.activate(command[1], valid)
        if isinstance(command, tuple) and command[0] == "spatial":
            swipe_dir = command[1]
            all_hwnds = windows()
            visible_set = set(all_hwnds)
            def owner(hwnd):
                if not hwnd or hwnd in visible_set:
                    return hwnd
                root = user.GetAncestor(w.HWND(hwnd), 3)  # GA_ROOTOWNER
                return root if root in visible_set else hwnd
            source = owner(source)
            layout = [(h, frame(h)) for h in all_hwnds if not user.IsIconic(w.HWND(h))]
            target = choose_spatial_window(layout, source, swipe_dir)
            if not target:
                side_word = "left" if swipe_dir == "left" else "right"
                return f"No window on the {side_word}", None, False
            return self.activate(target, valid)
        if command in ("left", "right"):
            direction = -1 if command == "left" else 1
            items = windows()
            visible = set(items)
            def owner(hwnd):
                if not hwnd or hwnd in visible:
                    return hwnd
                root = user.GetAncestor(w.HWND(hwnd), 3)  # GA_ROOTOWNER
                return root if root in visible else hwnd
            source = owner(source)
            target, order = self.trail.plan(items, source, direction)
            demote = self.trail.demote_plan(source, target, items) if target else None
            returning = self.trail.current == source and self.trail.direction != direction
            if not target:
                return "No other window available", None, False
            if valid() and owner(user.GetForegroundWindow()) == source:
                self.trail.pending = (target, order, direction)
                self.trail.last = time.monotonic()
                if user.IsIconic(w.HWND(target)):
                    user.ShowWindow(w.HWND(target), 9)  # SW_RESTORE
                user.SetForegroundWindow(w.HWND(target))
                if owner(user.GetForegroundWindow()) == source:
                    try:
                        self.ui.ElementFromHandle(target).SetFocus()
                    except OSError:
                        pass
                for _ in range(20):
                    if owner(user.GetForegroundWindow()) == target or not valid():
                        break
                    time.sleep(.02)
                if owner(user.GetForegroundWindow()) == target:
                    if demote is not None:
                        demote_behind(*demote)
                        self.trail.record_demoted(source, target)
                    self.trail.activated(target, order, direction)
                    name = ctypes.create_unicode_buffer(120)
                    user.GetWindowTextW(w.HWND(target), name, len(name))
                    label = "Back to start" if returning else "Switched"
                    return f"{label}: {name.value[:45]}", frame(target), True
            return "Could not activate window", None, False
        gaze_point = None
        if isinstance(command, tuple) and command[0] == "field":
            gaze_point = command[1]
        root = self.ui.ElementFromHandle(source)
        matches = root.FindAll(4, self.edits)  # TreeScope_Descendants
        fields = []
        rects = []
        for i in range(matches.Length):
            item = matches.GetElement(i)
            if (item.CurrentIsEnabled and item.CurrentIsKeyboardFocusable and not item.CurrentIsOffscreen
                    and item.GetCurrentPropertyValue(30046) != True):
                b = item.CurrentBoundingRectangle
                fields.append(item)
                rects.append((b.left, b.top, b.right, b.bottom))
        if not fields:
            return "No editable field available", None, False
        focused = self.ui.GetFocusedElement()
        current = next((i for i, f in enumerate(fields) if focused and self.ui.CompareElements(f, focused)), -1)
        now = time.monotonic()
        last_t, last_src, visited = self.field_cycle
        if now - last_t > self.FIELD_CYCLE_RESET or last_src != source:
            visited = []
        index = choose_field(rects, current, gaze_point, visited)
        if not valid() or user.GetForegroundWindow() != source:
            return "Canceled: active window changed", None, False
        fields[index].SetFocus()
        if self.ui.CompareElements(self.ui.GetFocusedElement(), fields[index]):
            if index in visited:
                visited = [index]
            else:
                visited = visited + [index]
            self.field_cycle = (now, source, visited)
            return f"Field {index+1} / {len(fields)}", rects[index], True
        return "Could not focus field", None, False

