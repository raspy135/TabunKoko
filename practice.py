"""Practice: click, switch windows and scroll by eye, each one for real on a stage of its own.

Nothing here is a simulation. The same hints, the same held key and the same arrow keys do the
work; this only puts up something to aim at and notices when it worked.
"""
import time
import tkinter as tk
from ctypes import wintypes as w

from focus_actions import choose_looked_at, frame, user
from ui_widgets import ACCENT, ACCENT_INK, ui_font

STEPS = ("click", "switch", "scroll")
STAGE, INK, SOFT = "#d6d6da", "#141416", "#55555e"     # light, like most desktops: pupils stay as usual
PLAIN, EDGE, GOOD = "#f6f6f8", "#a9a9b2", "#22a55b"
# Where the buttons are, as shares of the screen, and how large in px at 100%. The first is the one to hit.
ROUNDS = (
    {"size": (230, 84), "at": ((.30, .55), (.52, .55), (.74, .55))},
    {"size": (130, 46), "at": ((.66, .66), (.52, .50), (.66, .50), (.80, .50), (.52, .66), (.80, .66))},
)
LINES, GOAL = 90, 45    # of the text to scroll
PAUSE = .8              # s to see that it worked before the next one
MISSES = 2              # this often beside the button: say that calibrating again may help


def button_boxes(number, screen, scale):
    """The buttons of a round as (x0, y0, x1, y1) from the top left corner of the screen."""
    width, height = screen[2] - screen[0], screen[3] - screen[1]
    bw, bh = (v * scale for v in ROUNDS[number]["size"])
    return [(x * width - bw / 2, y * height - bh / 2, x * width + bw / 2, y * height + bh / 2)
            for x, y in ROUNDS[number]["at"]]


def touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class Practice:
    def __init__(self, root, t, key, screen, scale, by_hint, scrolling, clear, on_end):
        """t: texts; by_hint(): was this click made with a letter? scrolling(): do the arrow keys scroll now?
        clear(): take hints away; on_end(): called once when it is over."""
        self.t, self.key, self.screen, self.scale = t, key, screen, scale
        self.by_hint, self.scrolling, self.clear, self.on_end = by_hint, scrolling, clear, on_end
        self.step, self.round, self.misses, self.next_at = None, 0, 0, None
        self.boxes, self.windows, self.order, self.wanted = [], [], [], None
        self.panes, self.text = [], None
        self.ended = False
        x0, y0, x1, y1 = screen
        self.size = x1 - x0, y1 - y0
        self.win = tk.Toplevel(root, bg=STAGE)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.geometry(f"{self.size[0]}x{self.size[1]}+{x0}+{y0}")
        self.canvas = tk.Canvas(self.win, bg=STAGE, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.click)
        self.win.update_idletasks()
        self.win.focus_force()
        self.go("click")

    # ── what is on the stage ──
    def px(self, value):
        return round(value * self.scale)

    def say(self, title, line, note=""):
        """The heading: which step, what to do, and a smaller line that may change."""
        c, mid, top = self.canvas, self.size[0] / 2, self.size[1] * .10
        c.delete("head")
        if self.step in STEPS:
            gap = self.px(18)
            for i in range(len(STEPS)):
                x, r = mid + (i - 1) * gap, self.px(4)
                c.create_oval(x - r, top - r, x + r, top + r, outline="", tags="head",
                              fill=INK if i <= STEPS.index(self.step) else EDGE)
        c.create_text(mid, top + self.px(40), text=title, font=ui_font(28, "bold", display=True), fill=INK, tags="head")
        c.create_text(mid, top + self.px(92), text=line, font=ui_font(17), fill=INK, justify="center", tags="head")
        c.create_text(mid, top + self.px(130), text=note, font=ui_font(12), fill=SOFT, justify="center", tags=("head", "note"))

    def note(self, text):
        self.canvas.itemconfigure("note", text=text)

    def go(self, step):
        self.clear()
        self.step, self.next_at, self.misses = step, None, 0
        self.canvas.delete("all")
        self.boxes = []
        for win in self.windows:
            win.destroy()
        self.windows, self.order, self.wanted = [], [], None
        for pane in self.panes:
            pane.destroy()
        self.panes, self.text = [], None
        getattr(self, "show_" + step)()
        x, y = self.size[0] - self.px(36), self.size[1] - self.px(64)
        if step != "done":
            self.canvas.create_text(x, y, text=self.t("pr_skip"), font=ui_font(11), fill=SOFT, anchor="e", tags="skip")

    def show_click(self):
        self.say(self.t("pr_click"), self.t("pr_click_how", key=self.key), self.t("pr_click_again", key=self.key))
        self.boxes = button_boxes(self.round, self.screen, self.scale)
        for i in range(len(self.boxes)):
            self.draw_button(i)

    def draw_button(self, i, done=False):
        x0, y0, x1, y1 = self.boxes[i]
        tag, aim = f"b{i}", i == 0
        self.canvas.delete(tag)
        fill, ink = (GOOD, "#ffffff") if done else (ACCENT, ACCENT_INK) if aim else (PLAIN, SOFT)
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=INK if aim else EDGE, width=self.px(1.5), tags=tag)
        label = "✓" if done else self.t("pr_here" if aim else "pr_other")
        self.canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=label, fill=ink, tags=tag,
                                font=ui_font(15 if self.round == 0 else 11, "bold" if aim else "normal"))

    def show_switch(self):
        self.say(self.t("pr_switch"), self.t("pr_switch_how", key=self.key))
        width, height = self.size
        w_win, h_win = round(width * .36), round(height * .46)
        places = ((.44, .40, "pr_win_b", "#cfe3fb"), (.20, .30, "pr_win_a", "#fbeecb"))     # the last one is in front
        for x, y, name, colour in places:
            win = tk.Toplevel(self.win, bg=colour)
            win.title(self.t(name))
            win.attributes("-topmost", True)
            win.resizable(False, False)
            win.protocol("WM_DELETE_WINDOW", self.end)
            win.geometry(f"{w_win}x{h_win}+{self.screen[0] + round(x * width)}+{self.screen[1] + round(y * height)}")
            tk.Label(win, text=self.t(name), font=ui_font(20, "bold", display=True), bg=colour, fg=INK).pack(expand=True)
            win.update_idletasks()
            self.windows.append(win)
        self.order = [self.handle(win) for win in reversed(self.windows)]
        self.windows[-1].lift()
        self.windows[-1].focus_force()
        self.round = 0

    def show_scroll(self):
        self.say(self.t("pr_scroll"), self.t("pr_scroll_how", key=self.key), self.t("pr_scroll_hold"))
        width, height = self.size
        for x, aim in ((.14, False), (.53, True)):
            box = tk.Frame(self.win, bg=ACCENT if aim else EDGE)
            self.panes.append(box)
            box.place(x=round(x * width), y=round(.30 * height), width=round(.33 * width), height=round(.56 * height))
            text = tk.Text(box, font=ui_font(12), bg=PLAIN, fg=INK if aim else SOFT, relief="flat", bd=0, cursor="arrow",
                           highlightthickness=0, padx=self.px(22), pady=self.px(16), spacing3=self.px(5), wrap="none")
            edge = self.px(4 if aim else 1)
            text.pack(fill="both", expand=True, padx=edge, pady=edge)
            for n in range(1, LINES + 1):
                goal = aim and n == GOAL
                line = self.t("pr_goal") if goal else self.t("pr_line" if aim else "pr_line_other", n=n)
                text.insert("end", line + "\n", "goal" if goal else "")
            text.tag_configure("goal", background=ACCENT, foreground=ACCENT_INK, font=ui_font(13, "bold"))
            text.configure(state="disabled")
            if aim:
                self.text = text
        self.win.focus_force()

    def show_done(self):
        self.say(self.t("pr_done"), self.t("pr_done_more", key=self.key))
        mid, y, bw, bh = self.size[0] / 2, self.size[1] * .55, self.px(230) / 2, self.px(64) / 2
        self.boxes = [(mid - bw, y - bh, mid + bw, y + bh)]
        self.canvas.create_rectangle(*self.boxes[0], fill=ACCENT, outline=INK, width=self.px(1.5))
        self.canvas.create_text(mid, y, text=self.t("pr_close"), fill=ACCENT_INK, font=ui_font(13, "bold"))

    # ── what the user does ──
    def click(self, event):
        skip = self.canvas.bbox("skip")
        pad = self.px(10)
        if skip and skip[0] - pad <= event.x <= skip[2] + pad and skip[1] - pad <= event.y <= skip[3] + pad:
            return self.advance()
        hit = next((i for i, (x0, y0, x1, y1) in enumerate(self.boxes) if x0 <= event.x <= x1 and y0 <= event.y <= y1), None)
        if self.step == "done":
            return self.end() if hit == 0 else None
        if self.step != "click" or self.next_at is not None or hit is None:
            return
        if not self.by_hint():
            self.note(self.t("pr_by_mouse", key=self.key))
        elif hit == 0:
            self.draw_button(0, done=True)
            self.worked()
        else:
            self.note(self.t("pr_wrong", key=self.key))

    def hints(self, rects):
        """Letters appeared there. None of them on the button, and again: the eyes are read wrongly."""
        if self.step != "click" or self.next_at is not None:
            return
        left, top = self.screen[:2]
        aim = self.boxes[0]
        aim = aim[0] + left, aim[1] + top, aim[2] + left, aim[3] + top
        if any(touches(aim, r) for r in rects):
            return
        self.misses += 1
        self.note(self.t("pr_far" if self.misses >= MISSES else "pr_click_again", key=self.key))

    def look(self, point, scale):
        """The practice window to switch to. None while another step is on."""
        if self.step != "switch" or self.next_at is not None:
            return None
        active = user.GetForegroundWindow()
        self.wanted = choose_looked_at([(h, frame(h)) for h in self.order], active, point, 120 * scale)
        return self.wanted

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        if self.next_at is not None:
            if now >= self.next_at:
                self.advance()
        elif self.step == "switch":
            active = user.GetForegroundWindow()
            if active in self.order:
                self.order.sort(key=lambda h: h != active)
            if self.wanted is not None and active == self.wanted:
                self.wanted = None
                self.round += 1
                if self.round == 2:
                    self.worked()
                else:       # there and back again
                    self.say(self.t("pr_switch"), self.t("pr_switch_back", key=self.key))
        elif self.step == "scroll" and self.scrolling() and self.text.dlineinfo(f"{GOAL}.0") is not None:
            self.worked()

    def worked(self):
        self.say(self.t("pr_good"), "")
        self.next_at = time.monotonic() + PAUSE

    def advance(self):
        if self.step == "click" and self.round + 1 < len(ROUNDS) and self.next_at is not None:
            self.round += 1
            return self.go("click")
        later = STEPS.index(self.step) + 1
        self.go(STEPS[later] if later < len(STEPS) else "done")

    def end(self):
        if not self.ended:
            self.ended = True
            self.clear()
            self.win.destroy()      # and the windows that belong to it
            self.on_end()

    @staticmethod
    def handle(win):
        return user.GetAncestor(w.HWND(win.winfo_id()), 2)
