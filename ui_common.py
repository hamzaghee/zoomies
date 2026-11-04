r"""
Zoomies - what every layout shares: the palette, fonts, the ttk style sheet
and the little formatters the panels use to turn numbers into text.

Kept apart from app.py so a layout can import it without importing the
controller that imports the layout.
"""

import datetime
import tkinter as tk
from tkinter import ttk

# Same palette as the Ollama Monitor, so the two tools look like siblings.
BG = "#1e1e1e"
BG_PANEL = "#252526"
BG_FIELD = "#2d2d30"
FG = "#e0e0e0"
FG_DIM = "#9a9a9a"
ACCENT = "#4fc1ff"
BORDER = "#3a3d41"
OK_GREEN = "#6ac47a"
WARN = "#e0b050"
BAD = "#e06c75"

FONT = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 9, "bold")
FONT_MONO = ("Consolas", 9)

# Under the stripes of the part of a model that spilled into system RAM.
SPILL_BG = "#5a2a2e"
# How close to a card's budget its bar turns amber.
VRAM_NEAR_FULL = 512 * 1024 ** 2


class VramBar(tk.Canvas):
    """One card's memory, measured against what it really hands out.

    A ttk bar cannot draw this. It fills against one maximum, and both
    things that matter here sit past the end of it: Windows keeps back part
    of every card, so a card is full before its sticker size, and whatever
    spilled is in system RAM, so it is not in "used" at all. A card that
    had run out drew as a bar with room to spare.

    So the bar is scaled to the card's budget - the most it has been seen
    to hand out - and a spill is drawn on the end in red stripes, with the
    bar rescaled to hold both. A spilling bar is always full, and the
    striped share is how much of the model is running from RAM.
    """

    def __init__(self, parent, height):
        tk.Canvas.__init__(self, parent, height=height, bg=BG_FIELD,
                           highlightthickness=0, bd=0)
        self._value = None
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, used, budget, spilled=0):
        """Bytes. used None draws an empty bar. Redraws only on change:
        the panels call this five times a second."""
        value = (used, budget, spilled)
        if value != self._value:
            self._value = value
            self._draw()

    def _draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if not self._value or self._value[0] is None or width <= 1:
            return
        used, budget, spilled = self._value
        if not spilled:
            colour = WARN if budget - used < VRAM_NEAR_FULL else ACCENT
            edge = int(width * min(1.0, used / float(max(1, budget))))
            self.create_rectangle(0, 0, edge, height, fill=colour, width=0)
            return
        edge = int(width * used / float(used + spilled))
        self.create_rectangle(0, 0, edge, height, fill=BAD, width=0)
        self.create_rectangle(edge, 0, width, height, fill=SPILL_BG, width=0)
        # 45-degree stripes, each cut to the spilled part by hand: a canvas
        # has no clipping, and stipple patterns are unreliable on Windows.
        step = max(4, height)
        for x in range(edge - height, width, step):
            start, end = max(0, edge - x), min(height, width - x)
            if start < end:
                self.create_line(x + start, height - start, x + end,
                                 height - end, fill=BAD, width=2)
        self.create_line(edge, 0, edge, height, fill=BG, width=2)


def vram_text(gpu, gb, in_ram=" + %s GB in RAM"):
    """"12.3 / 15.4 GB usable" for a card row, budget and spill included.

    gpu: a metrics row with "budget" added by the controller. gb: the
    bytes-to-text formatter (vram.gb), passed in so this module need not
    import vram. "usable" only when the budget was measured: otherwise it
    is just the sticker figure, and calling that usable claims too much.
    A sleeping card is counted at what it holds, not the near-zero Windows
    shows for it while asleep, and says so."""
    vram = gpu["vram"]
    budget = gpu.get("budget") or vram
    measured = budget < vram - 64 * 1024 ** 2
    spilled = gpu.get("spilled") or 0
    return "%s / %s GB%s%s%s" % (gb(held(gpu)), gb(budget),
                                 " usable" if measured else "",
                                 ", asleep" if gpu.get("parked") else "",
                                 in_ram % gb(spilled) if spilled else "")


def held(gpu):
    """What a card holds: what is on it, plus what it parked while asleep
    (metrics.PARKED_MIN_BYTES) and gets back on the next request."""
    return gpu["used"] + (gpu.get("parked") or 0)


class PresetDialog(tk.Toplevel):
    """Name a preset and say what it is for.

    A plain askstring would do for the name, but the job it was measured
    for has to be stored with it rather than guessed from the name later -
    that guessing is what made "Long context" mean two different things.
    """

    def __init__(self, parent, title, blurb, intents, name="", intent="",
                 note=""):
        tk.Toplevel.__init__(self, parent)
        self.title(title)
        self.result = None
        self.configure(bg=BG)
        self.transient(parent)
        self.resizable(False, False)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        ttk.Label(body, text=blurb, style="Dim.TLabel", justify="left",
                  wraplength=380).pack(anchor="w", pady=(0, 10))

        ttk.Label(body, text="Name").pack(anchor="w")
        self._name = tk.StringVar(value=name)
        entry = ttk.Entry(body, textvariable=self._name, width=44)
        entry.pack(fill="x", pady=(0, 10))

        ttk.Label(body, text="What is it for?").pack(anchor="w")
        self._labels = {label: key for key, label in intents}
        self._intent = tk.StringVar(
            value=next((l for l, k in self._labels.items() if k == intent), ""))
        box = ttk.Combobox(body, textvariable=self._intent, state="readonly",
                           values=tuple(self._labels) + ("Nothing in particular",))
        box.pack(fill="x")
        ttk.Label(body, text="Sets what the form offers for this model.",
                  style="Off.TLabel").pack(anchor="w", pady=(2, 10))

        if note:
            ttk.Label(body, text=note, style="Warn.TLabel", justify="left",
                      wraplength=380).pack(anchor="w", pady=(0, 10))

        row = ttk.Frame(body)
        row.pack(fill="x")
        ttk.Button(row, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(row, text="Save", style="Go.TButton",
                   command=self._ok).pack(side="right", padx=(0, 8))
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        entry.focus_set()
        entry.selection_range(0, "end")
        self.grab_set()
        self.wait_window(self)

    def _ok(self):
        name = self._name.get().strip()
        if not name:
            return
        self.result = (name, self._labels.get(self._intent.get(), ""))
        self.destroy()


def fill_combo(box, values, grow=False, min_chars=6, max_chars=40):
    """Put values into a combobox, and make sure they can be read.

    A ttk Combobox is a fixed number of characters wide and its popup list
    inherits that width, so anything longer is silently cut off - which is
    how "Instruct (or non-thinking) mode" came to read "Instruct (or non-t".
    The popup is always widened to the longest value. grow widens the box
    itself too, for the layouts with room for it; the narrow one leaves the
    box as laid out and lets the popup do the talking.
    """
    values = tuple(values)
    box.configure(values=values)
    longest = max([len(str(v)) for v in values] or [0])
    if grow:
        box.configure(width=max(min_chars, min(longest + 1, max_chars)))
    try:
        popdown = box.tk.call("ttk::combobox::PopdownWindow", box)
        box.tk.call("%s.f.l" % popdown, "configure", "-width",
                    max(min_chars, longest + 1))
    except tk.TclError:
        pass                  # a Tk build that names its popup differently


def human_bytes(n):
    if not n:
        return "-"
    return "%.1f GB" % (n / 1024.0 ** 3)


def until(expires):
    """How long until an Ollama keep-alive runs out, as 12m or 1.5h."""
    if not expires:
        return "-"
    try:
        txt = expires.split(".")[0]
        when = datetime.datetime.fromisoformat(txt)
        secs = (when - datetime.datetime.now()).total_seconds()
        if secs <= 0:
            return "now"
        if secs < 3600:
            return "%dm" % round(secs / 60)
        return "%.1fh" % (secs / 3600)
    except (ValueError, TypeError):
        return "-"


def apply_style(root, px):
    """The dark ttk theme. px scales a 100%-display size to this display."""
    st = ttk.Style()
    st.theme_use("clam")        # the only built-in theme that lets us
                                # recolour everything on Windows
    st.configure(".", background=BG, foreground=FG, font=FONT,
                 fieldbackground=BG_FIELD, bordercolor=BORDER)
    st.configure("TFrame", background=BG)
    st.configure("Panel.TFrame", background=BG_PANEL)
    st.configure("TLabel", background=BG, foreground=FG)
    st.configure("Dim.TLabel", background=BG, foreground=FG_DIM)
    st.configure("Head.TLabel", background=BG, foreground=ACCENT,
                 font=FONT_BOLD)
    st.configure("Off.TLabel", background=BG, foreground="#5a5a5a")
    st.configure("Warn.TLabel", background=BG, foreground=WARN)
    st.configure("Bad.TLabel", background=BG, foreground=BAD)
    st.configure("Ok.TLabel", background=BG, foreground=OK_GREEN)
    st.configure("TButton", background=BG_FIELD, foreground=FG,
                 bordercolor=BORDER, focuscolor=BG, padding=(10, 4))
    st.map("TButton",
           background=[("active", "#3e3e42"), ("disabled", "#2a2a2a")],
           foreground=[("disabled", "#666666")])
    st.configure("Go.TButton", background="#0e639c", foreground="#ffffff",
                 font=FONT_BOLD, padding=(16, 6))
    st.map("Go.TButton",
           background=[("active", "#1177bb"), ("disabled", "#2a2a2a")],
           foreground=[("disabled", "#666666")])
    st.configure("TRadiobutton", background=BG, foreground=FG)
    st.map("TRadiobutton", background=[("active", BG)],
           foreground=[("disabled", "#666666")])
    st.configure("TCheckbutton", background=BG, foreground=FG)
    st.map("TCheckbutton", background=[("active", BG)])
    st.configure("TEntry", fieldbackground=BG_FIELD, foreground=FG,
                 insertcolor=FG, bordercolor=BORDER, padding=(4, 2))
    st.map("TEntry",
           fieldbackground=[("disabled", "#242427")],
           foreground=[("disabled", "#5a5a5a")],
           bordercolor=[("disabled", "#303034")])
    st.configure("TCombobox", fieldbackground=BG_FIELD, background=BG_FIELD,
                 foreground=FG, arrowcolor=FG, bordercolor=BORDER)
    st.map("TCombobox", fieldbackground=[("readonly", BG_FIELD)],
           foreground=[("disabled", "#666666")])
    st.configure("Treeview", background=BG_PANEL, fieldbackground=BG_PANEL,
                 foreground=FG, bordercolor=BORDER,
                 rowheight=px(22))
    st.configure("Treeview.Heading", background=BG_FIELD, foreground=ACCENT,
                 font=FONT_BOLD)
    st.map("Treeview", background=[("selected", "#094771")],
           foreground=[("selected", "#ffffff")])
    st.configure("TLabelframe", background=BG, bordercolor=BORDER)
    st.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                 font=FONT_BOLD)
    st.configure("TSeparator", background=BORDER)
    st.configure("Zoom.Horizontal.TProgressbar",
                 background=ACCENT, troughcolor=BG_FIELD,
                 bordercolor=BORDER, lightcolor=ACCENT,
                 darkcolor=ACCENT, thickness=px(12))
    st.configure("TNotebook", background=BG, bordercolor=BORDER,
                 tabmargins=(2, 4, 2, 0))
    st.configure("TNotebook.Tab", background=BG_FIELD,
                 foreground=FG_DIM, padding=(14, 5))
    st.map("TNotebook.Tab",
           background=[("selected", BG_PANEL)],
           foreground=[("selected", ACCENT)])

    root.option_add("*TCombobox*Listbox.background", BG_FIELD)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", "#094771")


def backend_names(preferred=()):
    """Every registered backend, with these named ones first.

    The two layouts used to hardcode their own pair, so a backend added to
    the registry appeared nowhere and looked broken - there was simply no
    button to select it. Each layout keeps the order it already had and any
    newcomer lands at the end, so adding a backend needs no layout change.
    """
    import backends
    names = [n for n in preferred if n in backends.REGISTRY]
    names += [n for n in backends.REGISTRY if n not in names]
    return names
