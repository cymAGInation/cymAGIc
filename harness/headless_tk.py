"""A stand-in `tkinter` so the real run() can execute with no window server
(the agents' sandbox aborts inside Tk's own init). Variables hold real values,
widgets accept everything and do nothing, and `after` callbacks never fire.

    import headless_tk; headless_tk.install()     # before importing the finder

Only for harnesses. It proves the program's logic, not how the window looks.
"""
import sys
import types


class _Var:
    def __init__(self, master=None, value=None, name=None):
        self._v = value
    def get(self):
        return self._v
    def set(self, v):
        self._v = v
    def trace_add(self, *a, **k):
        return "t"
    def trace(self, *a, **k):
        return "t"


class StringVar(_Var):
    def __init__(self, master=None, value="", name=None):
        super().__init__(master, value)
    def get(self):
        return "" if self._v is None else str(self._v)


class BooleanVar(_Var):
    def __init__(self, master=None, value=False, name=None):
        super().__init__(master, value)
    def get(self):
        return bool(self._v)


class IntVar(_Var):
    def __init__(self, master=None, value=0, name=None):
        super().__init__(master, value)
    def get(self):
        return int(self._v)


class DoubleVar(_Var):
    def __init__(self, master=None, value=0.0, name=None):
        super().__init__(master, value)
    def get(self):
        return float(self._v)


class _Widget:
    """Answers any method with a no-op; sizes are a plausible window's."""
    def __init__(self, *a, **k):
        self._text = k.get("text", "")
        self._cfg = dict(k)
    def __getattr__(self, name):
        if name.startswith("winfo_"):
            big = {"winfo_screenwidth": 2560, "winfo_screenheight": 1440}
            return lambda *a, **k: big.get(name, 800)
        if name == "get":
            var = self._cfg.get("textvariable")
            return (var.get if var is not None else (lambda *a, **k: ""))
        if name == "curselection":
            return lambda *a, **k: ()
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: _Widget()
    def __getitem__(self, key):
        return self._cfg.get(key, _Widget())
    def __setitem__(self, key, value):
        self._cfg[key] = value
    def __bool__(self):
        return True
    def __iter__(self):
        return iter(())
    def __call__(self, *a, **k):
        return _Widget()
    def cget(self, key):
        return self._cfg.get(key, "")
    def config(self, *a, **k):
        self._cfg.update(k)
    configure = config
    def after(self, *a, **k):
        return "after#0"
    def after_cancel(self, *a, **k):
        pass
    def update(self):
        pass
    def update_idletasks(self):
        pass
    def mainloop(self, *a, **k):
        pass
    def destroy(self):
        pass


class Tk(_Widget):
    pass


class _TclError(Exception):
    pass


def _photo(*a, **k):
    return _Widget()


def install():
    """Put the stand-in in sys.modules. Call before importing the finder."""
    tk = types.ModuleType("tkinter")
    for name in ("Label", "Entry", "Frame", "Button", "Checkbutton", "OptionMenu",
                 "Scale", "Radiobutton", "Listbox", "Toplevel", "Canvas", "Menu",
                 "Scrollbar", "Text", "LabelFrame", "PanedWindow", "Spinbox",
                 "Message", "Menubutton"):
        setattr(tk, name, type(name, (_Widget,), {}))
    tk.Tk = Tk
    tk.Misc = _Widget
    tk.StringVar, tk.BooleanVar = StringVar, BooleanVar
    tk.IntVar, tk.DoubleVar = IntVar, DoubleVar
    tk.TclError = _TclError
    tk.PhotoImage = _photo
    for name, val in (("END", "end"), ("LEFT", "left"), ("RIGHT", "right"),
                      ("TOP", "top"), ("BOTTOM", "bottom"), ("BOTH", "both"),
                      ("X", "x"), ("Y", "y"), ("W", "w"), ("E", "e"), ("N", "n"),
                      ("S", "s"), ("NORMAL", "normal"), ("DISABLED", "disabled"),
                      ("HORIZONTAL", "horizontal"), ("VERTICAL", "vertical")):
        setattr(tk, name, val)
    ttk = types.ModuleType("tkinter.ttk")
    ttk.Combobox = type("Combobox", (_Widget,), {})
    ttk.Style = type("Style", (_Widget,), {})
    tk.ttk = ttk
    fd = types.ModuleType("tkinter.filedialog")
    fd.askopenfilename = lambda *a, **k: ""
    tk.filedialog = fd
    mb = types.ModuleType("tkinter.messagebox")
    mb.showerror = mb.showinfo = mb.showwarning = lambda *a, **k: None
    tk.messagebox = mb
    sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk,
                        "tkinter.filedialog": fd, "tkinter.messagebox": mb})
    # ImageTk binds a real Tk photo; there is none here.
    try:
        from PIL import ImageTk
        ImageTk.PhotoImage = _photo
    except ImportError:
        pass


class FakeMidiOut:
    """A MIDI output that records instead of talking to CoreMIDI."""
    def __init__(self, name="fake"):
        self.name = name
        self.sent = []
    def send(self, msg):
        self.sent.append(msg)
    def close(self):
        pass


def fake_midi(hg):
    """Route the finder's port opening to FakeMidiOut; returns the list of opened
    ports. rtmidi cannot reach the MIDI server from the sandbox."""
    ports = []
    def _open(name=None, **k):
        p = FakeMidiOut(name or "fake")
        ports.append(p)
        return p
    hg.mido.open_output = _open
    hg.mido.get_output_names = lambda: []
    return ports
