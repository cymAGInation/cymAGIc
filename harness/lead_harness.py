import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""WATER LEADS (learner) harness: the real run() with a fake camera whose
resonance follows the f^1.95 law (60Hz at 0.20, 75 at 0.31, 90 at 0.44), a
lattice that flickers in proportion to a note's level and collapses past a
level, a pre-seeded dish map with those three goals (so the dish has a
scale to compose from), Send on, harmony mode, Water leads on, Dial off.

Expect: the learner holds 60Hz from the map; the harmony asks for an
interval (75 or 90) by an amount set by the arc; the dial lands it; after
the dwell the chord's root becomes the carrier (a hop through the same
path as typing a frequency), the learner re-finds the knee from the map,
and the next interval is dialed.

    python3 harness/lead_harness.py [secs] [dwell] [pct]
"""
import sys, time, math, json, os, threading
import numpy as np
import tkinter as tk

RUN_SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 360.0
DWELL = sys.argv[2] if len(sys.argv) > 2 else "60"
PCT = sys.argv[3] if len(sys.argv) > 3 else "15"
# "nosend" as the 4th argument: Send off and no MIDI port, music still on.
SEND = not (len(sys.argv) > 4 and sys.argv[4] == "nosend")

def a_res(f):
    return 0.20 * (f / 60.0) ** 1.95

_orig_init = tk.Tk.__init__
def _init(self, *a, **k):
    _orig_init(self, *a, **k); self.withdraw()
tk.Tk.__init__ = _init

sys.path.insert(0, (ROOT + "/build"))
sys.path.insert(0, (ROOT + ""))
import cv2
import cymatic_resonance_finder_hypergraph as hg
import nudge_controller as nc

TMP = (ROOT + "/harness/tmp")
os.makedirs(TMP, exist_ok=True)

# ── seed the dish map: three goals, each with rings below and a splash above ──
store = {}
for f in (60.0, 75.0, 90.0):
    m = nc.DishMap(0.0, 0.5)
    g = a_res(f)
    for _ in range(4):
        m.update(g, 0.85, definition=0.85, stillness=0.9, crisp=0.6)
        m.update(g - 0.01, 0.7, definition=0.75, stillness=0.9, crisp=0.5)
        m.update(g + 0.01, 0.7, definition=0.85, stillness=0.75, crisp=0.5)
    m.update(g - 0.08, 0.0, gone=True, definition=0.1, stillness=1.0)
    m.update(g + 0.10, 0.1, moving=True, definition=0.7, stillness=0.1)
    store[f"{f:.1f}"] = m.save_dict()
MAP = f"{TMP}/lead_map.json"
json.dump(store, open(MAP, "w"))
for p in ("lead_dials.json",):
    try: os.remove(f"{TMP}/{p}")
    except FileNotFoundError: pass

# ── stub the coil ──
class FakeDriver:
    amp = 0.0; freq = 60.0; log = []
    def __init__(self, freq=120.0, amp=0.0, **k): FakeDriver.freq = freq; FakeDriver.amp = amp
    def start(self): pass
    def stop(self): pass
    def set_amp(self, a): FakeDriver.amp = float(a); FakeDriver.log.append((time.time(), float(a)))
    def set_freq(self, f):
        FakeDriver.freq = float(f); FakeDriver.freq_log.append((time.time(), float(f)))
    def set_partials(self, p): pass
    MAX_SUM = 0.85
    note = (None, 0.0); note_log = []; freq_log = []
    def set_note(self, f, a):
        FakeDriver.note = (f, float(a)); FakeDriver.note_log.append((time.time(), f, float(a)))
hg.SineDriver = FakeDriver

# ── fake camera ──
class FakeCapture:
    def __init__(self, *a, **k):
        self.r = 0.05; self.t0 = time.time(); self.last = time.time()
        self.rng = np.random.default_rng(0)
        H, W = 480, 640
        yy, xx = np.mgrid[0:H, 0:W]
        pts = [(cx, cy) for cy in range(80, 420, 48) for cx in range(120, 540, 52)]
        self.lattice = np.zeros((H, W))
        for cx, cy in pts:
            self.lattice += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 9.0 ** 2)))
        self.lattice /= self.lattice.max()
        self.dish = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) < 200 ** 2
        self.waves = []
        for ang in (0.0, 0.8, 1.6, 2.4):
            kx, ky = 2 * math.pi / 80.0 * math.cos(ang), 2 * math.pi / 80.0 * math.sin(ang)
            self.waves.append(kx * xx + ky * yy)
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    SUSC = 1.0
    DESTROY_LEVEL = 0.55
    def note_level(self):
        f, a = FakeDriver.note
        return (a / FakeDriver.amp) if (f and FakeDriver.amp > 1e-6) else 0.0
    def level(self, amp):
        g = a_res(FakeDriver.freq)
        if self.note_level() >= self.DESTROY_LEVEL: return 0.08
        if amp < 0.5 * g: return 0.05 + 0.15 * amp / (0.5 * g)
        if amp > g + 0.16: return 0.10
        return 0.15 + 0.85 * math.exp(-((amp - g) / 0.06) ** 2)
    def read(self):
        now = time.time(); dt = now - self.last; self.last = now
        tgt = self.level(FakeDriver.amp)
        self.r += (tgt - self.r) * min(1.0, dt / 1.5)
        breathe = 1.0 + 0.15 * math.sin(2 * math.pi * 1.3 * (now - self.t0))
        lv = self.note_level()
        field = sum(np.sin(w + self.rng.uniform(0, 2 * math.pi)) for w in self.waves) / len(self.waves)
        flick = 1.0 + 1.2 * self.SUSC * lv * field
        img = 90 + 120 * self.r * breathe * self.lattice * flick
        img += self.rng.normal(0, 6 + 12 * (1 - self.r), img.shape)
        img = np.where(self.dish, img, 40)
        g = np.clip(img, 0, 255).astype(np.uint8)
        return True, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
cv2.VideoCapture = FakeCapture

def stopper():
    time.sleep(RUN_SECS)
    try: hg._display_ref._alive = False
    except Exception: pass
threading.Thread(target=stopper, daemon=True).start()

_orig_display = hg.Display
class DisplayHook(_orig_display):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); hg._display_ref = self
        self._dial_pct_var.set(PCT); self.dial_on.set(False)
        self._scan_dwell_var.set(DWELL)
        self._m_dish.set(True); self._m_send.set(SEND); self._m_mode.set("harmony")
        try: self._apply_music()
        except Exception as e: print("apply_music:", e)
hg.Display = DisplayHook

# The finder defaults these to the rig's own files in ~/Downloads (the learned
# policy, prefs, geometry log, morph codex): throwaway ones here, gone before
# and after the run, so a harness never reads or trains the rig's.
POLICY, PREFS = f"{TMP}/lead_policy.npz", f"{TMP}/lead_prefs.json"
GEOMETRY, MORPH = f"{TMP}/lead_geometry.csv", f"{TMP}/lead_morph_codex.json"
THROWAWAY = (POLICY, PREFS, GEOMETRY, MORPH)
def clear_throwaway():
    for p in THROWAWAY:
        try: os.remove(p)
        except FileNotFoundError: pass
hg.PREFS_PATH = PREFS
argv = ["x", "--nudge", "--freq", "60", "--cam", "0", "--control-port", "0", "--midi-mode", "harmony", "--dish-lead",
        "--note-dials", f"{TMP}/lead_dials.json", "--body", f"{TMP}/lead_body.json",
        "--amp-codex", f"{TMP}/lead_codex.json", "--dish-map", MAP,
        "--midi-log", f"{TMP}/lead_notes.csv", "--map", f"{TMP}/lead_map.jsonl",
        "--locks", f"{TMP}/lead_locks.csv", "--profile", f"{TMP}/lead_profile.json",
        "--log-curve", f"{TMP}/lead_curve.csv",
        "--policy", POLICY, "--geometry-log", GEOMETRY, "--codex-file", MORPH,
        # never the rig's own console log (~/Downloads/cymagic_finder.log); a
        # test that wants one passes --console-log <scratch file> in LEAD_ARGS
        "--console-log", ""]
if not SEND:
    argv.append("--no-midi")
argv.extend(os.environ.get("LEAD_ARGS", "").split())
sys.argv = argv
clear_throwaway()
try:
    sys.argv.extend(["--barcode-log", ""])  # synthetic runs must not enter real history
    hg.main()
finally:
    clear_throwaway()
t0 = FakeDriver.log[0][0] if FakeDriver.log else time.time()
print(f"\nHARNESS: {len(FakeDriver.freq_log)} set_freq calls: "
      + ", ".join(f"{t - t0:.0f}s->{f:.0f}Hz" for t, f in FakeDriver.freq_log))
print(f"HARNESS: {len(FakeDriver.note_log)} set_note calls")
for t, f, a in FakeDriver.note_log:
    print(f"   {t - t0:6.1f}s  note {f} amp {a:.4f}")
