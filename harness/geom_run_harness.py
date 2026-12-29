import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""Dish size through the REAL run(): a fake camera renders a Faraday surface
whose wavelength follows the dispersion relation for the frequency being
driven, in a dish of known radius (50 mm, the fake camera's dish circle), with
a contrast hump in amplitude so the learner finds and holds it. The display's
mask is put on the dish's wall. Auto Scan hops 60 -> 90 Hz. Expect [GEOM] lines
once per answer, the used ones reading ~50 mm at both frequencies, and the
learner row's readout 'dish Ø ~100mm'.

    python3 harness/geom_run_harness.py [secs] [dwell]
"""
import sys, time, math, json, os, threading
import numpy as np
import tkinter as tk

RUN_SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
DWELL = sys.argv[2] if len(sys.argv) > 2 else "70"
R_MM, R_CAM = 50.0, 200.0          # the dish: 50 mm radius = 200 camera px
PPM = R_CAM / R_MM

_orig_init = tk.Tk.__init__
def _init(self, *a, **k):
    _orig_init(self, *a, **k); self.withdraw()
tk.Tk.__init__ = _init

sys.path.insert(0, (ROOT + "/build"))
sys.path.insert(0, (ROOT + ""))
import cv2
import cymatic_resonance_finder_hypergraph as hg

TMP = (ROOT + "/harness/tmp")
os.makedirs(TMP, exist_ok=True)
GEOM = f"{TMP}/geom_run.csv"
for p in ("geom_run.csv", "geom_map.json", "geom_dials.json"):
    try: os.remove(f"{TMP}/{p}")
    except FileNotFoundError: pass

def a_res(f):
    return 0.20 * (f / 60.0) ** 1.95

class FakeDriver:
    amp = 0.0; freq = 60.0; log = []; freq_log = []
    def __init__(self, freq=120.0, amp=0.0, **k): FakeDriver.freq = freq; FakeDriver.amp = amp
    def start(self): pass
    def stop(self): pass
    def set_amp(self, a, slew=None): FakeDriver.amp = float(a); FakeDriver.log.append((time.time(), float(a)))
    def set_freq(self, f): FakeDriver.freq = float(f); FakeDriver.freq_log.append((time.time(), float(f)))
    def set_partials(self, p): pass
    def set_note(self, f, a): pass
    partial_freqs = property(lambda self: [FakeDriver.freq])
    MAX_SUM = 0.85
hg.SineDriver = FakeDriver

class FakeCapture:
    H, W = 480, 640
    def __init__(self, *a, **k):
        self.r = 0.05; self.t0 = time.time(); self.last = time.time()
        self.rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(float)
        self.x, self.y = xx - self.W / 2, yy - self.H / 2
        self.dish = self.x ** 2 + self.y ** 2 < R_CAM ** 2
        self._f = None; self._h = None
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    def surface(self):
        f = FakeDriver.freq
        if f != self._f:                    # hexagons at k(f)
            k = 2 * math.pi / (hg.faraday_wavelength_mm(f) * PPM)
            self._h = sum(np.cos(k * (self.x * math.cos(a) + self.y * math.sin(a)))
                          for a in (0.3, 0.3 + 2 * math.pi / 3, 0.3 + 4 * math.pi / 3)) / 3
            self._f = f
        return self._h
    def level(self, amp):
        g = a_res(FakeDriver.freq)
        if amp < 0.5 * g: return 0.05 + 0.15 * amp / (0.5 * g)
        if amp > g + 0.16: return 0.10
        return 0.15 + 0.85 * math.exp(-((amp - g) / 0.06) ** 2)
    def read(self):
        now = time.time(); dt = now - self.last; self.last = now
        self.r += (self.level(FakeDriver.amp) - self.r) * min(1.0, dt / 1.5)
        breathe = 1.0 + 0.15 * math.sin(2 * math.pi * 1.3 * (now - self.t0))
        img = 110 + 110 * self.r * breathe * self.surface()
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
        s = 420 / 640.0                     # the mask on the dish's wall, in display coords
        self.cx, self.cy, self.radius = 320 * s, 240 * s, R_CAM * s
        self._scan_lo_var.set("60"); self._scan_hi_var.set("90")
        self._scan_step_var.set("30"); self._scan_dwell_var.set(DWELL)
        self.root.after(1500, self._toggle_autoscan)
hg.Display = DisplayHook

# The finder defaults these to the rig's own files in ~/Downloads (the learned
# policy, prefs, morph codex): throwaway ones here, gone before and after the
# run, so a harness never reads or trains the rig's.
POLICY, PREFS = f"{TMP}/geom_policy.npz", f"{TMP}/geom_prefs.json"
MORPH = f"{TMP}/geom_morph_codex.json"
THROWAWAY = (POLICY, PREFS, MORPH)
def clear_throwaway():
    for p in THROWAWAY:
        try: os.remove(p)
        except FileNotFoundError: pass
hg.PREFS_PATH = PREFS
sys.argv = ["x", "--nudge", "--freq", "60", "--cam", "0", "--control-port", "0",
            "--geometry-log", GEOM, "--dish-map", f"{TMP}/geom_map.json",
            "--note-dials", f"{TMP}/geom_dials.json", "--body", f"{TMP}/geom_body.json",
            "--amp-codex", f"{TMP}/geom_codex.json", "--midi-log", f"{TMP}/geom_notes.csv",
            "--map", f"{TMP}/geom_map.jsonl", "--locks", f"{TMP}/geom_locks.csv",
            "--profile", f"{TMP}/geom_profile.json", "--log-curve", f"{TMP}/geom_curve.csv",
            "--policy", POLICY, "--codex-file", MORPH]
clear_throwaway()
try:
    sys.argv.extend(["--barcode-log", ""])  # synthetic runs must not enter real history
    hg.main()
finally:
    clear_throwaway()

rows = list(open(GEOM))
print(f"\nHARNESS: {len(rows) - 1} geometry rows; freqs driven {[round(f) for _, f in FakeDriver.freq_log]}")
import csv
used = [r for r in csv.DictReader(open(GEOM)) if r["used"] == "1"]
for f in sorted({r["freq"] for r in used}):
    v = [float(r["r_mm"]) for r in used if r["freq"] == f]
    print(f"   {float(f):.0f} Hz: {len(v)} used answers, R median {np.median(v):.1f} mm (true {R_MM})")
print(f"   label: {hg._display_ref._geom_var.get()}")
