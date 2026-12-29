import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""SCAN harness: Auto Scan with the learner, short dwell, 55-65 Hz in 5 Hz steps. the real run() with a fake camera whose lattice flickers in
proportion to a note's level, and collapses past a level. Drive the build's REAL run() with a synthetic camera and a stubbed coil.

Everything else is real: argparse defaults, Tk Display (withdrawn), TDA
worker + GUDHI, StabilityScorer, the main loop, the --nudge wiring. The fake
camera renders a lattice of blobs whose contrast follows a hump of the
amplitude the finder is currently driving, with a 1.5 s lag, so there is a
real resonance to find at amp 0.30.
"""
import sys, os, time, math, random, threading
import numpy as np
import tkinter as tk

RUN_SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
PCT = sys.argv[3] if len(sys.argv) > 3 else "15"
A_RES = 0.30

_orig_init = tk.Tk.__init__
def _init(self, *a, **k):
    _orig_init(self, *a, **k); self.withdraw()
tk.Tk.__init__ = _init

sys.path.insert(0, (ROOT + "/build"))
sys.path.insert(0, (ROOT + ""))
import cv2
import cymatic_resonance_finder_hypergraph as hg

# ── stub the coil ──
class FakeDriver:
    amp = 0.0; freq = 60.0; log = []
    def __init__(self, freq=120.0, amp=0.0, **k): FakeDriver.freq = freq; FakeDriver.amp = amp
    def start(self): pass
    def stop(self): pass
    def set_amp(self, a): FakeDriver.amp = float(a); FakeDriver.log.append((time.time(), float(a)))
    def set_freq(self, f): FakeDriver.freq = float(f)
    def set_partials(self, p): pass
    MAX_SUM = 0.85
    note = (None, 0.0); note_log = []
    def set_note(self, f, a):
        FakeDriver.note = (f, float(a)); FakeDriver.note_log.append((time.time(), f, float(a)))
hg.SineDriver = FakeDriver

# ── fake camera: contrast of a blob lattice follows a lagged hump of amp ──
class FakeCapture:
    def __init__(self, *a, **k):
        self.r = 0.05; self.t0 = time.time(); self.last = time.time()
        self.rng = np.random.default_rng(0)
        H, W = 480, 640
        yy, xx = np.mgrid[0:H, 0:W]
        # hexagonal-ish lattice of blobs inside the dish
        pts = [(cx, cy) for cy in range(80, 420, 48) for cx in range(120, 540, 52)]
        self.lattice = np.zeros((H, W))
        for cx, cy in pts:
            self.lattice += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 9.0 ** 2)))
        self.lattice /= self.lattice.max()
        self.dish = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) < 200 ** 2
        self.stopped = False
        # spatially coherent flicker basis (wavelength ~80 px, 4 directions)
        self.waves = []
        for ang in (0.0, 0.8, 1.6, 2.4):
            kx, ky = 2 * math.pi / 80.0 * math.cos(ang), 2 * math.pi / 80.0 * math.sin(ang)
            self.waves.append(kx * xx + ky * yy)
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    SUSC = 1.0            # extra motion per unit level (level = note amp / carrier amp)
    DESTROY_LEVEL = 0.55  # a note this loud (relative) erases the pattern
    def note_level(self):
        f, a = FakeDriver.note
        return (a / FakeDriver.amp) if (f and FakeDriver.amp > 1e-6) else 0.0
    def level(self, amp):
        if self.note_level() >= self.DESTROY_LEVEL: return 0.08
        if amp < 0.15: return 0.05 + 0.15 * amp / 0.15
        if amp > A_RES + 0.16: return 0.10
        return 0.15 + 0.85 * math.exp(-((amp - A_RES) / 0.06) ** 2)
    def read(self):
        now = time.time(); dt = now - self.last; self.last = now
        tgt = self.level(FakeDriver.amp)
        self.r += (tgt - self.r) * min(1.0, dt / 1.5)
        # lattice contrast follows the level; a little breathing so the
        # persistence "oscillates" as the real scorer expects; plus noise
        breathe = 1.0 + 0.15 * math.sin(2 * math.pi * 1.3 * (now - self.t0))
        # the note: per-frame random modulation of the lattice, so the motion
        # sensor (min over lags of the gain-matched difference) sees it
        lv = self.note_level()
        field = sum(np.sin(w + self.rng.uniform(0, 2 * math.pi)) for w in self.waves) / len(self.waves)
        flick = 1.0 + 1.2 * self.SUSC * lv * field
        img = 90 + 120 * self.r * breathe * self.lattice * flick
        img += self.rng.normal(0, 6 + 12 * (1 - self.r), img.shape)
        img = np.where(self.dish, img, 40)
        g = np.clip(img, 0, 255).astype(np.uint8)
        return True, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
cv2.VideoCapture = FakeCapture

# ── run for RUN_SECS then close the (withdrawn) window ──
def stopper():
    time.sleep(RUN_SECS)
    try: hg._display_ref._alive = False
    except Exception: pass
threading.Thread(target=stopper, daemon=True).start()

_orig_display = hg.Display
class DisplayHook(_orig_display):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); hg._display_ref = self
        self._scan_lo_var.set("55"); self._scan_hi_var.set("65")
        self._scan_step_var.set("5"); self._scan_dwell_var.set(PCT)   # PCT reused as the dwell, seconds
        self._toggle_autoscan()
hg.Display = DisplayHook

STRAT = sys.argv[2] if len(sys.argv) > 2 else "--nudge"
# The finder defaults these to the rig's own files in ~/Downloads (the learned
# policy, prefs, geometry log, morph codex): throwaway ones here, gone before
# and after the run, so a harness never reads or trains the rig's.
TMP = (ROOT + "/harness/tmp")
POLICY, PREFS = f"{TMP}/scan_policy.npz", f"{TMP}/scan_prefs.json"
GEOMETRY, MORPH = f"{TMP}/scan_geometry.csv", f"{TMP}/scan_morph_codex.json"
THROWAWAY = (POLICY, PREFS, GEOMETRY, MORPH)
def clear_throwaway():
    for p in THROWAWAY:
        try: os.remove(p)
        except FileNotFoundError: pass
hg.PREFS_PATH = PREFS
argv = ["x", STRAT, "--freq", "60", "--cam", "0", "--control-port", "0", "--note-dials", (ROOT + "/harness/tmp/test_dials.json"), "--body", (ROOT + "/harness/tmp/test_body.json"), "--amp-codex", (ROOT + "/harness/tmp/test_codex.json"), "--dish-map", (ROOT + "/harness/tmp/test_map.json"), "--midi-log", (ROOT + "/harness/tmp/test_notes.csv"), "--midi-mode", "harmony",
        "--map", (ROOT + "/harness/tmp/test_map.jsonl"),
        "--locks", (ROOT + "/harness/tmp/test_locks.csv"),
        "--profile", (ROOT + "/harness/tmp/test_profile.json"),
        "--log-curve", (ROOT + "/harness/tmp/test_curve.csv"),
        "--policy", POLICY, "--geometry-log", GEOMETRY, "--codex-file", MORPH]
sys.argv = argv
clear_throwaway()
try:
    sys.argv.extend(["--barcode-log", ""])  # synthetic runs must not enter real history
    hg.main()
finally:
    clear_throwaway()
amps = [a for _, a in FakeDriver.log]
print(f"\nHARNESS: {len(FakeDriver.log)} set_amp calls; final driven amp {amps[-1]:.4f} (true peak {A_RES})")
print(f"HARNESS: {len(FakeDriver.note_log)} set_note calls; final note {FakeDriver.note}")
for t, f, a in FakeDriver.note_log:
    print(f"   {t - FakeDriver.note_log[0][0]:6.1f}s  note {f} amp {a:.4f}  level {a / max(amps[-1], 1e-6):.2f}")
