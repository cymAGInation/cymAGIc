import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""Drive the build's REAL run() with a synthetic camera and a stubbed coil.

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
    @property
    def partial_freqs(self): return [FakeDriver.freq]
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
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    def level(self, amp):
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
        img = 90 + 120 * self.r * breathe * self.lattice
        img += self.rng.normal(0, 6 + 25 * (1 - self.r), img.shape)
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
hg.Display = DisplayHook

STRAT = sys.argv[2] if len(sys.argv) > 2 else "--nudge"
# The finder defaults these to the rig's own files in ~/Downloads (the learned
# policy, prefs, geometry log, morph codex, note dials): throwaway ones here,
# gone before and after the run, so a harness never reads or trains the rig's.
TMP = (ROOT + "/harness/tmp")
POLICY, PREFS = f"{TMP}/real_run_policy.npz", f"{TMP}/real_run_prefs.json"
GEOMETRY, MORPH = f"{TMP}/real_run_geometry.csv", f"{TMP}/real_run_morph_codex.json"
DIALS = f"{TMP}/real_run_dials.json"
THROWAWAY = (POLICY, PREFS, GEOMETRY, MORPH, DIALS)
def clear_throwaway():
    for p in THROWAWAY:
        try: os.remove(p)
        except FileNotFoundError: pass
hg.PREFS_PATH = PREFS
argv = ["x", STRAT, "--freq", "60", "--cam", "0", "--control-port", "0", "--body", (ROOT + "/harness/tmp/test_body.json"), "--amp-codex", (ROOT + "/harness/tmp/test_codex.json"), "--dish-map", (ROOT + "/harness/tmp/test_map.json"), "--midi-log", (ROOT + "/harness/tmp/test_notes.csv"), "--midi-mode", "harmony",
        "--map", (ROOT + "/harness/tmp/test_map.jsonl"),
        "--locks", (ROOT + "/harness/tmp/test_locks.csv"),
        "--profile", (ROOT + "/harness/tmp/test_profile.json"),
        "--log-curve", (ROOT + "/harness/tmp/test_curve.csv"),
        "--policy", POLICY, "--geometry-log", GEOMETRY, "--codex-file", MORPH, "--note-dials", DIALS]
sys.argv = argv
clear_throwaway()
try:
    sys.argv.extend(["--barcode-log", ""])  # synthetic runs must not enter real history
    hg.main()
finally:
    clear_throwaway()
amps = [a for _, a in FakeDriver.log]
print(f"\nHARNESS: {len(FakeDriver.log)} set_amp calls; final driven amp {amps[-1]:.4f} (true peak {A_RES})")
