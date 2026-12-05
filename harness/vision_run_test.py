"""The real finder loop (headless) with the vision (live_fit.py) running on
the rig's own pictures: the silent dish while the tone is off, the 30 Hz
pattern from 2026-12-04's snapshots once Find is pressed. Rig files, prefs,
the console log and the remote control are all kept out of it.

Checks that the vision measures the lamp, reads the water, writes [VISION]
lines and draws its panel, with no error; saves the last panel drawn.

    python3 harness/vision_run_test.py [secs] [panel.png]
"""
import json, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, ROOT)
SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
PANEL = sys.argv[2] if len(sys.argv) > 2 else None

lines = []
class Tee:
    def __init__(self, out):
        self.out, self.buf, self.t0 = out, "", time.time()
    def write(self, s):
        self.out.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            lines.append((time.time() - self.t0, line))
        return len(s)
    def flush(self):
        self.out.flush()
sys.stdout = Tee(sys.stdout)

import headless_tk
headless_tk.install()
import cv2
import cymatic_resonance_finder_hypergraph as hg
headless_tk.fake_midi(hg)

SNAP = os.path.join(ROOT, "runs", "snapshots")
SILENT = cv2.imread(os.path.join(SNAP, "2026-12-04_021808_45Hz_amp0.0000.png"))
PATTERN = [cv2.imread(os.path.join(SNAP, f"2026-12-04_02272{i}_30Hz_amp0.1345.png")) for i in (0, 1)]
assert SILENT is not None and all(p is not None for p in PATTERN), "the 12-04 snapshots"


class FakeDriver:
    amp = 0.0; freq = 30.0
    def __init__(self, freq=30.0, amp=0.0, **k): FakeDriver.freq = freq; FakeDriver.amp = amp
    def start(self): pass
    def stop(self): pass
    def set_amp(self, a): FakeDriver.amp = float(a)
    def set_freq(self, f): FakeDriver.freq = float(f)
    def set_partials(self, p): pass
    def set_note(self, f, a): pass
    MAX_SUM = 0.85
hg.SineDriver = FakeDriver


class FakeCapture:
    def __init__(self, *a, **k): self.n = 0
    def isOpened(self): return True
    def set(self, *a): pass
    def get(self, *a): return 0
    def release(self): pass
    def read(self):
        self.n += 1
        time.sleep(1 / 30.0)
        if FakeDriver.amp <= 0:
            return True, SILENT.copy()
        return True, PATTERN[self.n % 2].copy()
cv2.VideoCapture = FakeCapture

panels = []
_orig_display = hg.Display
class DisplayHook(_orig_display):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); hg._display_ref = self
    def show_neural(self, pil_img):
        panels.append(pil_img)
        del panels[:-1]
        return super().show_neural(pil_img)
hg.Display = DisplayHook

TMP = os.path.join(HERE, "tmp", "vision_run")
os.makedirs(TMP, exist_ok=True)
PREFS = os.path.join(TMP, "prefs.json")
# Jeff's mask and dish size, so the crop is the rig's own
json.dump({"mask": {"cx": 0.569047619047619, "cy": 0.4915254237288136, "r": 0.22380952380952382},
           "dish_mm": 67.0}, open(PREFS, "w"))
hg.PREFS_PATH = PREFS


def script():
    t0 = sys.stdout.t0
    while time.time() - t0 < 8.0:
        time.sleep(0.2)
    print("VISION-TEST --> find")
    hg._display_ref._on_find(True)
    while time.time() - t0 < SECS:
        time.sleep(0.2)
    hg._display_ref._alive = False
threading.Thread(target=script, daemon=True).start()

sys.argv = ["x", "--nudge", "--freq", "30", "--cam", "0", "--midi-mode", "loops", "--no-midi",
            "--control-port", "0", "--console-log", "", "--barcode-log", "",
            "--note-dials", f"{TMP}/dials.json", "--body", f"{TMP}/body.json",
            "--amp-codex", f"{TMP}/codex.json", "--dish-map", f"{TMP}/map.json",
            "--midi-log", f"{TMP}/notes.csv", "--map", f"{TMP}/map.jsonl",
            "--locks", f"{TMP}/locks.csv", "--profile", f"{TMP}/profile.json",
            "--log-curve", f"{TMP}/curve.csv", "--policy", f"{TMP}/policy.npz",
            "--geometry-log", f"{TMP}/geometry.csv", "--codex-file", f"{TMP}/morph.json"]
try:
    hg.main()
finally:
    sys.stdout = sys.stdout.out

vis = [l for t, l in lines if "[VISION]" in l]
print(f"\nVISION RUN: {len(vis)} [VISION] lines")
for l in vis[-4:]:
    print("  ", l.strip()[:240])
if PANEL and panels:
    panels[-1].save(PANEL)
    print("   panel saved:", PANEL)
assert vis, "the vision wrote [VISION] lines"
assert not any("stopped on an error" in l or "failed on the water" in l for t, l in lines), "no vision error"
assert not [l for t, l in lines if l.startswith("Traceback")], "no traceback"
print("VISION RUN: checks passed")
