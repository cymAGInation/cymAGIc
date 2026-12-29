"""The pattern reading (pattern_lines.py) on every saved dish picture.
Its two marks came from the labelled 42 Hz pictures alone; the 12-16 climb, the
gallery photos (23-92 Hz) and the camera snapshots were not used to set them.

    python3 harness/pattern_lines_test.py
"""
import glob, os, sys
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pattern_lines import PatternLines
P, ok = PatternLines(), True


def check(name, files, low, high):
    global ok
    if not files:
        print(f"  {name:28} (no pictures here)"); return
    v = [P.read(cv2.imread(f))[0] for f in files]
    good = min(v) >= low and max(v) <= high
    ok &= good
    print(f"  {name:28} {min(v):.2f}-{max(v):.2f}  wanted {low}-{high}  {'right' if good else 'WRONG'}")


d = os.path.join(ROOT, "harness", "data", "dish_2026-12-14_42Hz")
g = lambda *a: sorted(glob.glob(os.path.join(*a)))
flip = {int(os.path.basename(f)[:3]): f for f in g(ROOT, "runs", "flip-20261216", "*.jpg")}
check("42 Hz empty", g(d, "flat_drive_off", "*")[::3], 0, 0.1)
check("42 Hz rings", g(d, "rings_amp0.146", "*")[::3], 0, 0.3)
check("42 Hz full pattern", g(d, "pattern_amp0.20", "*")[::3], 0.7, 1)
check("12-16 empty", [flip[k] for k in flip if k <= 30], 0, 0.1)
check("12-16 rings", [flip[k] for k in flip if 40 <= k <= 50], 0, 0.3)
check("12-16 full pattern", [flip[k] for k in flip if k >= 60], 0.7, 1)
check("gallery, every note", [f for f in g(os.path.expanduser("~/cymAGInation/photos/*/*.jpg")) if not f.endswith("_s.jpg")], 0.5, 1)
for f, low, high in (("2026-12-19_*_45.6Hz_amp0.0000.png", 0, 0.1), ("2026-12-18_154009_*.png", 0.5, 1)):
    for s in g(ROOT, "runs", "snapshots", f)[:1]:
        P.latest = None
        v = P.update(cv2.cvtColor(cv2.imread(s), cv2.COLOR_BGR2GRAY), 1188.6, 462.2, 365.7, 1.0, 0.0)["definition"]
        good = low <= v <= high; ok &= good
        print(f"  camera {os.path.basename(s)[:24]:21} {v:.2f}  wanted {low}-{high}  {'right' if good else 'WRONG'}")
print("PATTERN LINES TEST:", "passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
