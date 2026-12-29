"""The symmetry reading (symmetry.py) on real dish photos.

Mandalas and not-mandalas from the gallery. Jeff looked at 27.9, 45.5, 45.9, 32.1,
43.0 and 40.4 on 12-27 and agreed they are mandalas; 54.3 and 50.0 being ring-like
is an earlier call of his. The rest were picked by eye. The reading was chosen on
these photos, so this shows it still does what it did, not that it is right.

    python3 harness/symmetry_test.py
"""
import os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from symmetry import Symmetry
P = os.path.expanduser("~/cymAGInation/photos/")
GOOD = ["2026-12-18_145712/27.9", "2026-12-26_162020/45.9", "2026-12-15_154741/45.5", "2026-12-15_154741/32.1",
        "2026-12-18_145712/43.0", "2026-12-26_162020/46.2", "2026-12-18_145712/56.2", "2026-12-26_162020/37.4",
        "2026-12-18_145712/52.7", "2026-12-18_145712/43.7", "2026-12-26_162020/40.4"]
BAD = ["2026-12-18_145712/50.0", "2026-12-17_135317/54.3", "2026-12-18_145712/42.0", "2026-12-17_135317/45.6",
       "2026-12-18_145712/40.0", "2026-12-15_154741/42.1", "2026-12-26_162020/38.5", "2026-12-18_145712/38.0",
       "2026-12-26_162020/39.6"]
S, ok = Symmetry(), True
v = {}
for name, files in (("mandalas", GOOD), ("rings, stripes, jumbles", BAD)):
    v[name] = [S.read(cv2.imread(P + f + ".jpg"), 0.62)[0] for f in files if os.path.exists(P + f + ".jpg")]
    print(f"  {name:24} {len(v[name])} photos: " + " ".join(f"{x:.2f}" for x in v[name]))
g, b = v.values()
if g and b:
    ok &= min(g) >= S.CLEAR > max(b)
# Made up: an 8-petal star, the same star broken, an oval ring.
y, x = np.mgrid[:540, :540] - 270.0
r, a = np.hypot(x, y) / 270, np.arctan2(y, x)
star = 90 + 60 * np.cos(8 * a) * np.sin(9 * r)
broken = 90 + 60 * np.cos(8 * a + 3 * np.sin(1.7 * a + 5 * r) + 2 * np.cos(3 * a)) * np.sin(9 * r + 2 * np.sin(2.3 * a))
oval = 90 + 60 * np.cos(14 * np.hypot(x, 1.12 * y) / 270)
m = [S.read(np.clip(q, 0, 255).astype(np.uint8), 0.62)[0] for q in (star, broken, oval)]
print("  made up: star %.2f, broken star %.2f, oval rings %.2f" % tuple(m))
ok &= m[0] > 0.9 and m[1] < S.CLEAR and m[2] < S.CLEAR
# A look must be cheap enough for the finder's loop, and the average must wait for the drive.
g = np.random.default_rng(0).integers(0, 255, (1080, 1920), np.uint8)
S = Symmetry(); S.update(g, 960, 540, 400, 40.0, 0.2, 0.0)
t0 = time.perf_counter()
for i in range(1, 9):
    S.update(g, 960, 540, 400, 40.0, 0.2, 0.6 * i)
ms = (time.perf_counter() - t0) / 8 * 1000
ok &= ms < 25 and S.lately(40.0, 0.2, 4.8) is not None and S.lately(40.0, 0.21, 4.8) is None and S.lately(41.0, 0.2, 4.8) is None
print(f"  one look {ms:.1f} ms")
print("SYMMETRY TEST:", "passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
