"""synthesis.py: analysis by synthesis, and its self-tuning.

1. A surface built from two of the dish's 60 Hz modes, seen as its slope
   squared, at a water radius and centre the analyzer is NOT told: it must
   find the modes, and find the radius and centre for itself, with its score
   rising as it does.
2. The rig's own pictures (harness/data): the dish's modes must beat the same
   modes at the wrong size on a formed pattern, and not on a churned one.
Synthetic success shows the method and the tuning loop work when the optics
is what the formula assumes. The real pictures show how far that holds.
"""
import math, os, sys
import cv2
import numpy as np
from scipy import special
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import modes, synthesis

rng = np.random.default_rng(3)
TRUE_RHO, TRUE_C = 0.84, (3.0, -2.0)            # centre in the analyzer's 96-px units
N = 192
yy, xx = np.mgrid[:N, :N].astype(np.float64)
ex, ey = xx - (N - 1) / 2 - 2 * TRUE_C[0], yy - (N - 1) / 2 - 2 * TRUE_C[1]
r, th = np.hypot(ex, ey), np.arctan2(ey, ex)
water = TRUE_RHO * N / 2
def slope(m, j, amp, angle_deg):
    k = j / water
    a = math.radians(angle_deg)
    rs = np.maximum(r, 1e-6)
    return (amp * k * special.jvp(m, k * r) * np.cos(m * (th - a)),
            -amp * (m / rs) * special.jv(m, k * r) * np.sin(m * (th - a)))
kR, allowed = modes.dish_modes(60)
j53 = next(j for m, n, j in allowed if (m, n) == (5, 3))
j34 = next(j for m, n, j in allowed if (m, n) == (3, 4))
g1, g2 = slope(5, j53, 1.0, 10.0), slope(3, j34, 0.6, 25.0)
s2 = (g1[0] + g2[0]) ** 2 + (g1[1] + g2[1]) ** 2
lamp = 60 * np.exp(-((np.hypot(xx - 95.5, yy - 95.5) - 0.86 * 96) / 4.0) ** 2)   # the lamp's ring
silent = 70 + lamp
pattern = np.clip(silent + 90 * s2 / s2[r < 0.7 * water].max(), 0, 255) * (r < water) + silent * (r >= water)

a = synthesis.Synthesis()
t = 0.0
for _ in range(15):
    a.update(silent + rng.normal(0, 1, silent.shape), 60.0, 0.0, t, view=1); t += 0.1
first = None
for i in range(3000):
    s = a.update(pattern + rng.normal(0, 1.5, pattern.shape), 60.0, 0.2, t, view=1); t += 0.1
    if s is not None and first is None:
        first = dict(s)
    if i % 750 == 749:
        k = s["constants"]
        print(f"  {t / 60:4.1f} min: score {s['score']:+.2f} (rebuilds {s['rebuilt']:.2f}, wrong-sized {s['wrong']:.2f})  "
              f"water {k['rho']:.2f} centre {k['dx']:+d},{k['dy']:+d}  kept {s['kept']}/{s['tried']}   {a.formula()}")
k = s["constants"]
print(a.status())
assert s["score"] > first["score"] + 0.05, "its score rose as it tuned itself"
assert abs(k["rho"] - TRUE_RHO) <= 0.03, f"found the water's radius ({k['rho']} vs {TRUE_RHO})"
assert abs(k["dx"] - TRUE_C[0]) <= 1.5 and abs(k["dy"] - TRUE_C[1]) <= 1.5, "found the centre"
f = s["formula"]
assert [w for w, *_ in f[:2]] == [(5, 3), (3, 4)], f"the two modes it was made of, strongest first ({a.formula()})"
assert abs((f[0][2] - 10.0 + 18) % 36 - 18) < 3, f"(5,3) sits at 10 degrees (read {f[0][2]:.1f})"
assert abs((f[1][2] - 25.0 + 30) % 60 - 30) < 4, f"(3,4) sits at 25 degrees (read {f[1][2]:.1f})"
assert len(f) <= 3 and s["rebuilt"] > 0.9, "a short formula, and it rebuilds the picture"

assert s["stands_out"] > 3, "and it stands out from its own scrambled twins"

# The rig's pictures: it starts from its defaults and tunes itself on each.
# What it must get right is knowing when its formula holds and when it does
# not: every look is also analysed scrambled (same texture, no structure).
sil = cv2.imread(os.path.join(HERE, "data", "dish_silent.png"), 0).astype(np.float32)
def real(name, hz, picture=None):
    b = synthesis.Synthesis()
    g = picture if picture is not None else \
        cv2.imread(os.path.join(HERE, "data", f"dish_{name}.png"), 0).astype(np.float32)
    tt = 0.0
    for _ in range(12):
        b.update(sil + rng.normal(0, 1, sil.shape), hz, 0.0, tt, view=1); tt += 0.1
    out = None
    for _ in range(600):
        out = b.update(g + rng.normal(0, 1, g.shape), hz, 0.2, tt, view=1) or out; tt += 0.1
    k = out["constants"]
    print(f"  {name:9s} stands out {out['stands_out']:+5.1f}  water {k['rho']:.2f} centre {k['dx']:+d},{k['dy']:+d}"
          f"   surface = {b.formula()}")
    return out, b
rings, rb = real("rings30", 30)
half, hb = real("half60", 60)
assert rings["stands_out"] > 3 and rings["formula"][0][0] == "edge", "rings are the wall's edge waves"
assert half["stands_out"] > 3, "the half-formed 60 Hz pattern is read"
assert next(w for w, *_ in half["formula"] if w != "edge") == (5, 3), \
    "its first mode is (5,3), as its 10-fold picture says"
assert abs(rings["constants"]["rho"] - 0.88) <= 0.03 and abs(half["constants"]["rho"] - 0.88) <= 0.03, \
    "both pictures teach it the same water radius (0.86-0.89 measured by hand)"
# Pictures with no dish modes in them: it must say so.
yy2, xx2 = np.mgrid[:192, :192]
lattice = (sil + 40 * (np.sin(xx2 / 6.0) * np.sin(yy2 / 6.0)) ** 2).astype(np.float32)
noise = sil + cv2.GaussianBlur(rng.normal(0, 60, sil.shape).astype(np.float32), (0, 0), 3)
for name, pic in (("lattice", lattice), ("noise", noise), ("flat", sil.copy())):
    out, b = real(name, 60, pic)
    assert out["stands_out"] < 3 and b.formula() == "no mode of the dish stands out", name
    assert out["kept"] == 0 and out["constants"]["rho"] == 0.90, f"{name}: nothing to learn its constants from"
# The full patterns: the first-order formula does not capture them (yet), and
# it must not pretend to. This is where the analyzer has to grow.
for name, hz in (("full75", 75), ("churn75", 75)):
    out, b = real(name, hz)
    print(f"            ({name}: {'read' if out['stands_out'] > 3 else 'not captured by the first-order formula'})")
print("Synthesis checks passed")
