"""modes.py: the dish's modes from the Bessel zeros, and the symmetry analysis
on the rig's own pictures (harness/data, cut from Jeff's screenshots of
2026-11-13). Nothing in modes.py was fitted to these pictures.
"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import modes
from scipy import special

# Textbook zeros of J_m': the sloshing mode (1,1) and the first ring mode.
assert abs(special.jnp_zeros(1, 1)[0] - 1.8412) < 1e-3 and abs(special.jnp_zeros(0, 1)[0] - 3.8317) < 1e-3
kR, allowed = modes.dish_modes(30)
assert abs(kR - 8.25) < 0.1 and [(m, n) for m, n, _ in allowed] == [(3, 2), (1, 3), (7, 1)]
kR, allowed = modes.dish_modes(60)
assert abs(kR - 14.6) < 0.1 and (5, 3) in [(m, n) for m, n, _ in allowed]
assert all(abs(j - kR) / kR <= 0.06 for _m, _n, j in allowed)

rng = np.random.default_rng(0)
sil = cv2.imread(os.path.join(HERE, "data", "dish_silent.png"), 0).astype(np.float32)
def read(name, hz):
    a = modes.ModeAnalyzer()
    g = cv2.imread(os.path.join(HERE, "data", f"dish_{name}.png"), 0).astype(np.float32)
    t = 0.0
    assert a.update(g, hz, 0.2, t, view=1) is None, "nothing before the silent dish"
    for _ in range(10):
        a.update(sil + rng.normal(0, 1, sil.shape), hz, 0.0, t, view=1); t += 0.1
    for _ in range(30):
        s = a.update(g + rng.normal(0, 1, g.shape), hz, 0.2, t, view=1); t += 0.5
    print(f"{name:10s} {a.status().split('|', 1)[1].strip()}")
    return s

half = read("half60", 60)
assert half["seen"][0][0] == 10 and half["seen"][0][2] == "(5,3)", "the half pattern is 10-fold: mode (5,3)"
full75 = read("full75", 75)
assert full75["seen"][0][0] == 10 and full75["seen"][0][2] == "(5,4)", "75 Hz is 10-fold: mode (5,4), the nearest allowed"
full30 = read("full30", 30)
assert {q for q, _s, _w in full30["seen"][:3]} & {6, 4}, "30 Hz shows 6- or 4-fold"
assert full30["named"][0][:2] == (3, 2), "30 Hz carries (3,2), the nearest allowed mode"
rings = read("rings30", 30)
assert rings["rings"] > 0.25 and all(why is None for _q, _s, why in rings["seen"][:2]), \
    "rings: the same all the way round, and the lamp; no dish mode"
assert max(sh for _m, _n, _j, sh in rings["named"]) < 0.04
print("Mode analysis checks passed")
