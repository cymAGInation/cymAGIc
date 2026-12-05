"""faraday.py: the dispersion relation, and the reading on the rig's own pictures.

harness/data/dish_*.png are the dish cut from Jeff's screenshots of 2026-11-13
(192 px, the mask circle filling the frame): the silent dish, rings at 30 Hz
(he called them about 30% definition), a half-formed pattern at 60 Hz, a full
one at 75 Hz. Nothing in faraday.py was fitted to those calls.
"""
import os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import faraday

# Deep-water capillary limit: wavelength = (2 pi sigma/rho / f^2)^(1/3).
for f in (200.0, 400.0):
    want = 1000 * (2 * np.pi * faraday.SIGMA_RHO / f ** 2) ** (1 / 3)
    assert abs(faraday.wavelength_mm(f, 50) - want) / want < 0.03
# Gravity limit: wavelength = g / (2 pi f^2).
assert abs(faraday.wavelength_mm(1.0, 5000) - 1000 * 9.81 / (2 * np.pi)) < 20
assert faraday.faraday_mm(60) > faraday.edge_mm(60) > faraday.faraday_mm(60) / 2
assert abs(faraday.faraday_mm(60) - 8.6) < 0.1          # the finder's own [GEOM] line: 8.60 mm

rng = np.random.default_rng(0)
def read(name, hz):
    r = faraday.FaradayReader()
    sil = cv2.imread(os.path.join(HERE, "data", "dish_silent.png"), 0).astype(np.float32)
    g = cv2.imread(os.path.join(HERE, "data", f"dish_{name}.png"), 0).astype(np.float32)
    assert r.update(sil, hz, 0.0, view=1) is None, "no reading before the silent dish is known"
    for _ in range(12):
        r.update(np.clip(sil + rng.normal(0, 1, sil.shape), 0, 255), hz, 0.0, view=1)
    for _ in range(60):
        s = r.update(np.clip(g + rng.normal(0, 1, g.shape), 0, 255), hz, 0.2, view=1)
    return s, r

silent, _ = read("silent", 60)
rings, rr = read("rings30", 30)
half, _ = read("half60", 60)
full, rf = read("full75", 75)
print(f"definition: silent {silent['definition']:.2f}  rings {rings['definition']:.2f}  "
      f"half {half['definition']:.2f}  full {full['definition']:.2f}")
assert silent["definition"] < 0.05
assert 0.1 < rings["definition"] < 0.4 and rings["edge"] > rings["faraday"], "rings are edge waves"
assert "edge waves" in rr.status()
assert rings["definition"] < half["definition"] < full["definition"]
assert half["definition"] > 0.5 and full["definition"] > 0.7
assert abs(rings["peak_mm"] - rings["edge_mm"] / 2) < 0.6, "ring bands sit half an edge wavelength apart"
assert abs(full["peak_mm"] - full["faraday_mm"] / 2) < 0.4, "the pattern's bands sit half a Faraday wavelength apart"
_, moved = read("full75", 75)
moved.update(np.zeros((192, 192), np.float32), 75, 0.2, view=2)
assert moved.latest is None, "a moved mask needs the silent dish again"
print("Faraday physics checks passed")
