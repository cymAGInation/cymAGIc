"""The [GEOM] wavelength must read the ripples, not the lamp.

Before 2026-10-23 a brightness gradient or meniscus glow put the radial
spectrum's peak on the window's edge (q_min), so the logged wavelength sat at
the same 0.85 R at every frequency. This drives the real
DishGeometry.wavelength_px on synthetic dishes, no rig I/O.

Run: python3 harness/wavelength_lighting_test.py
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT)]
_cache = tempfile.TemporaryDirectory(prefix="cymagic-wl-")
os.environ["MPLCONFIGDIR"] = _cache.name
import cymatic_resonance_finder_hypergraph as hg

S, R = 192, 90
CX = CY = S / 2
YY, XX = np.mgrid[:S, :S]
RHO = np.hypot(XX - CX, YY - CY)
LIGHTS = {
    "clean": 0.0,
    "gradient": 0.0015 * (XX + YY),
    "meniscus": 1.5 * np.exp(-((RHO - R) / 10) ** 2) + 0.6 * (RHO / R) ** 2,
}


def dish(pattern, light, seed=0):
    rng = np.random.default_rng(seed)
    img = 0.35 + 0.1 * pattern + light + 0.02 * rng.standard_normal((S, S))
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return hg.apply_mask(u8, hg.make_mask(S, S, CX, CY, R))


class WavelengthLightingTests(unittest.TestCase):
    def test_wavelength_survives_lighting(self):
        g = hg.DishGeometry()
        for lam in (6, 10, 16, 24):
            k = 2 * np.pi / lam
            squares = np.cos(k * XX) + np.cos(k * YY)
            for name, light in LIGHTS.items():
                got = g.wavelength_px(dish(squares, light), CX, CY, R)
                self.assertIsNotNone(got, f"{lam}px {name}")
                self.assertLess(abs(got - lam) / lam, 0.06, f"{lam}px {name}: {got:.1f}")

    def test_hexagons(self):
        g = hg.DishGeometry()
        k = 2 * np.pi / 14
        hexes = sum(np.cos(k * (np.cos(a) * XX + np.sin(a) * YY))
                    for a in (0, 2 * np.pi / 3, 4 * np.pi / 3))
        for name, light in LIGHTS.items():
            got = g.wavelength_px(dish(hexes, light), CX, CY, R)
            self.assertIsNotNone(got, name)
            self.assertLess(abs(got - 14) / 14, 0.06, f"{name}: {got:.1f}")

    def test_lamp_alone_is_no_reading(self):
        g = hg.DishGeometry()
        for name, light in LIGHTS.items():
            self.assertIsNone(g.wavelength_px(dish(0 * XX, light), CX, CY, R), name)


if __name__ == "__main__":
    try:
        unittest.main()
    finally:
        _cache.cleanup()
