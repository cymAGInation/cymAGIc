"""Does the braid stay itself, follow the water, and give way when the pattern really changes?

    python3 harness/braid_test.py
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from braid import Braid

N = 420
y, x = np.mgrid[:N, :N] - (N - 1) / 2
R, TURN = np.hypot(x, y) / (N / 2), np.arctan2(y, x)


def flower(arms, rings, angle=0.0, seed=0, scale=1.0):
    """A pattern of rings and arms, not quite even, so that it can be told whether it has turned."""
    r, a = R / scale, TURN - angle
    r = r * (1 + .05 * np.cos(a - .4))
    lines = np.exp(-(np.sin(arms * a / 2) * r * 2.4 * 6) ** 2) * (r > .22) + sum(np.exp(-((r - k) / .022) ** 2) for k in rings)
    pic = 40 + 120 * np.clip(lines, 0, 1) * (r < .88)
    return (pic + np.random.default_rng(seed).normal(0, 4, r.shape)).clip(0, 255).astype(np.uint8)


def play(braid, pictures, start=0.0, fps=8):
    """Feed pictures; the times it was woven anew."""
    return [k / fps + start for k, p in enumerate(pictures) if braid.look_at(p, k / fps + start)]


class BraidTest(unittest.TestCase):
    def test_still_water_keeps_one_braid(self):
        b = Braid()
        self.assertEqual(play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(120))), [0.])
        rows = np.concatenate(b.strands())
        play(b, [flower(8, (.25, .5, .75), seed=999)], 15)
        self.assertLess(np.percentile(np.hypot(*(np.concatenate(b.strands()) - rows)[:, :2].T), 95), 1.0)

    def test_turning_water_carries_it_along(self):
        """A sixth of a turn in 12 s: the same braid, and every point of it has turned by as much."""
        b = Braid()
        play(b, (flower(5, (.3, .55, .8), seed=k) for k in range(8)))
        weave, before, hues = b.weaves, np.concatenate(b.strands())[:, :2] - 239.5, list(b.hues)
        end = np.pi / 3
        self.assertEqual(play(b, (flower(5, (.3, .55, .8), end * k / 96, seed=k) for k in range(97)), 1.), [])
        play(b, (flower(5, (.3, .55, .8), end, seed=k) for k in range(16)), 13.2)
        self.assertEqual((b.weaves, b.hues), (weave, hues))
        after = np.concatenate(b.strands())[:, :2] - 239.5
        r = np.hypot(*before.T)
        turned = np.angle(np.exp(1j * (np.arctan2(after[:, 0], after[:, 1]) - np.arctan2(before[:, 0], before[:, 1]))))[r > 50]
        print(f"turned {np.degrees(end):.0f} degrees: the braid turned {np.degrees(np.median(turned)):.1f} (most of it {np.degrees(np.percentile(turned, 10)):.0f} to {np.degrees(np.percentile(turned, 90)):.0f})")
        self.assertLess(abs(np.median(turned) - end), .06)

    def test_its_crossings_stay_apart(self):
        b = Braid()
        play(b, (flower(5, (.3, .55, .8), .9 * k / 96, seed=k) for k in range(97)))
        length = np.hypot(*np.diff(b.X, axis=1).transpose(2, 0, 1)).sum(1)
        self.assertGreater(np.percentile(length, 5), 5)
        self.assertLess(b._crowded() - b.crowd, .1)

    def test_another_pattern_is_another_braid(self):
        b = Braid()
        play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(40)))
        hues = set(b.hues)
        anew = play(b, (flower(5, (.4, .8), seed=k) for k in range(56)), 5.)
        self.assertGreaterEqual(len(anew), 1)
        self.assertLess(anew[0], 5 + 4)                        # soon
        self.assertGreater(anew[-1], 5)
        self.assertTrue(hues & set(b.hues))                    # and a colour is handed on
        self.assertEqual(play(b, (flower(5, (.4, .8), seed=k) for k in range(80)), 12.2), [])      # then it lasts

    def test_a_passing_splash_does_not_undo_it(self):
        b = Braid()
        play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(40)))
        splash = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (N, N)), (0, 0), 6)
        splash = (90 + 60 * splash / splash.std()).clip(0, 255).astype(np.uint8)
        self.assertEqual(play(b, [splash] * 3 + [flower(8, (.25, .5, .75), seed=k) for k in range(60)], 5.), [])

    def test_flat_water_lets_go(self):
        b = Braid()
        play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(24)))
        play(b, (np.random.default_rng(k).normal(60, 3, (N, N)).clip(0, 255).astype(np.uint8) for k in range(80)), 3.)
        self.assertIsNone(b.X)
        self.assertEqual(b.strands(), [])


if __name__ == "__main__":
    unittest.main()
