"""Does the sway follow water that rocks in a known way, and keep quiet when there is nothing to follow?

    python3 harness/sway_test.py
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from braid import Braid
from sway import Sway, at_moment

N = 480
y, x = np.mgrid[:N, :N] - (N - 1) / 2
R, A = np.hypot(x, y), np.arctan2(y, x)
FAR = 5.0                                   # px the ring goes out and back


def water(moment, seed=0):
    """A ring that breathes, and eight arms: the even ones light up at moment 0, the odd ones half a rock later."""
    line = lambda d: np.exp(-(d / 3.) ** 2)
    ring = line(R - 120 - FAR * np.sin(moment)) + line(R - 200)
    arms = sum(line(R * np.sin((A - k * np.pi / 4 + np.pi) % (2 * np.pi) - np.pi)) * (np.cos(A - k * np.pi / 4) > 0) * (R > 40) * (R < 200)
               * (.5 + .5 * (-1) ** k * np.cos(moment)) for k in range(8))
    return (40 + 120 * np.clip(ring + arms, 0, 1) + np.random.default_rng(seed).normal(0, 4, R.shape)).clip(0, 255).astype(np.uint8)


def watch(moments, start=0):
    b, s = Braid(), Sway()
    for k, m in enumerate(moments):
        pic = water(m, start + k)
        b.look_at(pic, k / 8)
        s.add(pic, k / 8)
    return b, s


class SwayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moments = np.cumsum(np.random.default_rng(3).choice([2.2, 4.4], 80))      # as a camera catches it: jumping about
        cls.b, cls.s = watch(cls.moments)
        cls.found = cls.s.work_out(cls.b.X)
        cls.at = np.concatenate(cls.b.strands())[:, :2]

    def waves(self):
        """The reading at 24 moments: the ring's way out (px), the light of the even arms and of the odd ones."""
        rows, p = self.s.read(self.at), self.at - (N - 1) / 2
        r, a = np.hypot(*p.T), np.arctan2(p[:, 0], p[:, 1])
        ring, arm = abs(r - 120) < 12, (r > 140) & (r < 185) & (abs(np.sin(4 * a)) < .25)
        odd = np.rint(a / (np.pi / 4)).astype(int) % 2 == 1
        out = []
        for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            go, light = at_moment(rows, t)
            out.append(((go * p / r[:, None]).sum(1)[ring].mean(), light[arm & ~odd].mean(), light[arm & odd].mean()))
        return np.array(out).T

    def test_it_follows_the_rock(self):
        self.assertTrue(self.found)
        ring, even, odd = self.waves()
        print(f"the ring goes {np.ptp(ring):.1f} px out and back (truly {2 * FAR:.0f}); arms' light {even.min():.2f} to {even.max():.2f}, the others {odd.min():.2f} to {odd.max():.2f}")
        self.assertGreater(np.ptp(ring), .55 * 2 * FAR)
        self.assertLess(np.ptp(ring), 1.2 * 2 * FAR)
        self.assertGreater(min(np.ptp(even), np.ptp(odd)), .5)
        self.assertLess(np.corrcoef(even, odd)[0, 1], -.9)                          # one set lights up as the other fades
        self.assertLess(abs(np.corrcoef(ring, even)[0, 1]), .4)                     # and the ring is a quarter rock off

    def test_readings_stay_in_step(self):
        before = self.waves()
        for k in range(30):
            self.s.add(water(self.moments[-1] + 2.2 * k, 500 + k), 10 + k / 8)
        self.assertTrue(self.s.work_out(self.b.X))
        after = self.waves()
        for a, b in zip(before, after):
            self.assertGreater(np.corrcoef(a, b)[0, 1], .95)

    def test_still_water_has_no_sway(self):
        b, s = watch(np.zeros(50), 900)
        self.assertFalse(s.work_out(b.X))
        self.assertIsNone(s.read(self.at))

    def test_another_tone_starts_afresh(self):
        b, s = watch(self.moments[:40], 100)
        self.assertTrue(s.work_out(b.X))
        was = s.version
        s.forget()
        self.assertIsNone(s.read(self.at))
        self.assertGreater(s.version, was)                                          # so the page hears of it
        self.assertFalse(s.work_out(b.X))


if __name__ == "__main__":
    unittest.main()
