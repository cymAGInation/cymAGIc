"""Over and under from the water (updown.py): python3 harness/updown_test.py"""
import os
import sys
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import braid
import updown
from braid_test import flower, play

HZ = 41.5


def surface():
    y, x = np.mgrid[:480, :480] - 239.5
    r, t = np.hypot(x, y), np.arctan2(y, x)
    return np.cos(5 * t + .4) * np.sin(r / 19.) + .6 * np.cos(2 * t - 1) * np.cos(r / 23.)


def swinging(u, H, strength=30., seconds=11, seed=0, begin=0.):
    """Pictures of a surface that swings at half the drive, taken at scattered ones of the camera's moments."""
    rng = np.random.default_rng(seed)
    for t in np.round(np.sort(rng.uniform(begin, begin + seconds, 100)) * updown.CAMERA) / updown.CAMERA:
        light = 110 + strength * np.cos(np.pi * HZ * t + .7) * H + 6 * rng.normal(size=H.shape)
        u.add(np.clip(light, 0, 255).astype(np.uint8), t)


class UpDownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = braid.Braid()
        play(cls.b, (flower(6, (.3, .58, .85), seed=k) for k in range(40)))

    def on_top(self, H):
        """At every crossing the water is clear about: is the strand that is drawn on top the higher one?"""
        b, right = self.b, []
        rows = [(l, np.abs(l[:, 3])) for l in b.strands()]
        peaks = [(l, j) for l, a in rows for j in np.flatnonzero((a > np.roll(a, 1)) & (a >= np.roll(a, -1)) & (a > .5))]
        for name in b.flips:
            x = b.X[b.names.tolist().index(name)]
            m, go = x[braid.HALF], x[-1] - x[0]
            go = go / np.hypot(*go)
            side, seen = np.array([go[1], -go[0]]), []
            for l, j in sorted(peaks, key=lambda p: np.hypot(*(p[0][p[1], :2] - m)))[:2]:
                high = 0.
                for way in (-1, 1):
                    q = l[(j + way * np.arange(3, 9)) % len(l), :2]
                    y, x_ = x[0 if ((q - m) @ go).mean() < 0 else -1] + np.sign(((q - m) @ side).mean()) * updown.ASIDE * side
                    high += cv2.remap(H.astype(np.float32), np.float32([[x_]]), np.float32([[y]]), cv2.INTER_LINEAR)[0, 0]
                seen.append((l[j, 3], high))
            if seen[0][0] * seen[1][0] < 0:
                right.append((seen[0][0] > seen[1][0]) == (seen[0][1] > seen[1][1]))
        return right

    def test_the_higher_strand_goes_over(self):
        H, u = surface(), updown.UpDown()
        swinging(u, H)
        self.assertTrue(u.read(self.b, HZ), u.why)
        over = u.over()
        weave = self.b.weaves
        self.assertTrue(self.b.lift(over))
        self.assertEqual(self.b.weaves, weave + 1)
        self.assertFalse(self.b.lift(over))
        small = cv2.resize(H.astype(np.float32), (updown.SMALL,) * 2, interpolation=cv2.INTER_AREA)[u.inside]
        moment = np.corrcoef(u.ref.real[u.inside], small)[0, 1]         # frozen as the surface was made, or half a swing later: its mirror image
        right = self.on_top(np.sign(moment) * H)
        print(f"{len(over)} of {int(self.b.crossed.sum())} crossings read, {sum(over.values())} against the rule; the higher strand is on top at {sum(right)} of {len(right)}; moment {moment:+.2f}")
        self.assertGreater(abs(moment), .9)
        self.assertGreater(len(right), 15)
        self.assertGreater(np.mean(right), .9)

        swinging(u, H, seed=1, begin=11)                                # and later it still says the same
        self.assertTrue(u.read(self.b, HZ), u.why)
        later = u.over()
        both = set(over) & set(later)
        self.assertGreater(np.mean([over[n] == later[n] for n in both]), .95)

    def test_no_swing_no_answer(self):
        """Still water, and a swing at another tone than the one that is said to play: nothing is made up."""
        u = updown.UpDown()
        swinging(u, surface(), strength=0.)
        self.assertFalse(u.read(self.b, HZ))
        u.forget()
        swinging(u, surface())
        self.assertFalse(u.read(self.b, HZ + 3.1))
        self.assertFalse(u.read(self.b, 60.0))                          # here the camera sees it stand still
        self.assertEqual(u.over(), {})


if __name__ == "__main__":
    unittest.main()
