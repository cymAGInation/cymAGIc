"""Does the braid stay itself, follow the water, and change over smoothly when the pattern really changes?

    python3 harness/braid_test.py
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import knotwork
from braid import HALF, Braid, points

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
    """Feed pictures; the times it was woven or mended."""
    return [k / fps + start for k, p in enumerate(pictures) if braid.look_at(p, k / fps + start)]


def every_point(braid):
    """{(half strand, step): (y, x, height, colour)}"""
    ropes, ways = braid.strands(ways=True)
    called = [np.stack(points(w)[:2], 1) for w in ways]
    return {tuple(k): (*a[[0, 1, 3]], h) for k, a, h in zip(np.concatenate(called).tolist(), np.concatenate(ropes), braid.hue)}


class BraidTest(unittest.TestCase):
    def test_still_water_keeps_one_braid(self):
        b = Braid()
        self.assertEqual(play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(120))), [0.])
        rows = np.concatenate(b.strands())
        play(b, [flower(8, (.25, .5, .75), seed=999)], 15)
        self.assertLess(np.percentile(np.hypot(*(np.concatenate(b.strands()) - rows)[:, :2].T), 95), 1.0)

    def test_turning_water_carries_it_along(self):
        """A sixth of a turn in 12 s: nearly all of it is still the same braid, and has turned by as much."""
        b = Braid()
        play(b, (flower(5, (.3, .55, .8), seed=k) for k in range(8)))
        before = every_point(b)
        end = np.pi / 3
        play(b, (flower(5, (.3, .55, .8), end * k / 96, seed=k) for k in range(97)), 1.)
        play(b, (flower(5, (.3, .55, .8), end, seed=k) for k in range(16)), 13.2)
        after = every_point(b)
        still = [k for k in before if k in after]
        print(f"{len(still) / len(before):.0%} of it lasted")
        self.assertGreater(len(still) / len(before), .8)
        before, after = (np.array([p[k][:2] for k in still]) - 239.5 for p in (before, after))
        r = np.hypot(*before.T)
        turned = np.angle(np.exp(1j * (np.arctan2(after[:, 0], after[:, 1]) - np.arctan2(before[:, 0], before[:, 1]))))[r > 50]
        print(f"turned {np.degrees(end):.0f} degrees: the braid turned {np.degrees(np.median(turned)):.1f} (most of it {np.degrees(np.percentile(turned, 10)):.0f} to {np.degrees(np.percentile(turned, 90)):.0f})")
        self.assertLess(abs(np.median(turned) - end), .06)

    def test_its_crossings_stay_apart(self):
        b = Braid()
        play(b, (flower(5, (.3, .55, .8), .9 * k / 96, seed=k) for k in range(97)))
        length = np.hypot(*np.diff(b.X, axis=1).transpose(2, 0, 1)).sum(1)
        self.assertGreater(np.percentile(length, 5), 5)
        self.assertLessEqual(b.unfaithful(), 1)

    def test_a_new_ring_leaves_the_rest_alone(self):
        """A ring comes: it is woven in, and at that moment nothing else moves, flips or changes colour."""
        b = Braid()
        play(b, (flower(8, (.25, .75), seed=k) for k in range(24)))
        first, mended = every_point(b), 0
        for k in range(56):
            before = every_point(b)
            if b.look_at(flower(8, (.25, .5, .75), seed=k), 3 + k / 8):
                mended, after = mended + 1, every_point(b)
                still = [k for k in before if k in after]
                p, q = (np.array([e[k] for k in still]) for e in (before, after))
                self.assertGreater(len(still) / len(before), .9)
                self.assertLess(np.percentile(np.hypot(*(p - q)[:, :2].T), 90), 4)
                self.assertLess(np.mean(np.abs(p - q)[:, 2] > .5), .15)            # (a thread that is cut in two gets a second crossing)
                both = (np.abs(p[:, 2]) > .8) & (np.abs(q[:, 2]) > .8)              # (at the crossings)
                self.assertTrue((np.sign(p[both, 2]) == np.sign(q[both, 2])).all())  # what goes over stays over
                self.assertLess(np.mean(np.abs((p - q)[:, 3] - np.rint((p - q)[:, 3])) > .1), .1)
        self.assertGreaterEqual(mended, 1)
        ring = np.hypot(*(np.array([p[:2] for p in every_point(b).values()]) - 239.5).T) / 240
        self.assertGreater(np.histogram(np.arctan2(*(np.array([p[:2] for p in every_point(b).values()])[(ring > .42) & (ring < .58)] - 239.5).T), 24, (-np.pi, np.pi))[0].min(), 0)      # all the way round
        self.assertGreater(len(set(first) & set(every_point(b))) / len(first), .85)

    def test_a_loop_for_every_real_hole(self):
        """The knot has the barcode's holes: a clear ring walls new ones off, a faint one doesn't; one that fades a little stays."""
        def rings(strength, seed):
            clear, both = (flower(6, r, seed=seed).astype(np.float32) for r in ((.3, .85), (.3, .58, .85)))
            return (clear + strength * (both - clear)).clip(0, 255).astype(np.uint8)
        b, count = Braid(), []
        for k, strength in enumerate((0, .06, 1, .5, 0)):
            play(b, (rings(strength, seed) for seed in range(80)), 10.5 * k)
            count.append(len(b.wells))
            self.assertEqual(b.unfaithful(), 0)
        print("real holes with no ring, a faint one, a clear one, half of it, none again:", count)
        self.assertEqual((count[1], count[4]), (count[0], count[0]))
        self.assertGreaterEqual(count[2], count[0] + 5)
        self.assertEqual(count[3], count[2])

    def test_no_needless_crossings(self):
        """One crossing on each thread, none on one that ends loose; over and under take turns along every rope."""
        b = Braid()
        for rings in ((.25, .5, .75), (.38, .6, .78), (.4, .8)):
            play(b, (flower(8, rings, seed=k) for k in range(32)), b.traced + .2)
            loose = 0
            for chain in b.chains:
                on = int(b.crossed[[i for i, _ in chain]].sum())
                ends = b.ends[chain[0][0]][0 if chain[0][1] else 1], b.ends[chain[-1][0]][1 if chain[-1][1] else 0]
                if any((b.ends == c).sum() == 1 for c in ends):
                    loose += 1
                    self.assertEqual(on, 0)
                self.assertLessEqual(on, 1)
            print(f"{len(b.X)} edges, {len(b.chains)} threads ({loose} end loose), {b.crossed.sum()} crossings")
            self.assertGreater(b.crossed.sum(), .8 * (len(b.chains) - loose))
            for rope, way in zip(*b.strands(ways=True)):
                high = rope[np.flatnonzero(way[:, 0] < knotwork.ASIDE) * (2 * HALF + 1), 3]
                self.assertTrue((np.sign(high) == -np.sign(np.roll(high, 1))).all())

    def test_its_colours_stay_lively(self):
        """However often it is mended, two strands that cross don't come to look alike."""
        b = Braid()
        unlike = lambda: np.mean([abs((h[3] - other[3] + .5) % 1 - .5) for p in [every_point(b)] for (c, step), h in p.items()
                                  if step == 5 and c % 2 == 0 for other in [p[c + 1, 5]]])
        play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(12)))
        first, mends = unlike(), b.weaves
        for turn in range(6):                                  # two rings to and fro
            play(b, (flower(8, ((.38, .6, .78), (.25, .5, .75))[turn % 2], seed=k) for k in range(56)), 1.5 + 7 * turn)
        print(f"{b.weaves - mends} mends; how unlike crossing strands are: {first:.2f}, then {unlike():.2f}")
        self.assertGreater(b.weaves - mends, 6)
        self.assertGreater(unlike(), .17)

    def test_another_pattern_is_another_braid(self):
        b = Braid()
        play(b, (flower(8, (.25, .5, .75), seed=k) for k in range(40)))
        anew = play(b, (flower(5, (.4, .8), seed=k) for k in range(92)), 5.)
        self.assertGreaterEqual(len(anew), 1)
        self.assertLess(anew[0], 5 + 4)                        # soon
        self.assertLess(b.wrong, .1)                           # it is the new pattern now
        self.assertEqual(play(b, (flower(5, (.4, .8), seed=k) for k in range(80)), 16.6), [])      # then it lasts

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
