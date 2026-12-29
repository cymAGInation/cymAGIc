"""Is the weave a true knot diagram? Nets whose knots are known, and a drawn pattern.

    python3 harness/knotwork_test.py
"""
import math
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import knotwork as kw


def line(p, q):
    return kw._even(np.array([p, q], float))


def ring(n):
    p = [(100 + 60 * math.sin(2 * math.pi * k / n), 100 + 60 * math.cos(2 * math.pi * k / n)) for k in range(n)]
    return [(k, (k + 1) % n, line(p[k], p[(k + 1) % n])) for k in range(n)]


def pyramid():
    p = [(100., 100.)] + [(100 + 80 * math.sin(a), 100 + 80 * math.cos(a)) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    return [(a, b, line(p[a], p[b])) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 1))]


class KnotTest(unittest.TestCase):
    def loops(self, edges):
        return kw.weave(edges, np.full(len(edges), 2.))

    def test_known_knots(self):
        for name, edges, loops in (("3 crossings on a ring: the trefoil, one knot", ring(3), 1), ("4 on a ring: two linked loops", ring(4), 2),
                                   ("5 on a ring: one knot", ring(5), 1), ("a pyramid: the three Borromean rings", pyramid(), 3)):
            with self.subTest(name):
                self.assertEqual(len(self.loops(edges)), loops)

    def test_over_under_over_under_and_no_loose_ends(self):
        for edges in (ring(3), ring(4), pyramid()):
            passes = 0
            for a in self.loops(edges):
                steps = np.hypot(*np.diff(a[:, :2], axis=0).T)
                self.assertLessEqual(np.hypot(*(a[0, :2] - a[-1, :2])), 1.01 * steps.max())     # closing it is a step like any other
                h = a[:, 3]
                tops = [np.sign(h[k]) for k in range(len(h)) if abs(h[k]) > .999 and abs(h[k]) >= max(abs(h[k - 1]), abs(h[(k + 1) % len(h)]))]
                tops = [t for k, t in enumerate(tops) if k == 0 or t != tops[k - 1]]
                passes += len(tops) - (len(tops) > 1 and tops[0] == tops[-1])
            self.assertEqual(passes, 2 * len(edges))        # every crossing is passed twice, once over and once under

    def test_the_ropes_lie_on_the_pattern(self):
        n = 400
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        r, turn = np.hypot(x, y), np.arctan2(y, x)
        lines = np.exp(-((r - 90) / 4) ** 2) + np.exp(-(r * np.sin(3 * turn) / 9) ** 2) * (r > 90) * (r < 170) + np.exp(-((r - 170) / 4) ** 2)
        pic = np.clip(30 + 170 * lines, 0, 255).astype(np.uint8)
        out, crossings, loops = kw.weave_picture(pic, back=0.)
        rope = out.max(-1) > 60
        near = cv2.dilate((lines > .5).astype(np.uint8), np.ones((13, 13))) > 0
        self.assertGreater(near[rope].mean(), .97)
        self.assertGreater((cv2.dilate(rope.astype(np.uint8), np.ones((13, 13))) > 0)[lines > .9].mean(), .97)
        print(f"a wheel with 6 spokes: {crossings} crossings, {loops} loops")

    def test_nothing_to_weave(self):
        out, crossings, loops = kw.weave_picture(np.full((200, 200), 90, np.uint8))
        self.assertEqual((crossings, loops), (0, 0))
        self.assertEqual(out.shape, (200, 200, 3))
        grain = np.random.default_rng(0).normal(90, 3, (400, 400)).clip(0, 255).astype(np.uint8)
        self.assertEqual(kw.weave_picture(grain)[1], 0)


if __name__ == "__main__":
    unittest.main()
