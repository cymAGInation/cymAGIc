"""One equation for one pattern (live_fit._settle), on simulated water whose
true shape is known.

    python3 harness/equation_hold_test.py        (about 40 s)

1. A steady pattern keeps one equation, word for word, and it is the true one.
2. Wrong guesses on every other look don't get shown.
3. When the pattern itself changes, the equation follows.
4. A new frequency starts afresh.
"""
import os
import sys
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import cymatic_sim as sim  # noqa: E402
import live_fit  # noqa: E402
from live_fit_sim import truth  # noqa: E402

HZ, STEP = 30.0, 2.5


def grey(p):
    return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) if p.ndim == 3 else p


def water(seed, looks):
    """(pictures one look apart, the still dish, its true shape's (m, angle), dish)"""
    d = sim.Dish(HZ, seed=seed)
    cam = sim.Camera(sim.Lamp())
    flat = grey(cam.flat(d))
    d.drive_g = 1.4 * d.onset_g()
    out, due = [], 14.0
    while len(out) < looks:
        if d.t >= due:
            out.append(grey(cam.expose(d)))
            due += STEP + 0.013
        else:
            d.advance(min(0.2, due - d.t))
    m, n, A, ang = truth(d)[0]
    return out, flat, (m, n, ang), d


class Hold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.flat, cls.true_a, cls.dish = water(0, 13)
        cls.b, _, cls.true_b, _ = water(3, 12)

    def reader(self):
        F = live_fit.LiveFit(dish_mm=2 * self.dish.radius, depth_mm=self.dish.depth)
        F.WATER = self.dish.radius / self.dish.extent
        F._reset("sim")
        F.lamp = F._measure_lamp(self.flat.astype(np.float32))
        self.t = 0.0
        return F

    def show(self, F, pics, hz=HZ):
        out = []
        for p in pics:
            self.t += STEP
            out.append(F.update(p, hz, 0.2, self.t, view="sim"))
        return out

    def right(self, F, V, true):
        """How much of the shown water is the true shape (0..1)."""
        m, n, ang = true
        b = next(b for b in list(F._bases.values()) + list(F.__dict__.get("_hcache", {}).values())
                 + [e["b"] for e in F._board]
                 if b["names"] is V["names"])
        half = F._basis(HZ)
        ic, is_ = half["pairs"][(m, n)]
        want = np.zeros(len(half["names"]))
        want[ic], want[is_] = np.cos(m * np.radians(ang)), np.sin(m * np.radians(ang))
        return abs(float(F._surface(b, V["coef"]) @ F._surface(half, want)))

    def test_a_steady_pattern_keeps_one_equation_and_the_right_one(self):
        F = self.reader()
        V = self.show(F, self.a)
        said = [v["equation"] for v in V[8:]]
        self.assertTrue(all(said))
        self.assertEqual(len(set(said)), 1, said)
        self.assertTrue(V[-1]["locked"])
        self.assertGreater(self.right(F, V[-1], self.true_a), 0.8)

    def test_wrong_guesses_every_other_look_are_not_shown(self):
        F = self.reader()
        read, n = F._geo_read, [0]

        def sometimes_wrong(g, hz, t):
            geo = read(g, hz, t)
            n[0] += 1
            if n[0] % 2 == 0 and geo["b"] is not None:
                b = F._basis(hz)
                F._curvature_cols(b)
                c = np.zeros(len(b["names"]))
                c[[i for i, x in enumerate(b["names"]) if x[0] != self.true_a[0]][n[0] % 3]] = 0.3
                geo = dict(geo, name="half", b=b, c=c, locked=True, flow=False)
            return geo
        F._geo_read = sometimes_wrong
        V = self.show(F, self.a)
        for v in V[8:]:
            self.assertGreater(self.right(F, v, self.true_a), 0.8, v["equation"])

    def test_more_guesses_than_it_keeps(self):
        """Live water makes a new wrong guess on most looks: the list fills up in
        under a minute. (2026-12-30: throwing one out raised an error, and the
        finder quietly went back to the old reader.)"""
        F = self.reader()
        read, n = F._geo_read, [0]
        wrong = [i for i, x in enumerate(F._basis(HZ)["names"]) if x[0] != self.true_a[0]]

        def mostly_wrong(g, hz, t):
            geo = read(g, hz, t)
            n[0] += 1
            b = F._basis(hz)
            F._curvature_cols(b)
            c = np.zeros(len(b["names"]))
            if n[0] in (5, 15):                            # the right one comes up twice, all the others are wrong
                m, k, ang = self.true_a
                ic, is_ = b["pairs"][(m, k)]
                c[ic], c[is_] = 0.3 * np.cos(m * np.radians(ang)), 0.3 * np.sin(m * np.radians(ang))
            else:
                c[wrong[n[0] % len(wrong)]] = 0.3
            geo = dict(geo, name="half", wave_hz=hz / 2, b=b, c=c, locked=True, flow=False, light=0.0, light_flat=0.0)
            for k in ("got", "seen", "made", "chance", "chance_max"):
                geo.setdefault(k, 0)
            return geo
        F._geo_read = mostly_wrong
        V = self.show(F, self.a + self.a[:11])
        self.assertLessEqual(len(F._board), F.GUESSES)
        self.assertGreater(n[0], F.GUESSES * 2)
        said = [v["equation"] for v in V[14:]]
        self.assertEqual(len(set(said)), 1, said)
        self.assertGreater(self.right(F, V[-1], self.true_a), 0.8)

    def test_a_changed_pattern_gets_its_own_equation(self):
        F = self.reader()
        V = self.show(F, self.a + self.b)
        self.assertGreater(self.right(F, V[len(self.a) - 1], self.true_a), 0.8)
        late = [round(self.right(F, v, self.true_b), 2) for v in V[len(self.a):]]
        self.assertGreater(min(late[7:]), 0.8, late)         # within 7 looks, under 20 s

    def test_a_new_frequency_starts_afresh(self):
        F = self.reader()
        self.show(F, self.a[:6])
        old = F._shown
        self.show(F, self.a[:1], hz=HZ + 5)
        self.assertIsNotNone(old)
        self.assertFalse(any(e is old for e in F._board))


if __name__ == "__main__":
    unittest.main(verbosity=2)
