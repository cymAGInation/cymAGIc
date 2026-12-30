"""The pattern's equation (light_equation.py), on recordings of the real water.

    python3 harness/light_equation_test.py        (a few seconds)
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import light_equation  # noqa: E402

DATA = os.path.join(HERE, "data", "looks_of_eight_patterns.npz")        # two averages each, of other pictures of the same minute


@unittest.skipUnless(os.path.exists(DATA), "needs the dish's pictures, which are not in the public repository")
class Equation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z = np.load(DATA)
        cls.names = sorted({k[:-2] for k in z.files})
        cls.one, cls.two = ({n: z[f"{n}_{h}"].astype(np.float32) for n in cls.names} for h in "ab")

    def test_it_looks_like_its_own_pattern_and_like_no_other(self):
        for n in self.names:
            E = light_equation.LightEquation()
            E.tune(float(n))
            v = E.draw(E.read(self.one[n]))                     # from the numbers that are sent, nothing else
            like = {m: E.match(v, self.two[m]) for m in self.names}
            print(f"   {n:>5} Hz:", {m: round(x, 2) for m, x in like.items()})
            self.assertGreater(like[n], .5 if n == "62" else .65)         # at 62 Hz the water itself is another a second later
            self.assertLess(max(x for m, x in like.items() if m != n), .5)

    def test_a_steady_pattern_keeps_its_equation(self):
        E, rng = light_equation.LightEquation(), np.random.default_rng(0)
        for n in self.names:
            E.forget()
            E.tune(float(n))
            two = self.one if n in ("25", "62", "70") else self.two       # (theirs are not two averages of the same minute, but a look and the second after it)
            told = [E.read((self.one if i % 2 else two)[n] + rng.normal(0, 3, self.one[n].shape))["n"] for i in range(12)]
            self.assertLessEqual(len(set(told)), 3, (n, told))

    def test_another_pattern_gets_another_at_once(self):
        E = light_equation.LightEquation()
        a, b = self.names[:2]
        first = E.read(self.one[a])
        then, then_many = E.read(self.one[b]), E.many
        self.assertNotEqual(first["n"], then["n"])
        self.assertGreater(E.match(E.draw(then), self.two[b]), .62)
        self.assertEqual(len(then["shapes"]), then_many)

    def test_a_higher_tone_gets_finer_and_more_shapes(self):
        E, many, fine = light_equation.LightEquation(), [], []
        for hz in (20, 40, 62, 90, 120):
            E.tune(hz)
            told = E.read(self.one["62"])
            many.append(len(told["shapes"]))
            fine.append(max(j for _, j, _, _ in told["shapes"]))
        self.assertEqual(many, sorted(many))
        self.assertEqual(fine, sorted(fine))
        self.assertLess(fine[-1], 60.01)

    def test_a_dark_or_even_picture_does_no_harm(self):
        E = light_equation.LightEquation()
        for p in (np.zeros((480, 480), np.float32), np.full((480, 480), 90, np.float32)):
            told = E.read(p)
            self.assertTrue(np.isfinite(E.draw(told)).all() and np.isfinite(told["match"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
