"""Can water_operator.py tell a real skill from none?

    ~/cymAGInation/.venv-neuralop/bin/python harness/water_operator_test.py

Made-up water with a known future: one kind swells steadily (the operator can
learn that, and no simple guess can), the other just stands there with noise on
it (nothing to win). The grader has to call the first READY and the second not.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import water_operator as wo


def made_up(swell, seed=0, length=30, runs=6):
    """Stretches of dots on black; `swell` is how much they spread out per second."""
    rng = np.random.default_rng(seed)
    out = []
    for hz in (38., 42., 46., 50.) * (runs // 2):
        dots = rng.normal(0, 1, (26, 2))
        dots *= rng.uniform(4, 20, (26, 1)) / np.linalg.norm(dots, axis=1, keepdims=True)
        pics = []
        for t in range(length):
            looks = []
            for _ in range(4):
                p = np.zeros((wo.N, wo.N), np.float32)
                r = np.linalg.norm(dots, axis=1, keepdims=True)
                at = dots / r * (3 + (r - 3 + swell * t) % 24)          # out at the wall, in again at the middle
                for x, y in at + wo.N / 2:
                    cv2.circle(p, (int(round(x * 16)), int(round(y * 16))), 28, 1., -1, cv2.LINE_AA, 4)
                p += rng.normal(0, .1, p.shape).astype(np.float32)
                looks.append((p - p[wo.WATER].mean()) / p[wo.WATER].std() * wo.WATER)
            pics.append(np.stack(looks).astype(np.float32))
        out.append(dict(hz=hz, t=list(np.arange(length, dtype=float)), amp=[.2] * length, pics=pics))
    return out


class OperatorTest(unittest.TestCase):
    def rounds(self, swell, steps):
        X, P, C = wo.pairs(made_up(swell))
        hz = sorted(set(P[:, 3]))
        return [wo.grade(X, P, C, [h], steps) for h in hz[:3]]

    def test_a_future_it_can_learn_is_called_ready(self):
        rounds = self.rounds(.5, 250)
        print("swelling:", [r["picture_match"] for r in rounds])
        self.assertTrue(wo.verdict(rounds)["ready"]["picture"])

    def test_water_that_just_stands_is_not_called_ready(self):
        rounds = self.rounds(0., 60)
        print("standing:", [r["picture_match"] for r in rounds])
        self.assertFalse(any(wo.verdict(rounds)["ready"].values()))

    def test_silent_water_is_left_out_and_stretches_do_not_mix(self):
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder) / "one"
            session.mkdir()
            n = 40
            hz = np.r_[np.full(10, 40.), np.full(15, 40.), np.full(15, 47.)]
            amp = np.r_[np.zeros(10), np.full(30, .2)]
            np.savez_compressed(session / "00000.npz", t=np.arange(n) * 1.1, frames=np.random.default_rng(0).integers(0, 255, (n, 4, 128, 128), np.uint8),
                                frame_drives=np.repeat(np.stack([hz, amp], 1)[:, None], 4, 1))
            runs = wo.looks(folder)
            self.assertEqual([(r["hz"], len(r["t"])) for r in runs], [(40., 15), (47., 15)])
            _, P, C = wo.pairs(runs)
            self.assertEqual(len(P), len(C))
            self.assertTrue(((P[:, 0] < 15) == (P[:, 1] < 15)).all())
            self.assertTrue((P[:, 2] > 1).all())

    def test_the_formula_and_its_marks(self):
        rng = np.random.default_rng(1)
        C = rng.normal(0, 1, (600, 4))
        truth, hz = C[:, 1] > .5, np.repeat([40., 45.], 300)
        self.assertGreater(wo.auc(wo.formula(C, truth, hz)(C), truth), .97)
        self.assertAlmostEqual(wo.auc(rng.normal(0, 1, 4000), np.arange(4000) % 2 == 0), .5, delta=.04)
        self.assertIsNone(wo.auc(np.arange(4.), np.zeros(4, bool)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
