"""Does water_learner.py learn, remember, and mark itself fairly?

    ~/cymAGInation/.venv-neuralop/bin/python harness/water_learner_test.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import water_learner as wl
from water_operator_test import made_up


def plays(swell, tones, seconds=30):
    """Made-up plays, one per tone: dots that spread out (or stand), four pictures a second."""
    out = []
    for k, hz in enumerate(tones):
        run = made_up(swell, seed=k, length=seconds, runs=2)[0]
        t = (np.arange(seconds)[:, None] + np.arange(4) / 4).ravel()
        out.append(dict(name=f"{hz}", hz=hz, t=t, amp=np.full(len(t), .2), pics=np.concatenate(run["pics"]), beat=wl.CAMERA - hz / 2,
                        mm=90., waves=90 * wl.law(hz)))
    return out


class LearnerTest(unittest.TestCase):
    def test_a_higher_tone_is_like_a_bigger_dish(self):
        tone = next(hz for hz in np.arange(40, 80, .01) if 60 * wl.law(hz) >= 90 * wl.law(40))
        self.assertGreater(tone, 55)          # the small dish needs a much higher tone for the same number of waves
        a, b = plays(0, (40.,))[0], plays(0, (40.,))[0]
        b.update(mm=60., waves=60 * wl.law(tone))
        np.testing.assert_allclose(wl.questions(a)[1], wl.questions(b)[1], atol=.01)

    def test_a_question_never_shows_the_future(self):
        p = plays(.5, (40.,))[0]
        before = wl.questions(p)
        late = p["t"] > 20
        p["pics"] = p["pics"].copy()
        p["pics"][late] = 0
        after = wl.questions(p)
        same = [k for k in range(len(before[0])) if np.array_equal(before[2][k], after[2][k])]
        first_changed = next(k for k in range(len(before[0])) if not np.array_equal(before[2][k], after[2][k]))
        self.assertTrue(all(np.array_equal(before[0][k], after[0][k]) for k in same + [first_changed]))

    def test_the_exam_comes_before_the_lesson(self):
        learner = wl.keep_learning(wl.Learner(0), plays(.5, (40.,)), steps=20, say=None)
        self.assertEqual(learner.marks[0]["operator"], learner.marks[0]["same_angle"])    # it knew nothing yet

    def test_a_lesson_that_costs_too_much_is_thrown_away(self):
        learner = wl.keep_learning(wl.Learner(0), plays(.5, (40.,)), steps=20, say=None)
        kept = learner.copy()

        def wreck(steps, draw, rate):
            for q in learner.net.parameters():
                q.data.mul_(5)
            learner.gate.data.fill_(3.)
        learner.study = wreck
        wl.keep_learning(learner, plays(.5, (40., 44.)), steps=20, say=None)
        self.assertFalse(learner.marks[-1]["kept"])
        self.assertTrue(all(learner.t.equal(v, learner.copy()[0][k]) for k, v in kept[0].items()))

    def test_it_picks_up_where_it_left_off(self):
        two = plays(.5, (40., 44.))
        learner = wl.keep_learning(wl.Learner(0), two[:1], steps=20, say=None)
        q = wl.questions(two[1])
        with tempfile.TemporaryDirectory() as folder:
            learner.save(Path(folder))
            again = wl.Learner(5).load(Path(folder))
        np.testing.assert_allclose(again.guess(q[0], q[1]), learner.guess(q[0], q[1]), atol=1e-5)
        wl.keep_learning(again, two, steps=5, say=None)
        self.assertEqual([m["play"] for m in again.marks], ["40.0", "44.0"])              # the old play is not taught twice

    def test_it_earns_trust_only_where_there_is_something_to_learn(self):
        swelling = wl.keep_learning(wl.Learner(0), plays(.5, np.arange(30., 53., 2.)), say=None)    # the last 8 of 12: past its first lessons
        standing = wl.keep_learning(wl.Learner(0), plays(0., np.arange(34., 46., 2.)), steps=20, say=None)
        for name, l in (("swelling", swelling), ("standing", standing)):
            print(name, l.trust(), [(m["operator"], m["same_angle"], m["blend"]) for m in l.marks][-3:])
        self.assertTrue(swelling.trust()["trusted"])
        self.assertFalse(standing.trust()["trusted"])


if __name__ == "__main__":
    unittest.main()
