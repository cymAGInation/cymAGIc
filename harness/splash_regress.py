import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""Does the learner climb into the splash on a dish that pays little anywhere?

Jeff's 45/60 Hz dish (2026-10-02): formed patterns shimmer at 30-35% of
contrast per frame (stillness ~0.2-0.3), so the food is small everywhere;
past the good range the pattern splashes at ~59%. The map's best became a
0.02 just under the splash and the learner kept climbing back into it.

The same NeuralNudger + DishMap on nudge_harness's SyntheticDish, with the
motion reading set to those numbers. Run with the moving wall (now) and
without it (the visited-bin wall and the back-off disabled), and report
how often an answer lands in the splash and how high the drive gets.

  python3 harness/splash_regress.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, (ROOT + ""))
import nudge_harness as H  # noqa: E402
import nudge_controller as NC  # noqa: E402
from nudge_controller import NeuralNudger, ResonanceMap, Codex, DishMap  # noqa: E402

MAP = (ROOT + "/harness/tmp/splash_map.json")


class FeatureRichSplash(H.SyntheticDish):
    """The real dish's topology score does not peak and fall: more drive
    makes more features, and a splash is full of them. Score rises with
    amplitude through the formed range and stays high in the splash."""

    def target(self, amp):
        if self.regime(amp) == "rings":
            return super().target(amp)
        x = max(0.0, (amp - self.a_on) / (self.a_res + self.a_chaos_over - self.a_on))
        return 0.15 + self.s_peak * min(1.2, x) ** 0.7
_target, _value = DishMap.target, DishMap.value


def without_wall():
    """The map as it was: no wall over visited bins, no forced back-off."""
    def value(self):
        saved = self.seen_at.copy()
        self.seen_at[:] = 0
        try:
            return _value(self)
        finally:
            self.seen_at[:] = saved

    def target(self, current=None):
        kind = self.kind.copy()
        if current is not None and kind[self.idx(current)] == 3:
            # reproduce the old target: lean downward but no restriction
            v = value(self)
            lean = -1e-4 * np.arange(len(v))
            k = int(np.argmax(v + lean))
            return float(self.amps[k]), float(v[k]), k
        DishMap.value = value
        try:
            return _target(self, current)
        finally:
            DishMap.value = _value
    DishMap.value, DishMap.target = value, target


def with_wall():
    DishMap.value, DishMap.target = _value, _target


def run(label, secs=480, seed=0):
    if os.path.exists(MAP):
        os.remove(MAP)
    dish = FeatureRichSplash(a_res=0.32, w=0.08, s_peak=0.35, a_on=0.20, hyst=0.02,
                             a_chaos_over=0.10, seed=seed + 11)
    sim = {"t": 0.0}
    rng = np.random.default_rng(seed)
    ctl = NeuralNudger(freq=45.0, amp_min=0.0, amp_max=0.80, amp_lock_min=0.06,
                       memory=ResonanceMap(), clock=lambda: sim["t"], verbose=False,
                       policy_path=None, seed=seed, codex=Codex(), dish_map_path=MAP)
    scorer = H.FakeScorer()
    dt = 1 / 30
    i, amp, last = 0, 0.0, 0
    answers, splash, top = 0, 0, 0.0
    while sim["t"] < secs:
        i += 1
        s = dish.step(amp, dt)
        if i % 6 == 0:
            scorer.update(s)
        reg = dish.regime(amp)
        # the motion reading, as a fraction of contrast: rings quiet,
        # formed shimmering at 30-35% (rising with amp), splash at ~59%
        if reg == "rings":
            m = 0.03
        elif reg == "chaos":
            m = 0.59
        else:
            m = 0.28 + 0.07 * (amp - dish.a_on) / (dish.a_res + dish.a_chaos_over - dish.a_on)
        ctl.sense(0.0, 0.0, m * (1 + rng.normal(0, 0.1)))
        amp = ctl.tick(scorer)
        sim["t"] += dt
        if ctl._nudges != last:
            last = ctl._nudges
            if sim["t"] > 120:
                answers += 1
                splash += reg == "chaos"
                top = max(top, amp)
    mt = ctl._map_target
    print(f"  {label:<14} answers {answers:3d}   in the splash {100 * splash / max(answers, 1):3.0f}%   "
          f"highest drive {top:.3f}   map best {mt[0] if mt else float('nan'):.3f}   "
          f"(splash above {dish.a_res + dish.a_chaos_over:.2f})")
    return splash / max(answers, 1)


if __name__ == "__main__":
    for seed in (0, 1, 2):
        print(f"seed {seed}")
        without_wall(); run("without wall", seed=seed)
        with_wall(); run("with wall", seed=seed)
