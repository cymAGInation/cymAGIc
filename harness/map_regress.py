import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
import sys, os, json; sys.path.insert(0, (ROOT + ""))
import numpy as np
import nudge_harness as H
from nudge_controller import NeuralNudger, ResonanceMap, Codex
MAP = (ROOT + "/harness/tmp/regress_map.json")
def visit(name, dish, secs, seed=0, edge_fn=None, motion=True, fresh=False):
    if fresh and os.path.exists(MAP): os.remove(MAP)
    codex = Codex(); memory = ResonanceMap(); sim = {"t": 0.0}; rng = np.random.default_rng(seed)
    ctl = NeuralNudger(freq=60.0, amp_min=0.0, amp_max=0.62, amp_lock_min=0.06, memory=memory, clock=lambda: sim["t"],
                       verbose=False, policy_path=None, seed=seed, codex=codex, dish_map_path=MAP)
    scorer = H.FakeScorer(); dt = 1/30; i = 0; amp = 0.0; noise = 0.01
    first_hold = None; rings = 0; n = 0; outside = 0; held = 0; last = 0
    while sim["t"] < secs:
        i += 1
        if edge_fn: edge_fn(dish, sim["t"])
        s = dish.step(amp, dt)
        if i % 6 == 0: scorer.update(s)
        reg = dish.regime(amp)
        if motion:
            x = 1.0 if reg == "rings" else (12.0 if reg == "chaos" else 2.0 + 2.0 * (amp - dish.a_on) / max(0.05, (dish.a_res + dish.a_chaos_over - dish.a_on)))
            ctl.sense(0.0, 0.0, noise * x * (1 + rng.normal(0, 0.15)))
        amp = ctl.tick(scorer); sim["t"] += dt
        if ctl._hold is not None and first_hold is None: first_hold = sim["t"]
        if ctl._nudges != last:
            last = ctl._nudges
            if sim["t"] > 120:
                n += 1; rings += reg == "rings"
                mt = ctl._map_target
                if mt: held += 1; outside += not (dish.a_on - dish.hyst <= mt[0] <= dish.a_res + dish.a_chaos_over)
    mt = ctl._map_target
    print(f"{name:44s} first hold {('%.0fs' % first_hold) if first_hold else 'never':>6}  best {mt[0] if mt else float('nan'):.3f}  "
          f"survives {dish.a_on - dish.hyst:.3f}..{dish.a_res + dish.a_chaos_over:.3f}  rings {100*rings/max(n,1):3.0f}%  best outside {100*outside/max(held,1):3.0f}%")
visit("visit 1: cold, peak 0.30", H.SyntheticDish(a_res=0.30, seed=1), 300, fresh=True)
visit("visit 2: same dish (map remembered)", H.SyntheticDish(a_res=0.30, seed=2), 120)
visit("visit 3: refilled, peak 0.45, onset 0.34", H.SyntheticDish(a_res=0.45, a_on=0.34, seed=3), 300)
visit("visit 4: back to the 0.45 dish", H.SyntheticDish(a_res=0.45, a_on=0.34, seed=4), 120)
visit("chaos edge falls 0.58 -> 0.30 over 8 min", H.SyntheticDish(a_res=0.50, a_on=0.20, hyst=0.02, w=0.10, seed=6), 660, fresh=True,
      edge_fn=lambda d, t: setattr(d, "a_res", 0.50 - 0.28 * min(1.0, max(0.0, (t - 150) / 480.0))))
visit("low edge rises 0.20 -> 0.42 over 8 min", H.SyntheticDish(a_res=0.30, a_on=0.20, hyst=0.02, w=0.08, a_chaos_over=0.25, seed=5), 660, fresh=True,
      edge_fn=lambda d, t: setattr(d, "a_on", 0.20 + 0.22 * min(1.0, max(0.0, (t - 120) / 480.0))))
visit("steady dish, 8 min", H.SyntheticDish(a_res=0.35, a_on=0.20, hyst=0.02, w=0.08, seed=9), 480, fresh=True)