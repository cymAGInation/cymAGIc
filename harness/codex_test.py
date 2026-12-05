import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
import sys; sys.path.insert(0, (ROOT + ""))
import numpy as np
import nudge_harness as H
from nudge_controller import NeuralNudger, ResonanceMap, Codex

codex = Codex()                      # in RAM, shared across visits
memory = ResonanceMap()
policy = (ROOT + "/harness/tmp/codex_test_policy.npz")
import os
if os.path.exists(policy): os.remove(policy)

def visit(name, dish, secs, seed):
    sim = {"t": 0.0}
    ctl = NeuralNudger(freq=60.0, amp_min=0.0, amp_max=0.85, amp_lock_min=0.06,
                       memory=memory, clock=lambda: sim["t"], verbose=False,
                       policy_path=policy, seed=seed, codex=codex)
    scorer = H.FakeScorer(); dt = 1/30; i = 0; amp = 0.0
    log = []
    while sim["t"] < secs:
        i += 1
        s = dish.step(amp, dt)
        if i % 6 == 0: scorer.update(s)
        amp = ctl.tick(scorer); sim["t"] += dt
        if i % 30 == 0: log.append((sim["t"], amp, ctl._hold is not None, dish.a_res))
    ctl.policy.save()
    holds = [t for t, a, h, _ in log if h]
    e = codex.get(60.0)
    held = [abs(a - e["amp"]) for t, a, h, _ in log if h] if e else []
    print(f"── {name} ──")
    print(f"   answers {ctl._nudges}; first hold at {holds[0]:.0f}s" if holds else f"   answers {ctl._nudges}; never held")
    if e: print(f"   codex: amp {e['amp']:.3f}  spread {e['spread']:.3f}  fed {e['fed']}  food {e['food']:.2f}   "
                f"holding {100*len(holds)/max(1,len(log)):.0f}% of the visit, drive within {max(held) if held else float('nan'):.3f} of the number while holding")
    amps = [a for _, a, _, _ in log[len(log)//2:]]
    print(f"   2nd half amp range {min(amps):.3f}..{max(amps):.3f}   a_res ends {dish.a_res:.3f}")

try:
    visit("visit 1: cold, peak 0.30", H.SyntheticDish(a_res=0.30, seed=1), 300, 0)
    visit("visit 2: same dish, does it go straight there?", H.SyntheticDish(a_res=0.30, seed=2), 120, 1)
    visit("visit 3: refilled, peak now 0.45 (old number is rings)", H.SyntheticDish(a_res=0.45, a_on=0.34, seed=3), 300, 2)
    visit("visit 4: back to the 0.45 dish", H.SyntheticDish(a_res=0.45, a_on=0.34, seed=4), 120, 3)
finally:
    if os.path.exists(policy): os.remove(policy)     # throwaway: gone after the run too