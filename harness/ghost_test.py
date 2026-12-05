import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
import sys, os; sys.path.insert(0, (ROOT + ""))
import numpy as np
import nudge_harness as H
from nudge_controller import NeuralNudger, ResonanceMap, Codex
from slime_mold import SlimeMoldNudger
class MetaDish(H.SyntheticDish):
    META = 15.0
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self._below = 0.0
    def regime(self, amp):
        if amp < self.a_on and self.in_pattern and self._below > self.META: return "rings"
        return super().regime(amp)
    def step(self, amp, dt):
        self._below = self._below + dt if (amp < self.a_on and self.in_pattern) else 0.0
        return super().step(amp, dt)
def run(kind, secs=1200, seed=1, policy=None):
    codex = Codex(); memory = ResonanceMap(); memory.add(0.0, 60.0, 0.205, 0.45); memory.add(0.0, 60.0, 0.0, 0.002)
    sim = {"t": 0.0}; rng = np.random.default_rng(seed)
    dish = MetaDish(a_res=0.24, a_on=0.18, hyst=0.05, w=0.06, a_chaos_over=0.06, seed=seed)
    kw = dict(freq=60.0, amp_min=0.0, amp_max=0.62, amp_lock_min=0.06, memory=memory, clock=lambda: sim["t"], verbose=False, codex=codex)
    ctl = NeuralNudger(policy_path=policy, seed=seed, **kw) if kind == "learn" else SlimeMoldNudger(seed=seed, **kw)
    scorer = H.FakeScorer(); dt = 1/30; i = 0; amp = 0.0; noise = 0.01; last = 0
    shimmer = 1.0; rings = 0; n = 0; held = 0; amps = []; foods = []; ghost = 0
    while sim["t"] < secs:
        i += 1
        s = dish.step(amp, dt)
        if i % 6 == 0: scorer.update(s)
        if i % 150 == 0: shimmer = rng.uniform(0.6, 1.6)
        reg = dish.regime(amp)
        x = 1.3 if reg == "rings" else (25.0 if reg == "chaos" else (1.5 if amp < dish.a_on else (5.0 + 10.0 * max(0.0, amp - 0.19) / 0.07) * shimmer))
        ctl.sense(0.0, 0.0, noise * x * (1 + rng.normal(0, 0.05)))
        amp = ctl.tick(scorer); sim["t"] += dt
        if ctl._nudges != last:
            last = ctl._nudges
            if sim["t"] > 300:
                n += 1; rings += reg == "rings"; held += ctl._hold is not None; amps.append(amp)
                ghost += (reg == "pattern" and amp < dish.a_on)
                t = ctl._last_teacher; foods.append(ctl._formed(t[0]) * t[1] if t else 0.0)
    a = np.array(amps)
    print(f"{kind:6s}: after 5 min | in rings {100*rings/max(n,1):3.0f}% | on the ghost {100*ghost/max(n,1):3.0f}% | holding {100*held/max(n,1):3.0f}% | "
          f"amp {a.mean():.3f}±{a.std():.3f} | mean food {np.mean(foods):.2f}   (sustainable 0.18..0.30)")
# A throwaway policy, never the rig's ~/Downloads/cymagic_nudge_policy.npz: the
# learner trains and saves whatever file it is given. Gone before and after.
pol = (ROOT + "/harness/tmp/ghost_test_policy.npz")
os.makedirs(os.path.dirname(pol), exist_ok=True)
if os.path.exists(pol): os.remove(pol)
try:
    for seed in (1, 2):
        run("learn", seed=seed, policy=pol); run("slime", seed=seed)
finally:
    if os.path.exists(pol): os.remove(pol)