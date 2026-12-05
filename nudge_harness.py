"""
Offline harness for `NudgeController` -- a synthetic dish, no camera, no coil.

The dish here is a caricature with the three regimes Jeff describes and the
two things that trip a step-based ramp:

  rings   (amp below onset)     low score, rising slowly
  pattern (onset .. chaos)      a peak at `a_res`, width `w`
  chaos   (above)               score collapses, noise doubles

  hysteresis  once the pattern has formed it survives below the onset it
              needed to form, so the way down is not the way up
  lag         the surface takes ~`tau` seconds to answer a change
  drift       `a_res` walks during the run (evaporation), so the right
              amplitude at the start is the wrong one at the end

The score is then pushed through the same 30-sample rolling window the real
`StabilityScorer` uses at ~5 TDA updates/s, so the controller sees the same
lag it will see on the rig. Simulated clock; runs far faster than real time.

  python3 nudge_harness.py             # three scenarios, summary each
  python3 nudge_harness.py --plot      # also write nudge_harness.png
"""

import argparse
import collections
import random

import numpy as np

from nudge_controller import NudgeController, NeuralNudger, ResonanceMap
from slime_mold import SlimeMoldNudger


class SyntheticDish:
    def __init__(self, a_res=0.30, w=0.06, s_peak=1.2, a_on=0.20, hyst=0.04,
                 a_chaos_over=0.08, tau=1.5, noise=0.04, drift=0.0, seed=1):
        self.a_res = a_res
        self.w = w
        self.s_peak = s_peak
        self.a_on = a_on
        self.hyst = hyst
        self.a_chaos_over = a_chaos_over
        self.tau = tau
        self.noise = noise
        self.drift = drift              # amp units per second of a_res walk
        self.rng = random.Random(seed)
        self.r = 0.02                   # the surface's current (lagged) score
        self.in_pattern = False
        self.t = 0.0

    def regime(self, amp):
        onset = self.a_on - (self.hyst if self.in_pattern else 0.0)
        if amp < onset:
            return "rings"
        if amp > self.a_res + self.a_chaos_over:
            return "chaos"
        return "pattern"

    def target(self, amp):
        reg = self.regime(amp)
        if reg == "rings":
            return 0.03 + 0.12 * (amp / max(self.a_on, 1e-3))
        if reg == "chaos":
            # A sudden collapse from a still-high pattern score, then worse
            # the further past the edge -- "the shape starts moving".
            over = amp - (self.a_res + self.a_chaos_over)
            edge = 0.15 + self.s_peak * np.exp(-(self.a_chaos_over / self.w) ** 2)
            return max(0.08, 0.6 * edge - 2.0 * over)
        return 0.15 + self.s_peak * np.exp(-((amp - self.a_res) / self.w) ** 2)

    def step(self, amp, dt):
        self.t += dt
        self.a_res += self.drift * dt
        reg = self.regime(amp)
        self.in_pattern = reg == "pattern"
        tgt = self.target(amp)
        self.r += (tgt - self.r) * min(1.0, dt / self.tau)
        n = self.noise * (2.0 if reg == "chaos" else 1.0)
        return max(0.0, self.r + self.rng.gauss(0.0, n))


class FakeScorer:
    """Same 30-sample rolling mean as StabilityScorer.score sees."""
    def __init__(self, window=30):
        self.window = window            # the controller reads this, as it
        self.hist = collections.deque(maxlen=window)   # does off the real scorer
        self.mean_h1 = 0.0

    def update(self, s):
        self.hist.append(s)

    @property
    def score(self):
        return float(np.mean(self.hist)) if self.hist else 0.0


def run_scenario(name, dish, memory, freq, secs, verbose=False, trace=None,
                 policy_path=None, neural=False, seed=0, slime=None):
    sim = {"t": 0.0}
    clock = lambda: sim["t"]
    if slime is not None:
        # `slime` is the class to run (SlimeMoldNudger or a subclass with
        # the tube rule filled in); the body lives in RAM for the scenario.
        ctl = slime(freq=freq, amp_min=0.0, amp_max=0.85, amp_lock_min=0.06,
                    memory=memory, clock=clock, verbose=verbose)
    elif neural:
        ctl = NeuralNudger(freq=freq, amp_min=0.0, amp_max=0.85,
                           amp_lock_min=0.06, memory=memory, clock=clock,
                           verbose=verbose, policy_path=policy_path, seed=seed)
    else:
        ctl = NudgeController(freq=freq, amp_min=0.0, amp_max=0.85,
                              amp_lock_min=0.06, memory=memory, clock=clock,
                              verbose=verbose)
    scorer = FakeScorer()
    dt = 1.0 / 30.0
    tda_every = 6                       # ~5 TDA updates/s
    first_peak = None
    errs = []                           # (t, |amp - a_res|) once on peak
    i = 0
    amp = 0.0
    while sim["t"] < secs:
        i += 1
        s = dish.step(amp, dt)
        if i % tda_every == 0:
            scorer.update(s)
        amp = ctl.tick(scorer)
        sim["t"] += dt
        if trace is not None and i % 15 == 0:
            trace.append((sim["t"], amp, dish.a_res, scorer.score, ctl.on_peak))
        if ctl.on_peak:
            if first_peak is None:
                first_peak = sim["t"]
            # judge the controller's belief about the top, not the dither
            errs.append((sim["t"], abs((ctl._top if ctl._top is not None else amp) - dish.a_res)))
    print(f"\n── {name} ──")
    print(f"   nudges: {ctl._nudges}   first ON PEAK at: "
          f"{'never' if first_peak is None else f'{first_peak:.0f}s'}")
    e = np.asarray([x[1] for x in errs])
    if e.size:
        late = e[e.size // 2:]
        print(f"   |top - a_res| while on peak: mean {e.mean():.4f}  "
              f"max {e.max():.4f}   (second half: mean {late.mean():.4f})  "
              f"on peak {100.0 * e.size / max(1, int(secs * 30)):.0f}% of the run")
    top = ctl._top if getattr(ctl, "_top", None) is not None else float("nan")
    print(f"   final: top={top:.4f}  amp={amp:.4f}  a_res={dish.a_res:.4f}  "
          f"map best={ctl.best_amp:.4f}  memory={len(memory)} answers")
    if slime is not None:
        held = [abs(x[1] - dish.a_res) for x in trace[len(trace) // 2:]] if trace else []
        k = int(np.argmax(ctl.D))
        print(f"   body: thickest at {ctl.amps[k]:.3f} (D {ctl.D[k]:.2f}), "
              f"{int((ctl.D > ctl.D_MIN + 0.02).sum())} fed tubes, "
              f"{int((ctl.D < ctl.D_MIN * 0.6).sum())} starved   "
              f"|amp - a_res| over 2nd half of run: "
              f"{(np.mean(held) if held else float('nan')):.4f}")
    if neural:
        import math as _m
        sig = ctl.step_max * max(ctl.policy.SIG_FLOOR, _m.exp(float(ctl.policy.p["log_sig"][0])))
        mid = e[e.size // 2:] if e.size else e
        held = [abs(x[1] - dish.a_res) for x in trace[len(trace) // 2:]] if trace else []
        print(f"   policy: {ctl.policy.updates} updates, sigma={sig:.4f}  "
              f"|amp - a_res| over 2nd half of run: "
              f"{(np.mean(held) if held else float('nan')):.4f}")
    return ctl, first_peak, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--slime", action="store_true",
                    help="run the slime mold instead of the hand rules")
    args = ap.parse_args()
    slime = SlimeMoldNudger if args.slime else None

    memory = ResonanceMap()             # in-RAM; shared across scenarios
    traces = {}

    # 1. Cold: nothing known, peak at 0.30 drifting up to ~0.40 over 6 min.
    tr = []
    run_scenario("cold start + drift  (a_res 0.30 -> 0.40 over 6 min)",
                 SyntheticDish(a_res=0.30, drift=0.10 / 360.0, seed=1),
                 memory, 60.0, 360.0, args.verbose, tr, slime=slime)
    traces["cold+drift"] = tr

    # 2. Revisit the same frequency a little later: the peak has moved a bit
    #    since the map last saw it. Memory should make this fast.
    tr = []
    run_scenario("revisit 60 Hz, peak moved a little  (a_res 0.37)",
                 SyntheticDish(a_res=0.37, seed=2),
                 memory, 60.0, 120.0, args.verbose, tr, slime=slime)
    traces["revisit near"] = tr

    # 3. Revisit after the dish has changed a lot (refilled): memory is wrong
    #    and must be overruled by the live answers, not argued with.
    tr = []
    run_scenario("revisit 60 Hz, dish refilled  (a_res back at 0.30)",
                 SyntheticDish(a_res=0.30, seed=4),
                 memory, 60.0, 150.0, args.verbose, tr, slime=slime)
    traces["revisit far"] = tr

    # 4. A neighbour frequency whose real peak is elsewhere: the prior should
    #    help start, and the live answers must override it.
    tr = []
    run_scenario("62 Hz, prior from 60 Hz but true peak at 0.24",
                 SyntheticDish(a_res=0.24, seed=3),
                 memory, 62.0, 150.0, args.verbose, tr, slime=slime)
    traces["neighbour"] = tr

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(traces), 1, figsize=(10, 3.2 * len(traces)))
        for ax, (name, tr) in zip(np.atleast_1d(axes), traces.items()):
            t = [x[0] for x in tr]
            ax.plot(t, [x[1] for x in tr], label="amp (drive)")
            ax.plot(t, [x[2] for x in tr], "--", label="a_res (true peak)")
            ax.plot(t, [x[3] for x in tr], alpha=0.5, label="score (seen)")
            on = [x[0] for x in tr if x[4]]
            if on:
                ax.axvspan(on[0], t[-1], color="green", alpha=0.08, label="on peak")
            ax.set_title(name); ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig("nudge_harness.png", dpi=110)
        print("\n   wrote nudge_harness.png")


if __name__ == "__main__":
    main()
