import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""Wander test: once the learner has found the best pattern, how much does it
keep leaving it for worse places, and how often does the best line itself move
to a worse place and back?

Jeff, 2026-10-02: "it will go from a more complete and detailed cymatic for
higher amplitude or lower rings and not realize its going worse, then go back,
then try something worse again."

The dish is tonight_test's 60 Hz caricature (rings below the onset, a formed
window, chaos above, hysteresis, shimmer that rises with amplitude and varies
answer to answer). The TRUE quality of a place is what the eye wants: a formed
pattern, best at the score peak a_res, nothing in rings or chaos. Measured from
the first HOLD onward, per answer:

  away       the answer was taken somewhere other than the best the map held
             when it chose the move (a taste, a reflex, a leap)
  worse      ... and that place is truly worse than the best by > 0.1
  rings/chaos  the answer landed in rings or chaos
  re-ask     a worse place the map had ALREADY measured as worse than the best
             (it knew, and asked again)
  line moves the chart's best line moved; "to worse" = to a truly worse place;
             "back" = it later returned to an amp it had held before

  python3 harness/wander_test.py            # 3 seeds, summary
  python3 harness/wander_test.py --trace 1  # also print seed 1's line moves
"""
import sys, os, argparse
sys.path.insert(0, (ROOT + ""))
sys.path.insert(0, (ROOT + "/harness"))
import numpy as np
import nudge_harness as H
import nudge_controller as NC
from nudge_controller import NeuralNudger, ResonanceMap, Codex

# Count the map's doubt wipes (DishMap.update's monotone-edge rule) without
# changing it: a "gone" answer where food was expected halves everything
# BELOW it, a "moving" one everything above. WIPES gets (kind, bin, best bin).
WIPES = []
_update = NC.DishMap.update
def _counting_update(self, amp, food, gone=False, moving=False, **kw):
    k = self.idx(amp)
    expected = (1.0 - self.WORST_W) * self.mean[k] + self.WORST_W * self.worst[k] if self.n[k] > 0 else 0.0
    if expected >= 0.4 and (gone or moving):
        WIPES.append(("rings" if gone else "moving", k, getattr(self, "_best_k", None)))
    return _update(self, amp, food, gone=gone, moving=moving, **kw)
NC.DishMap.update = _counting_update


def quality(dish, amp):
    """What the eye wants, at steady state, from a dish that has formed."""
    onset = dish.a_on - dish.hyst
    if amp < onset or amp > dish.a_res + dish.a_chaos_over:
        return 0.0
    return float(np.exp(-((amp - dish.a_res) / dish.w) ** 2))


def run(seed, secs=900, trace=False, edge=0.06, shimmer_k=10.0, score_noise=0.0):
    codex = Codex(); memory = ResonanceMap()
    memory.add(0.0, 60.0, 0.205, 0.45); memory.add(0.0, 60.0, 0.0, 0.002)
    sim = {"t": 0.0}; rng = np.random.default_rng(seed)
    WIPES.clear()
    dish = H.SyntheticDish(a_res=0.24, a_on=0.17, hyst=0.02, w=0.06, a_chaos_over=edge, seed=seed)
    ctl = NeuralNudger(freq=60.0, amp_min=0.0, amp_max=0.62, amp_lock_min=0.06, memory=memory,
                       clock=lambda: sim["t"], verbose=False, codex=codex, policy_path=None, seed=seed)
    BIN = 0.0025
    scorer = H.FakeScorer(); dt = 1 / 30; i = 0; amp = 0.0; noise = 0.01; last = 0
    shimmer = 1.0
    gain = 1.0                          # answer-scale score swing, as measured on the rig
    started = None; prev_best = None
    n = away = worse = rings = chaos = reask = 0
    moves = to_worse = back = 0
    held_amps = []; log = []
    measured = {}                       # bin -> list of qualities seen there (truth, for re-ask)
    while sim["t"] < secs:
        i += 1
        s = dish.step(amp, dt)
        if i % 6 == 0: scorer.update(s * gain)
        if i % 150 == 0:
            shimmer = rng.uniform(0.6, 1.6)
            gain = max(0.2, 1.0 + score_noise * rng.normal())
        reg = dish.regime(amp)
        x = 1.3 if reg == "rings" else (25.0 if reg == "chaos" else (5.0 + shimmer_k * max(0.0, amp - 0.18) / 0.07) * shimmer)
        ctl.sense(0.0, 0.0, noise * x * (1 + rng.normal(0, 0.05)))
        if ctl.dishmap is not None and ctl._map_target:
            ctl.dishmap._best_k = ctl.dishmap.idx(ctl._map_target[0])
        amp = ctl.tick(scorer); sim["t"] += dt
        if ctl._nudges == last:
            continue
        last = ctl._nudges
        mt = ctl._map_target
        if started is None:
            if ctl._hold is not None:
                started = sim["t"]; prev_best = mt[0] if mt else None
                held_amps.append(prev_best)
            continue
        a = ctl.current_amp             # the amp this answer was taken at
        r = dish.regime(a)
        qa, qb = quality(dish, a), quality(dish, prev_best)
        n += 1
        k = int(round(a / BIN))
        if abs(a - prev_best) > BIN / 2:
            away += 1
            if qa < qb - 0.1:
                worse += 1
                if k in measured:
                    reask += 1
        measured.setdefault(k, []).append(qa)
        rings += r == "rings"; chaos += r == "chaos"
        if mt and abs(mt[0] - prev_best) > BIN / 2:
            moves += 1
            qn = quality(dish, mt[0])
            w = qn < qb - 0.1
            to_worse += w
            b = any(abs(mt[0] - h) <= BIN / 2 for h in held_amps)
            back += b
            held_amps.append(mt[0])
            log.append(f"    t={sim['t']:5.0f}s  best {prev_best:.4f} (q {qb:.2f}) -> {mt[0]:.4f} (q {qn:.2f})"
                       f"{'  WORSE' if w else ''}{'  back' if b else ''}   answered at {a:.4f} [{r}]")
            prev_best = mt[0]
    if started is None:
        print(f"seed {seed}: never held"); return
    pct = lambda v: f"{100 * v / max(n, 1):3.0f}%"
    print(f"seed {seed}: first hold {started:4.0f}s | {n:3d} answers after | away {pct(away)} | "
          f"worse {pct(worse)} (re-asks {reask}) | rings {pct(rings)} chaos {pct(chaos)} | "
          f"line moves {moves} (to worse {to_worse}, back {back}) | final best {prev_best:.4f} "
          f"q {quality(dish, prev_best):.2f} (peak {dish.a_res:.2f})")
    hit = [w for w in WIPES if w[2] is not None and
           ((w[0] == "rings" and w[1] + 2 > w[2]) or (w[0] == "moving" and w[1] - 1 <= w[2]))]
    print(f"         doubt wipes: {len(WIPES)} ({sum(w[0] == 'rings' for w in WIPES)} 'rings' -> everything below, "
          f"{sum(w[0] == 'moving' for w in WIPES)} 'moving' -> everything above); "
          f"{len(hit)} covered the best place, of which {sum(w[0] == 'rings' and w[1] > w[2] for w in hit)} "
          f"were 'rings' read ABOVE it")
    if trace:
        print("\n".join(log) if log else "    (the line never moved)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=int, default=0, help="print this seed's line moves")
    ap.add_argument("--secs", type=float, default=900)
    ap.add_argument("--edge", type=float, default=0.06,
                    help="breakup edge above the score peak (tonight_test: 0.06; the most detailed pattern "
                         "sitting just under the breakup: ~0.015)")
    ap.add_argument("--shimmer", type=float, default=10.0,
                    help="how fast motion rises across the window (tonight_test: 10)")
    ap.add_argument("--score-noise", type=float, default=0.0,
                    help="answer-to-answer score swing at a fixed amp (the rig on 10-02: 0.24-0.34)")
    args = ap.parse_args()
    for seed in (1, 2, 3):
        run(seed, args.secs, trace=(seed == args.trace), edge=args.edge, shimmer_k=args.shimmer,
            score_noise=args.score_noise)
