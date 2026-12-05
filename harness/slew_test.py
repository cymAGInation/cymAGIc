import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""Drive the REAL SineDriver._callback and measure how fast the output can
change. Reproduces the pop: the 0.99 -> 0.26 retune from the 2026-09-29 log.

No audio device is touched -- the callback is called directly, exactly as
CoreAudio would call it.
"""
import sys
import numpy as np
sys.path.insert(0, (ROOT + "/build"))
import cymatic_resonance_finder_hypergraph as hg

SR, BLK = 44100, 4096
BLK_MS = BLK / SR * 1000.0


def run(d, target, blocks, slew=None, freq=None):
    """Feed `blocks` callbacks after aiming at `target`; return the envelope
    (one |max| per block) and the worst sample-to-sample jump anywhere."""
    if freq is not None:
        d.set_freq(freq)
    d.set_amp(target, slew=slew) if slew is not None else d.set_amp(target)
    env, worst, tail = [], 0.0, None
    for _ in range(blocks):
        buf = np.zeros((BLK, 1), dtype=np.float32)
        d._callback(buf, BLK, None, None)
        x = buf[:, 0].astype(np.float64)
        env.append(float(np.abs(x).max()))
        seq = x if tail is None else np.concatenate([[tail], x])
        worst = max(worst, float(np.abs(np.diff(seq)).max()))
        tail = float(x[-1])
    return env, worst


def amp_rate(env, per_block_ms=BLK_MS):
    """Biggest block-to-block change in the envelope, as units per second."""
    if len(env) < 2:
        return 0.0
    return max(abs(env[k] - env[k - 1]) for k in range(1, len(env))) / (per_block_ms / 1000.0)


print(f"block {BLK} frames @ {SR} Hz = {BLK_MS:.0f} ms   MAX_SLEW = {hg.SineDriver.MAX_SLEW}/s\n")

# ── 1. the logged pop: 120Hz at 0.9905 -> 60Hz at 0.2600 ──
d = hg.SineDriver(freq=120.0, amp=0.0, samplerate=SR, blocksize=BLK)
run(d, 0.9905, 12)                                  # settle at the top
env, worst = run(d, 0.2600, 14, freq=60.0)
print("RETUNE 0.9905 -> 0.2600 @ 60Hz")
print("   envelope per block:", " ".join(f"{e:.3f}" for e in env))
print(f"   blocks to arrive      : {next(k for k, e in enumerate(env) if abs(e - 0.26) < 0.005) + 1}"
      f"  ({(next(k for k, e in enumerate(env) if abs(e - 0.26) < 0.005) + 1) * BLK_MS:.0f} ms)")
print(f"   fastest envelope move : {amp_rate(env):.2f} /s")
print(f"   worst sample step     : {worst:.5f}  (a 60Hz sine at 0.99 steps {0.9905 * 2 * np.pi * 60 / SR:.5f}/sample)\n")

# ── 2. a learner taste: 0.310 -> 0.314 must still be immediate ──
d2 = hg.SineDriver(freq=60.0, amp=0.0, samplerate=SR, blocksize=BLK)
run(d2, 0.310, 8)
env2, _w2 = run(d2, 0.314, 3)
print("TASTE 0.310 -> 0.314")
print("   envelope per block:", " ".join(f"{e:.4f}" for e in env2))
print(f"   arrived in block 1    : {abs(env2[0] - 0.314) < 1e-3}\n")

# ── 3. the pulse probe must keep its edge ──
d3 = hg.SineDriver(freq=60.0, amp=0.0, samplerate=SR, blocksize=BLK)
run(d3, 0.0, 2)
env3, _w3 = run(d3, 0.60, 2, slew=float("inf"))
print("PULSE STEP 0.0 -> 0.60 with slew=inf")
print("   envelope per block:", " ".join(f"{e:.3f}" for e in env3))
print(f"   full amplitude in block 1: {abs(env3[0] - 0.60) < 1e-3}\n")

# ── 4. a note arriving beside the carrier (the dial's level) ──
d4 = hg.SineDriver(freq=60.0, amp=0.0, samplerate=SR, blocksize=BLK)
run(d4, 0.30, 8)
d4.set_note(75.0, 0.084)          # level 0.28 of the carrier
env4 = []
for _ in range(10):
    buf = np.zeros((BLK, 1), dtype=np.float32)
    d4._callback(buf, BLK, None, None)
    env4.append(float(np.abs(buf[:, 0]).max()))
print("NOTE 75Hz @ 0.084 beside a 0.30 carrier")
print("   envelope per block:", " ".join(f"{e:.3f}" for e in env4))
print(f"   fastest envelope move : {amp_rate(env4):.2f} /s")
