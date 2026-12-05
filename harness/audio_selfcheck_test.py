import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""The driver's self-check on the REAL callback: every normal operation must
read 0 discontinuities / 0 clipped blocks; a phase jump and a forced clip must
be caught. No audio device is touched."""
import sys
import numpy as np
sys.path.insert(0, (ROOT + "/build"))
import cymatic_resonance_finder_hypergraph as hg

SR, BLK = 44100, 4096
def blocks(d, n):
    for _ in range(n):
        buf = np.zeros((BLK, 1), dtype=np.float32)
        d._callback(buf, BLK, None, None)

d = hg.SineDriver(freq=60.0, amp=0.0, samplerate=SR, blocksize=BLK)
steps = [
    ("start 0 -> 0.30",            lambda: d.set_amp(0.30), 8),
    ("learner tastes +-0.004",     lambda: d.set_amp(0.304), 2),
    ("taste back",                 lambda: d.set_amp(0.300), 2),
    ("glide 0.30 -> 0.99",         lambda: d.set_amp(0.99), 6),
    ("retune 120 -> 45 Hz, drop",  lambda: (d.set_freq(45.0), d.set_amp(0.18)), 8),
    ("dial note 75 Hz in",         lambda: d.set_note(75.0, 0.05), 4),
    ("note level up",              lambda: d.set_note(75.0, 0.09), 4),
    ("note swapped to 90 Hz",      lambda: d.set_note(90.0, 0.06), 4),
    ("note out",                   lambda: d.set_note(None, 0), 4),
    ("chord 45+60+75",             lambda: d.set_partials([(45.0, 0.2), (60.0, 0.2), (75.0, 0.2)]), 6),
    ("chord released",             lambda: d.set_partials([(45.0, 0.2)]), 6),
    ("pulse step (slew=inf)",      lambda: d.set_amp(0.6, slew=float("inf")), 3),
    ("stop",                       lambda: d.set_amp(0.0), 8),
]
for name, act, n in steps:
    j0, c0 = d.jumps, d.clips
    act(); blocks(d, n)
    print(f"  {name:28s} discontinuities {d.jumps - j0}   clipped {d.clips - c0}")
print(f"NORMAL OPERATION TOTAL: discontinuities {d.jumps}, clipped blocks {d.clips}\n")

# a real click: the phase jumps by a quarter turn between blocks
d.set_freq(60.0); d.set_amp(0.3); blocks(d, 8)
j0 = d.jumps
with d._lock:
    d._phase += np.pi / 2
blocks(d, 1)
print(f"INJECTED phase jump: caught {d.jumps - j0} (worst {d._jump_worst:.1f}x)")

# a real clip: force a partial past the ceiling
c0 = d.clips
with d._lock:
    d._partials[75.0] = [0.9, 0.0, 0.9]
blocks(d, 2)
print(f"INJECTED overload: clipped blocks {d.clips - c0}")
print("health():", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.health().items()})
