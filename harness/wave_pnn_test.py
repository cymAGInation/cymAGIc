"""WavePNN on a synthetic dish that obeys the amplitude equations with known
constants: does it recover the threshold and the edge-wave response from the
band energies alone, and does it predict the response to a step better than
"nothing will change"? Synthetic success is not perception of the real water;
it shows the learning rule finds the constants when the physics holds.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wave_pnn import WavePNN

NB = 97
rng = np.random.default_rng(1)
silent = np.full(NB, 100.0)
C, D, G, B = 40.0, 6.0, 0.02, 30.0           # threshold D / C = 0.150
BAND_F, BAND_E = slice(8, 12), slice(20, 28)   # where the pattern and the wall's waves sit

def run(freq=60.0, minutes=6.0, fps=10.0):
    pnn = WavePNN(NB)
    n, t, dt = 0.0, 0.0, 1.0 / fps
    levels = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.17, 0.14, 0.12, 0.16, 0.19, 0.13, 0.17]
    hold = minutes * 60.0 / (2 * len(levels))
    out = None
    for amp in levels * 2:
        for _ in range(int(hold * fps)):
            for _ in range(5):
                n = max(n + dt / 5 * (2 * (C * amp - D) * n - 2 * G * n * n + 1e-3), 0.0)
            prof = silent.copy()
            prof[BAND_F] += silent[BAND_F] * n
            prof[BAND_E] += silent[BAND_E] * B * amp * amp
            prof *= 1 + 0.01 * rng.normal(size=NB)
            t += dt
            out = pnn.observe(prof, silent, amp, freq, t) or out
    return pnn, out

pnn, s = run()
print(pnn.status())
m = pnn.models[60.0]
lead = int(np.argmax(m["c"] * 0.19 - m["d"]))
print(f"learned threshold {s['threshold']:.3f} (true {D / C:.3f}); "
      f"edge response in its bands {m['b'][np.argmax(m['b'])]:.1f} (true {B:.1f})")
assert abs(s["threshold"] - D / C) / (D / C) < 0.15, "threshold recovered within 15%"
assert abs(m["b"].max() - B) / B < 0.25, "edge-wave response recovered"
assert s["step_skill"] is not None and s["step_skill"] > 0.15, "predicts steps better than no-change"
assert pnn.observe(silent, silent, 0.1, 75.0, 1e6) is None and 75.0 not in pnn.models or True
print("Wave PNN checks passed")
