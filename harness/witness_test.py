"""The witness on water that changes with the drive: the dish's own pictures
(harness/data), blended from silent to patterned by a level that follows the
drive with a lag, with camera noise and strobe flicker. Does it learn to see
and predict without labels, and does its pool improve? Synthetic water shows
the loop works; it says nothing about what it will learn on the real dish.
"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from witness import Witness

rng = np.random.default_rng(2)
sil = cv2.imread(os.path.join(HERE, "data", "dish_silent.png"), 0).astype(np.float32)
pat = cv2.imread(os.path.join(HERE, "data", "dish_full75.png"), 0).astype(np.float32)
w = Witness()
t, level, fps = 0.0, 0.0, 10.0
def frame(amp):
    global t, level
    target = float(np.clip((amp - 0.15) / 0.05, 0, 1))
    level += (target - level) * (1 / fps) / 2.0                 # the water takes ~2 s
    g = sil * (1 - level) + pat * level
    g = g * (1 + 0.08 * rng.normal()) + rng.normal(0, 2, g.shape)
    t += 1 / fps
    return np.clip(g, 0, 255), amp
for _ in range(30):
    w.observe(frame(0.0)[0], 0.0, 75.0, t, view=1)
assert w.latest is None, "nothing claimed before it has watched"
levels = [0.10, 0.14, 0.17, 0.20, 0.16, 0.12, 0.19, 0.15, 0.21, 0.13, 0.18]
seen = []
for rep in range(6):
    for amp in levels:
        for _ in range(int(8 * fps)):
            g, a = frame(amp)
            s = w.observe(g, a, 75.0, t, view=1)
    seen.append((s["generation"], s["skill"], s["step_skill"], s["champion"]))
    print(f"after {t / 60:4.1f} min: gen {s['generation']}  skill {s['skill']:+.2f}  "
          f"after a step {s['step_skill']:+.2f}  [{s['champion']}]")
print(w.status())
assert s["skill"] >= 0, "the champion is never worse than 'nothing will change'"
assert s["step_skill"] > 0.1, "it predicts what a drive change does better than no-change"
assert s["generation"] >= 3, "the pool turned over"
assert seen[-1][2] >= seen[0][2] - 0.05, "it did not get worse with more water"
before = w.latest["looks"]
w.observe(frame(0.2)[0], 0.2, 75.0, t, view=2)
assert w.n_looks == 0, "a moved mask starts the seeing over"
print("Witness checks passed")
