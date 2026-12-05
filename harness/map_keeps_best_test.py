"""Does the map keep what it found? Closed-loop replay of REAL answers.

Every answer the rig logged for one frequency goes in a bag by amplitude. The real
DishMap picks an amplitude, gets a real answer drawn from that amplitude's bag,
learns, and picks again. Counts how often it leaves for somewhere far, how much
time it spends on a moving pattern, and below where a pattern forms.

    python3 harness/map_keeps_best_test.py [log]
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import nudge_controller as nc

LOG = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.expanduser("~/Downloads/cymagic_finder.log")
rows, freq = [], None
for line in open(LOG, errors="replace"):
    m = re.search(r"New search: ([\d.]+) Hz", line)
    if m:
        freq = float(m.group(1))
    m = re.search(r"\[LEARN +\d+\] amp=([\d.]+) -> score=([\d.]+).*def=([\d.]+) still=([\d.]+) motion=(\d+)%", line)
    if m and freq:
        rows.append([freq] + [float(x) for x in m.groups()] + [float("nan")])
    m = re.search(r"\[SCORE\].*features=(\d+) silent=(\d+)", line)
    if m and rows and rows[-1][-1] != rows[-1][-1]:
        rows[-1][-1] = float(m.group(1))
a = np.array(rows)
FREQ = float(np.bincount(a[:, 0].astype(int)).argmax())
a = a[a[:, 0] == FREQ]
BIN = nc.DishMap(0.0, 1.0).amps[1] - nc.DishMap(0.0, 1.0).amps[0]
print(f"{FREQ:.0f} Hz: {len(a)} real answers, amp {a[:, 1].min():.3f}-{a[:, 1].max():.3f}")


def answer(rng, amp):
    """A real logged answer from the nearest amplitude that has any."""
    # Past what the rig answered there is no real answer to draw. Quieter than it
    # ever went reads as no pattern, not as the quietest answer it did log.
    if amp < a[:, 1].min() - 0.005:
        return np.array([FREQ, amp, 0.0, 0.0, 1.0, 0.0, 14.0])
    d = np.abs(a[:, 1] - amp)
    pool = a[d <= d.min() + 0.004]
    return pool[rng.integers(len(pool))]


USE_FEATURES = "--no-features" not in sys.argv
greens = []


def run(seed, steps=300):
    rng = np.random.default_rng(seed)
    m = nc.DishMap(0.0, 1.0)
    amp = float(a[0, 1])
    picks, scale = [], max(a[:, 2].max() * 0.8, 1e-3)
    for _ in range(steps):
        _f, _amp, resp, de, st, mo, feat = answer(rng, amp)
        if USE_FEATURES and feat == feat:
            de = max(de, max(0.0, min(1.0, (feat - 28.0) / (38.5 - 28.0))))
        formed = max(0.0, min(1.0, (de - 0.6) / 0.3))
        crisp = max(0.0, min(1.0, resp / (0.25 * scale)))
        food = formed * (0.4 + 0.6 * crisp) * st
        m.update(amp, food, gone=formed <= 0 and mo < 40, moving=(formed > 0 and st <= 0.1) or mo >= 40,
                 definition=de, stillness=st, crisp=crisp)
        amp = m.target(amp)[0]
        picks.append(amp)
        c = m.confirmed_best()
        if c is not None:
            k = m.idx(c[0])
            assert m.fresh_n[k] >= m.CONFIRM_ANSWERS, "green line on an amplitude not measured enough"
            greens.append((seed, c[0]))
        else:
            greens.append((seed, None))
    return np.array(picks)


stats = []
for seed in range(20):
    p = run(seed)
    moving = np.array([np.abs(a[:, 1] - x).argmin() for x in p])
    stats.append(((np.abs(np.diff(p)) > 0.03).sum(), a[moving, 5].mean(), float(np.median(p[-100:])), p[-100:].std()))
s = np.array(stats)
print(f"big jumps per 300 answers  {s[:, 0].mean():6.1f}")
print(f"mean motion where it goes  {s[:, 1].mean():6.1f}%")
print(f"settles at amp             {np.median(s[:, 2]):6.3f}  (across runs {s[:, 2].min():.3f}-{s[:, 2].max():.3f})")
print(f"wander in last 100 answers {s[:, 3].mean():6.4f}")
g = [(sd, x) for sd, x in greens]
on = np.array([x for _sd, x in g if x is not None])
moves = sum(1 for (s0, x0), (s1, x1) in zip(g, g[1:]) if s0 == s1 and x0 is not None and x1 is not None and abs(x1 - x0) > 0.015)
print(f"green line: shown {100 * len(on) / len(g):.0f}% of the time, moved {moves / 20:.1f} times per run; "
      f"always on a measured amp (checked each answer)")
if len(on):
    print(f"green line amp {on.min():.3f}-{on.max():.3f}, median {np.median(on):.3f}; mean motion there "
          f"{a[np.array([np.abs(a[:, 1] - x).argmin() for x in on]), 5].mean():.1f}%")
