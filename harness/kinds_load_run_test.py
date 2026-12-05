"""The real finder loop (headless, the lead harness's fake dish) with a full
census of kinds, timed: the 2026-11-15 stall, reproduced and fixed.

On the rig the kinds piled up, and the Kinds status line, rebuilt every frame,
did several Bessel-zero searches per kind (~3 ms a kind): with 20-40 kinds the
loop slowed to a crawl and the drive's audio callback starved. The fake dish
only ever makes one kind, so the running census is seeded with 48 here.

    0-15 s   as it comes (one kind)
    15-32 s  48 kinds, the fixed status line
    32-48 s  48 kinds, the old uncached status line put back, for comparison

Frames are counted where the loop hands each frame to kinds.

    python3 harness/kinds_load_run_test.py
"""
import os, runpy, sys, threading, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "build"))
sys.path.insert(0, os.path.join(HERE, ".."))
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
import kinds, modes
ports = headless_tk.fake_midi(hg)

made, frames = [], []
_init, _update = kinds.Kinds.__init__, kinds.Kinds.update
def init(self, *a, **k):
    _init(self, *a, **k); made.append(self)
def update(self, *a, **k):
    frames.append(time.time())
    return _update(self, *a, **k)
kinds.Kinds.__init__, kinds.Kinds.update = init, update

def seed(k):
    rng = np.random.default_rng(0)
    k.silent = k.silent if k.silent is not None else np.zeros((192, 192), np.float32)
    k.silent_n = max(k.silent_n, 8); k.spread = k.spread or 0.1
    for i in range(1, 49):
        x = rng.random(8 * 25); x /= np.linalg.norm(x)
        k.kinds[1000 + i] = dict(id=1000 + i, proto=x, n=5, first_t=0, last_t=time.monotonic(),
                                 hz={int(rng.choice([30, 45, 60, 75])): 5}, amp=[.1, .15],
                                 definition=[.4, .6], next={}, restless=0.02)
    k.latest = dict(kind=1001, new=False, distance=0.01, spread=0.1, count=len(k.kinds))
    k._looks += 1
    k.MAX_KINDS = 1000            # keep the seeded census while the loop runs

marks = {}
def script():
    t0 = time.time()
    while time.time() - t0 < 15: time.sleep(0.2)
    marks["seeded"] = time.time(); seed(made[-1])
    while time.time() - t0 < 32: time.sleep(0.2)
    marks["old"] = time.time()
    kinds.Kinds.status = kinds.Kinds._status                     # rebuilt every frame
    kinds.Kinds.allowed = lambda self, hz: modes.dish_modes(      # no cache
        hz, getattr(self.modes, "radius_mm", 20.0), getattr(self.modes, "depth_mm", 5.0))[1]
    kinds.Kinds._chance_cache = None
    made[-1]._chance_cache = None
    def chance(self, hz, pairs=False):      # as it was: one search per call
        allowed = self.allowed(hz)
        return sum(kinds.explain(q, allowed, pairs=pairs) is not None
                   for q in range(2, self.ORDERS + 1)) / (self.ORDERS - 1)
    kinds.Kinds.chance = chance
threading.Thread(target=script, daemon=True).start()

sys.argv = [os.path.join(HERE, "lead_harness.py"), "48", "60", "15", "nosend"]
os.environ["LEAD_ARGS"] = "--autostart"
runpy.run_path(sys.argv[0], run_name="__main__")

def fps(a, b):
    n = sum(1 for t in frames if a + 2 <= t < b)       # skip 2 s after each change
    return n / max(b - a - 2, 1e-9)
start, end = frames[0], frames[-1]
plain, fixed, old = fps(start + 3, marks["seeded"]), fps(marks["seeded"], marks["old"]), fps(marks["old"], end)
print(f"\nKINDS LOAD: frames per second  one kind {plain:.1f}  |  48 kinds, fixed {fixed:.1f}  |  48 kinds, old {old:.1f}")
assert fixed > 0.8 * plain, "with the fix, a full census costs the loop next to nothing"
assert old < 0.7 * fixed, "the old status line was the stall"
print("KINDS LOAD: checks passed")
