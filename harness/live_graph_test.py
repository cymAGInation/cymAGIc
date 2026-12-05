"""live.LiveGraph: the learner changed while it runs.

A stand-in learner (a controller holding a map directly and in a dict, like
NeuralNudger holds its dish map, codex and memory) in harness/tmp is
rewritten under a running instance. Checks: nothing changes before the
first save; a save moves the controller AND what it holds onto the new code,
in place, keeping what they learned; a new version that fails, even deep
inside, is put back and the call is run again on the version before; a
version that can't take over or doesn't load leaves the running one alone
with the module's own names as they were; new state needs a class default
or after_reload, and without one the change is put back, not crashed.

    python3 harness/live_graph_test.py
"""
import os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "tmp", "live_graph_test")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
sys.path.insert(0, TMP)
sys.path.insert(0, os.path.dirname(HERE))
import live

PATH = os.path.join(TMP, "live_learner.py")
stamp = [time.time_ns() - 10**12]
def write(src):
    with open(PATH, "w") as f:
        f.write(src)
    stamp[0] += 2 * 10**9
    os.utime(PATH, ns=(stamp[0], stamp[0]))

V1 = '''
FACTOR = 2

def helper(x):
    return x * FACTOR

class Map:
    def __init__(self):
        self.vals = []
    def add(self, x):
        self.vals.append(x)
        return len(self.vals)

class Learner:
    def __init__(self):
        self.map = Map()
        self.maps = {"a": Map()}
        self.n = 0
    def tick(self, x):
        self.n += 1
        self.map.add(x)
        self.maps["a"].add(-x)
        return self.step(x)
    def step(self, x):
        return helper(x)
    def status(self):
        return f"v1 n={self.n}"
'''
write(V1)
import live_learner
L = live_learner.Learner()
held_by_display = L
said = []
g = live.LiveGraph([L], ["live_learner"], log=said.append)
assert g.check(force=False) is False
for x in (1, 2, 3):
    L.tick(x)
assert type(L) is live_learner.Learner and type(L.map) is live_learner.Map, "nothing changes before a save"

# v2: a new step, a new Map.add that remembers its last value (a class
# default for objects made before the change), a new status.
V2 = (V1.replace("FACTOR = 2", "FACTOR = 3")
        .replace("class Map:\n", "class Map:\n    last = None\n")
        .replace("        self.vals.append(x)\n", "        self.vals.append(x)\n        self.last = x\n")
        .replace('f"v1 n={self.n}"', 'f"v2 n={self.n}"'))
write(V2)
assert g.check(force=True) is True
assert "new version running" in said[-1] and "1 Learner" in said[-1] and "2 Map" in said[-1], said[-1]
assert L.tick(4) == 12, "the new helper and FACTOR run"
assert L.map.last == 4 and L.maps["a"].last == -4, "what the controller holds moved too, dict values included"
assert L.n == 4 and L.map.vals == [1, 2, 3, 4], "everything learned kept"
assert held_by_display is L and L.status() == "v2 n=4"
assert isinstance(L, live_learner.Learner), "the module's own isinstance still holds"

# v3 fails deep inside (Map.add, called from tick): the learner is put back
# to v2 and the tick is run again on it. The caller gets v2's answer.
write(V2.replace("        self.last = x\n", "        self.last = x\n        raise RuntimeError('v3 fails inside')\n")
        .replace('f"v2 n={self.n}"', 'f"v3 n={self.n}"'))
assert g.check(force=True) is True and L.status().startswith("v3")
assert L.tick(5) == 15, "v2 answered the call v3 failed"
assert "failed in Learner.tick()" in said[-1] and "v3 fails inside" in said[-1], said[-1]
assert L.status().startswith("v2") and live_learner.FACTOR == 3 and "v3" not in live_learner.Learner.status.__code__.co_consts
assert type(L) is live_learner.Learner and type(L.map) is live_learner.Map, "back on v2's own classes"
# (the failed call had already counted and filed 5 once; the retry did it again)
assert L.n == 6 and L.map.vals[-2:] == [5, 5]

# A version that removes a class the running learner needs: undone whole.
write(V2.replace("class Map:", "class Mapp:").replace("self.map = Map()", "self.map = Mapp()")
        .replace('{"a": Map()}', '{"a": Mapp()}').replace("FACTOR = 3", "FACTOR = 99"))
assert g.check(force=True) is False and "couldn't take over" in said[-1]
assert live_learner.FACTOR == 3 and hasattr(live_learner, "Map"), "the module's names put back"
assert L.tick(1) == 3

# A file that doesn't load.
write(V2 + "\ndef oops(:\n")
assert g.check(force=True) is False and "didn't load" in said[-1]
assert L.tick(1) == 3 and live_learner.FACTOR == 3

# New state set in __init__ only: objects made before the change don't have
# it, the new code fails on them, and the change is put back.
V5 = (V2.replace("        self.n = 0\n", "        self.n = 0\n        self.hist = []\n")
        .replace("        self.n += 1\n", "        self.n += 1\n        self.hist.append(x)\n"))
write(V5)
assert g.check(force=True) is True
assert L.tick(2) == 6 and "has no attribute 'hist'" in said[-1]
# With a class default it takes.
V6 = (V2.replace("class Learner:\n", "class Learner:\n    hist = None\n")
        .replace("        self.n += 1\n", "        self.n += 1\n        if self.hist is None:\n            self.hist = []\n        self.hist.append(x)\n"))
write(V6)
assert g.check(force=True) is True and L.tick(7) == 21 and L.hist == [7]
# And after_reload runs on every moved object.
write(V6.replace("    def status(self):", "    def after_reload(self):\n        self.hooked = True\n    def status(self):"))
assert g.check(force=True) is True and L.hooked is True

# The original code's own errors still raise, as they always did.
L2 = live_learner.Learner()
g2 = live.LiveGraph([L2], ["live_learner"], log=said.append)
try:
    L2.tick("x" * 0 or None)
except TypeError:
    pass
else:
    raise AssertionError("a plain error with nothing to go back to is raised")

print("\n".join("  " + s.splitlines()[0] for s in said))
shutil.rmtree(TMP, ignore_errors=True)
print("Live learner checks passed")
