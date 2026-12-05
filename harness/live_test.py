"""live.py: a part of the program changed while it runs.

A throwaway module in harness/tmp is wrapped, run, and rewritten under it:
a new version takes over keeping what the old one learned; a version that
doesn't load leaves the running one alone; a version that fails on its
first call is put back; a part whose own code fails stops quietly and comes
back when its file is saved. No exception ever reaches the caller.

    python3 harness/live_test.py
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "tmp", "live_test")
os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, TMP)
sys.path.insert(0, os.path.dirname(HERE))
import live

PATH = os.path.join(TMP, "live_probe.py")
stamp = [time.time_ns() - 10**12]
def write(src):
    with open(PATH, "w") as f:
        f.write(src)
    stamp[0] += 2 * 10**9            # a later time each save, whole seconds apart
    os.utime(PATH, ns=(stamp[0], stamp[0]))

V1 = '''
class Probe:
    def __init__(self):
        self.n = 0
    def update(self, x):
        self.n += x
        return self.n
    def status(self):
        return f"v1 n={self.n}"

class Bad:
    def update(self, x):
        raise RuntimeError("bad from the start")
    def status(self):
        return "bad"
'''
write(V1)
import live_probe

said = []
live.Live.CHECK_S = 0.0
p = live.Live(lambda: live_probe.Probe(), log=said.append)
for _ in range(3):
    p.update(1)
assert p.n == 3 and p.status() == "v1 n=3"

# A new version: keeps n, gains an attribute its __init__ adds.
write(V1.replace('self.n = 0', 'self.n = 0\n        self.seen = []')
        .replace('self.n += x', 'self.n += x\n        self.seen.append(x)')
        .replace('f"v1 n={self.n}"', 'f"v2 n={self.n} seen={self.seen}"'))
assert p.update(5) == 8, "the running part kept n and ran the new update"
assert p.seen == [5] and p.reloads == 1
assert p.status() == "[new version] v2 n=8 seen=[5]"
assert "new version running" in said[-1]

# A version that doesn't load: the running one carries on.
write("class Probe(:\n")
assert p.update(1) == 9 and p.status().endswith("v2 n=9 seen=[5, 1]")
assert "didn't load" in said[-1] and p.reloads == 1

# A version that loads but fails on the water: put back to the one before.
write(V1.replace('self.n = 0', 'self.n = 0\n        self.seen = []')
        .replace('self.n += x', 'raise ValueError("v3 fails")')
        .replace('f"v1 n={self.n}"', '"v3"'))
assert p.reloads == 1
assert p.update(1) is None, "the failing call returns nothing instead of raising"
assert p.reloads == 2 and "put back" in said[-1] and "v3 fails" in said[-1]
assert p.update(1) == 10 and "v2 n=10" in p.status(), "the version before runs again"

# Attributes set through the wrapper land on the part.
p.extra = 7
assert p.part.extra == 7

# A part whose own code fails, with nothing to fall back on: it stops, says
# so once, and comes back when its file is saved.
b = live.Live(lambda: live_probe.Bad(), log=said.append)
assert b.update(1) is None and b.broken is not None
n_said = len(said)
assert b.update(1) is None and len(said) == n_said, "stopped quietly, not every frame"
assert "stopped on an error" in b.status()
write(V1.replace('raise RuntimeError("bad from the start")', 'return "fixed"'))
assert b.update(1) == "fixed" and b.broken is None

# The other part saw the same save and took it too.
assert p.update(1) == 11 and p.status().startswith("[new version] v1")

print("\n".join("  " + s.splitlines()[0] for s in said))
import shutil
shutil.rmtree(TMP, ignore_errors=True)
print("Live reload checks passed")
