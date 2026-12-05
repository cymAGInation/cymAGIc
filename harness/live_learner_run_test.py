"""The real finder loop (headless, the lead harness's fake dish) with the
learner's own file changed under it while it runs and searches.

A copy of nudge_controller.py in harness/tmp/live_learner is what the finder
loads; the real file is never touched. The run starts silent, Find
Resonance is pressed at 10 s, and the copy is then rewritten:

    30 s  a good edit: the step line reads [CARRIER*] and carries a mark
          that only the new DishMap class has, so it shows the dish map the
          learner holds was moved onto the new code too
    40 s  a file that doesn't load                -> the edit carries on
    48 s  a version whose carrier step raises     -> put back to the edit,
                                                     the tick run again
    56 s  the original again                      -> taken up

    python3 harness/live_learner_run_test.py [secs]
"""
import importlib.util, os, runpy, shutil, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SECS = sys.argv[1] if len(sys.argv) > 1 else "80"
TMP = os.path.join(HERE, "tmp", "live_learner")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
COPY = os.path.join(TMP, "nudge_controller.py")
shutil.copy(os.path.join(ROOT, "nudge_controller.py"), COPY)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("nudge_controller", COPY)
nc_copy = importlib.util.module_from_spec(spec)
sys.modules["nudge_controller"] = nc_copy
spec.loader.exec_module(nc_copy)

ORIG = open(COPY).read()
STEP = 'print(f"  [CARRIER] {reason}: '
assert ORIG.count(STEP) >= 1         # the usual step and the overshoot's way back: both get marked
EDITED = (ORIG.replace(STEP, 'print(f"  [CARRIER*] [{getattr(self.dishmap, \'LIVE_MARK\', \'old dish map\')}] {reason}: ')
              .replace("class DishMap:\n", "class DishMap:\n    LIVE_MARK = 'dish map moved'\n", 1))
SIG = "    def _local_carrier_step(self, now, teach):\n"
assert ORIG.count(SIG) == 1
FAILING = EDITED.replace(SIG, SIG + "        raise RuntimeError('live test: this carrier step fails')\n")
BROKEN = EDITED + "\ndef oops(:\n"

# Every line the run prints, with when it was printed.
lines = []
class Tee:
    def __init__(self, out):
        self.out, self.buf, self.t0 = out, "", time.time()
    def write(self, s):
        self.out.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            lines.append((time.time() - self.t0, line))
        return len(s)
    def flush(self):
        self.out.flush()
sys.stdout = Tee(sys.stdout)

import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
ports = headless_tk.fake_midi(hg)

events = {}
def script():
    t0 = sys.stdout.t0
    plan = [(10, "find", None), (30, "edit", EDITED), (40, "broken", BROKEN),
            (48, "failing", FAILING), (56, "original", ORIG)]
    while plan:
        if time.time() - t0 >= plan[0][0]:
            _at, what, src = plan.pop(0)
            events[what] = time.time() - t0
            if what == "find":
                hg._display_ref._on_find(True)
            else:
                with open(COPY, "w") as f:
                    f.write(src)
            print(f"LIVE-TEST --> {what}")
        time.sleep(0.2)
threading.Thread(target=script, daemon=True).start()

sys.argv = [os.path.join(HERE, "lead_harness.py"), SECS, "60", "15", "nosend"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    sys.stdout = sys.stdout.out
    shutil.rmtree(TMP, ignore_errors=True)

def between(a, b, needle):
    return [l for t, l in lines if events[a] <= t < b and needle in l]
end = max(t for t, _ in lines)
steps = lambda a, b: between(a, b, "[CARRIER") and [l for l in between(a, b, "[CARRIER") if "checking" not in l and "[CARRIER]" in l or "[CARRIER*]" in l]
print("\nLIVE LEARNER RUN:")
for t, l in lines:
    if "[LIVE]" in l or "LIVE-TEST" in l or ("[CARRIER" in l and events.get("edit", 1e9) - 6 <= t):
        print(f"  {t:5.1f}s  {l.strip()[:150]}")
before = [l for l in steps("find", events["edit"])]
assert before and all("[CARRIER]" in l for l in before), "the original learner searched before the edit"
assert any("new version running" in l and "NeuralNudger" in l and "DishMap" in l
           for l in between("edit", events["broken"], "[LIVE]")), "the learner and its dish map moved"
edited = [l for l in steps("edit", events["failing"]) if "[CARRIER" in l]
assert edited and edited[-1].count("[CARRIER*] [dish map moved]"), "the edit ran, on the moved dish map"
assert between("broken", events["failing"], "didn't load"), "a file that doesn't load was refused"
assert between("failing", events["original"], "failed in") and \
    between("failing", events["original"], "put back"), "the failing step was put back"
after_fail = steps("failing", events["original"])
assert after_fail and "[CARRIER*]" in after_fail[-1], "after the failure the edit runs again"
after = steps("original", end + 1)
assert after and "[CARRIER]" in after[-1], "the original is taken up again"
assert not [l for t, l in lines if l.startswith("Traceback") and not any(
    "[LIVE]" in m for tt, m in lines if 0 <= t - tt < 0.5)], "no traceback outside the [LIVE] reports"
print("LIVE LEARNER RUN: checks passed")
