"""The real finder loop (headless, the lead harness's fake dish) with kinds.py
changed under it while it runs, the way a change would reach Jeff's rig.

A copy of kinds.py in harness/tmp/live_run is what the finder loads; the
real kinds.py is never touched. The run starts silent (the dish seen with
the tone off, as on the rig before Find Resonance), Find Resonance is
pressed at 10 s, and the copy is then rewritten:

    30 s  a good edit (its status reads "Kinds*")   -> taken up, learning kept
    40 s  a file that doesn't load                   -> the edit carries on
    48 s  a version that fails on the water          -> put back to the edit
    56 s  the original again                         -> taken up

    python3 harness/live_run_test.py [secs]
"""
import importlib.util, os, runpy, shutil, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SECS = sys.argv[1] if len(sys.argv) > 1 else "80"
TMP = os.path.join(HERE, "tmp", "live_run")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
COPY = os.path.join(TMP, "kinds.py")
shutil.copy(os.path.join(ROOT, "kinds.py"), COPY)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("kinds", COPY)
kinds_copy = importlib.util.module_from_spec(spec)
sys.modules["kinds"] = kinds_copy
spec.loader.exec_module(kinds_copy)

ORIG = open(COPY).read()
EDITED = ORIG.replace("Kinds: ", "Kinds* ")
SIG = "    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False, definition=None):\n"
assert SIG in EDITED
FAILING = EDITED.replace(SIG, SIG + "        raise RuntimeError('live test: this version fails on the water')\n")
BROKEN = EDITED + "\ndef oops(:\n"

import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
ports = headless_tk.fake_midi(hg)

seen = []
def write(src):
    with open(COPY, "w") as f:
        f.write(src)

def script():
    t0 = time.time()
    plan = [(10, "find", None), (30, "edit", EDITED), (40, "broken", BROKEN),
            (48, "failing", FAILING), (56, "original", ORIG)]
    while time.time() - t0 < float(SECS) - 1:
        el = time.time() - t0
        while plan and el >= plan[0][0]:
            _at, what, src = plan.pop(0)
            if what == "find":
                hg._display_ref._on_find(True)
            else:
                write(src)
            seen.append((el, f"--> {what}"))
        d = getattr(hg, "_display_ref", None)
        if d is not None and hasattr(d, "_kinds"):
            s = d._kinds.get()
            if not seen or seen[-1][1] != s:
                seen.append((el, s))
        time.sleep(0.5)
threading.Thread(target=script, daemon=True).start()

sys.argv = [os.path.join(HERE, "lead_harness.py"), SECS, "60", "15", "nosend"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print("\nLIVE RUN: what the Kinds line showed")
    for el, s in seen:
        print(f"  {el:5.1f}s  {s[:150]}")
    shutil.rmtree(TMP, ignore_errors=True)
    def shown(a, b):
        return [s for el, s in seen if a <= el < b and not s.startswith("-->")]
    assert any("Kinds*" in s for s in shown(30, 40)), "the edit was taken up within seconds"
    assert shown(41, 48) and all("Kinds*" in s for s in shown(41, 48)), \
        "a file that doesn't load leaves the edit running"
    assert shown(50, 56) and all("Kinds*" in s for s in shown(50, 56)), \
        "a version that fails on the water is put back to the edit"
    assert shown(58, 1e9) and all("Kinds: " in s for s in shown(58, 1e9)), \
        "the original is taken up again"
    print("LIVE RUN: checks passed")
