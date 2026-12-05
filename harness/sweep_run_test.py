"""The Sweep switch in the REAL run(): fake camera and coil, headless Tk.

Ticks Sweep a few seconds in and checks that the sweep reads the silent
dish with the drive at zero, then owns the amplitude (the driver gets the
sweep's levels), gets real readings from the loop (line, contrast, motion),
and that switching it off hands back. CSV rows go to harness/tmp, never to
build/recordings.

    python3 harness/sweep_run_test.py [secs]
"""
import io, os, re, runpy, sys, threading, time, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build"), os.path.join(HERE, "..")]
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
headless_tk.fake_midi(hg)
import threshold_sweep

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 75.0
TMP = os.path.join(HERE, "tmp")
made = []


class Sweep(threshold_sweep.ThresholdSweep):
    MIN_HOLD = 4.0
    def __init__(self, freq, **k):
        k["out_dir"] = TMP
        super().__init__(freq, start=0.10, **k)
        made.append(self)
hg.ThresholdSweep = Sweep

off_at = [None]
def drive():
    while getattr(hg, "_display_ref", None) is None:
        time.sleep(0.2)
    time.sleep(8)
    hg._display_ref.sweep_on.set(True)
    time.sleep(SECS - 20)
    off_at[0] = time.time()
    hg._display_ref.sweep_on.set(False)
threading.Thread(target=drive, daemon=True).start()

buf = io.StringIO()
class Tee(io.TextIOBase):
    def write(self, s):
        buf.write(s); sys.__stdout__.write(s) if "[SWEEP]" in s else None
        return len(s)
sys.argv = [os.path.join(HERE, "lead_harness.py"), str(SECS), "600", "15", "nosend"]
with contextlib.redirect_stdout(Tee()):
    runpy.run_path(sys.argv[0], run_name="__main__")

out = buf.getvalue()
assert made, "the Sweep switch never started a sweep"
s = made[0]
rows = s.rows
assert rows and rows[0][0] == "SILENT" and rows[0][2] == 0.0, "first the silent dish, at zero drive"
for name, i in (("line", 8), ("contrast", 10), ("motion", 14)):
    assert any(r[i] is not None for r in rows), f"no {name} reading reached the sweep"
levels = {r[2] for r in rows if r[0] == "UP"}
FD = sys.modules["__main__"].__dict__.get("FakeDriver") or hg.SineDriver
driven = [a for t, a in FD.log if off_at[0] is None or t < off_at[0]]
for lv in levels:
    assert any(abs(a - lv) < 1e-9 for a in driven), f"the driver never got the sweep's level {lv}"
assert "Sweep switched off" in out, "switching off ends the sweep"
print(f"SWEEP RUN: {len(rows)} levels {sorted(levels)}; driver followed; "
      f"rows in {s.path}")
os.remove(s.path)
print("Sweep run checks passed")
