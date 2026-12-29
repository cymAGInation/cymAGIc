"""Does the carrier keep a mandala? Made-up dishes, and 41.5 Hz as it happened.

Made up (they show the rules do what they say, not that the dish agrees):
  fades      the mandala jumbles after a while at the drive it grew at, and
             comes back, and stays, a few percent lower
  gone       it jumbles and never comes back: the search must end in a lock
  never      no mandala at this note: a few looks lower, then a lock
  lower      a jumble where it grew, a mandala that slips a step lower, a clear
             one below that (40.6 Hz on 12-27 and 12-28): it must get there
  higher     no mandala, and lower is worse: it must go back up and lock there
  loud       one that melts within seconds at any drive near where it grew and
             stands lower (0.1815 and 0.1761 at 40.6 Hz): eased down in time
  narrow     a pattern that dies a little under where it grew: it must live
  steady     a mandala that stays: it must not be moved off
As it happened (harness/data/mandala_41.5Hz_2026-12-27.csv and three runs of
mandala_40.6Hz_2026-12-28.csv, the finder's own answers): what the carrier now says at each answer. The
water's reply to a different drive was not recorded, so each answer is judged
with the drive that was really on.

    python3 harness/mandala_test.py [-v]
"""
import csv, random, runpy, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
VERBOSE = "-v" in sys.argv
sys.argv = sys.argv[:1]
Carrier = runpy.run_path(str(ROOT / "harness" / "overshoot_test.py"), run_name="lib")["Carrier"]
GROWS, DIES = 0.169, 0.150


def carrier(hz, amp, verbose=False):
    c = Carrier()
    c.current_amp, c.freq = amp, hz
    c.amp_min, c.amp_max, c.step_min = 0.06, 0.85, 0.004
    c._fixed_lock, c.verbose, c._nudges, c.faraday = None, verbose, 0, object()
    c._full_at = None; c._low_since, c._low_count = None, 0
    c._stand_base, c._flow_base, c._stand_n = 0.5, 0.004, 2
    c.dishmap = SimpleNamespace(value=lambda: np.ones(1), idx=lambda amp: 0)
    c._apply = lambda amp, now: setattr(c, "target", amp)
    c._count("visit")
    return c


def run(kind, seed, reading=True, answers=150):
    c, r = carrier(41.5, 0.150, VERBOSE and seed == 0 and reading), random.Random(seed)
    dies = 0.94 * GROWS if kind == "narrow" else 0.80 * GROWS if kind == "loud" else DIES
    up, age, stir, was, deaths, path, evens, locked_at = False, 0, 0.0, None, 0, [], [], None
    even = 0.4
    for i in range(answers):
        amp = c.current_amp
        if was is not None and abs(amp - was) > 1e-6:
            stir, age = min(0.2, stir + 0.08), 0
        was = amp
        if not up and amp >= GROWS:
            up, age, stir, even = True, 0, 0.25, 0.7
        elif up and amp < dies:
            up, deaths = False, deaths + 1
        age += 1
        near = amp / GROWS
        aim = {"never": 0.32, "narrow": 0.32,
               "loud": 0.68 if near < 0.93 else 0.58 if age < 5 else 0.34, "steady": 0.70,
               "lower": 0.36 if near > 0.985 else (0.50 if age < 9 else 0.41) if near > 0.955 else 0.66,
               "higher": 0.42 if near > 0.985 else 0.28,
               "fades": 0.70 if amp <= 0.9601 * GROWS or age < 9 else 0.38,
               "gone": 0.70 if len(evens) < 12 else 0.38}[kind]
        even += 0.4 * (aim - even)
        m = (0.045 if up else 0.02) + stir + r.uniform(-.01, .01); stir *= 0.65
        d = (0.92 if up else 0.03) + r.uniform(-.03, .03)
        c._last_motion_x, c._last_div_flow, c._last_standing = m, 0.07 if up else 0.007, 0.55
        c.morph = 0.1 if m < .08 else 0.4
        seen = even + r.uniform(-.06, .06)
        c.even = seen if (reading and up) else None
        c._local_carrier_step(i * 2.8, (d, 1.0 if m <= .08 else max(0., 1 - 2.5 * (m - .08))))
        if up:
            evens.append(even)
        if locked_at is None and c._fixed_lock and c._fixed_lock["locked"]:
            locked_at = i
        kept = bool(c._fixed_lock and c._fixed_lock["locked"])
        path.append(round(c.target, 6)); c.current_amp = c.target
    return SimpleNamespace(path=path, deaths=deaths, up=up, even=float(np.mean(evens[-40:])) if evens else 0,
                           locked=locked_at, amp=c.current_amp, kept=kept,
                           moves=sum(abs(a - b) > 1e-6 for a, b in zip(path[40:], path[41:])))


ok = True
for kind in ("fades", "gone", "never", "lower", "higher", "loud", "narrow", "steady"):
    for seed in range(6):
        a, b = run(kind, seed), run(kind, seed, reading=False)
        good = a.up and a.deaths <= 1 and a.locked is not None and a.kept      # locked in the end, too
        if kind == "fades":
            good &= a.even > 0.6 and b.even < 0.5
        if kind == "gone":
            good &= a.moves <= 25
        if kind == "never":
            good &= a.moves <= 12 and a.locked * 2.8 <= 180
        if kind == "loud":
            good &= a.even > 0.6 and a.locked * 2.8 <= 120
        if kind == "lower":
            good &= a.even > 0.6 and b.even < 0.45
        if kind == "higher":
            good &= a.even > 0.38 and a.moves <= 12
        if kind == "steady":
            good &= a.even > 0.6
        ok &= good
        print(f"  {kind:7s} seed {seed}: symmetry ends {a.even:.2f} (without the reading {b.even:.2f}), "
              f"locked after {'-' if a.locked is None else round(a.locked * 2.8)} s ({'-' if b.locked is None else round(b.locked * 2.8)} s), "
              f"drive {a.amp:.4f}, died {a.deaths}x  {'ok' if good else 'BAD'}")



def replay(f, hz, run=None, hold=0):
    """What the carrier says at each recorded answer: (s, drive, symmetry, line).
    hold: this many more of the last answer, still. The finder prints nothing
    while it confirms a lock, so that is where a locked run's record stops."""
    import io, contextlib
    c, said = carrier(hz, 0.1), []
    rows = [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(open(f))]
    rows = [q for q in rows if run is None or q["run"] == run]
    rows += [dict(rows[-1], t=rows[-1]["t"] + 2.8 * (i + 1), motion=0.07, still=1.0) for i in range(hold)]
    for q in rows:
        # The log rounds the drive to 4 digits: the drive it asked for is the one it got.
        aim = getattr(c, "target", None)
        c.current_amp = aim if aim is not None and abs(aim - q["amp"]) < 1e-4 else q["amp"]
        c.verbose = True
        c._last_motion_x, c._last_standing, c._last_div_flow = q["motion"], q["standing"], q["flow"]
        c.morph, c.even = q["change"], q["symmetry"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c._local_carrier_step(q["t"], (q["definition"], q["still"]))
        line = [x for x in out.getvalue().splitlines() if "[CARRIER]" in x or "LOCKED" in x]
        said.append((q["t"], q["amp"], q["symmetry"], line[-1].strip() if line else "(confirming)"))
    for t, amp, e, line in said:
        if VERBOSE or "mandala" in line or "symmetric" in line:
            print(f"  {t:4.0f} s at {amp:.4f} symmetry {'-' if e is None else format(e, '.2f')}: {line[:150]}")
    return said


def lock_after(even):
    """Seconds a still, formed pattern has to hold before it is called a lock."""
    c = carrier(41.5, GROWS)
    for i in range(30):
        c._last_motion_x, c._last_div_flow, c._last_standing, c.morph, c.even = 0.05, 0.07, 0.55, 0.1, even
        c._local_carrier_step(i * 1.4, (0.92, 1.0))
        c.current_amp = getattr(c, "target", c.current_amp)
        if c._fixed_lock and c._fixed_lock["locked"]:
            return i * 1.4 - c._fixed_lock["since"]


clear, unknown = lock_after(0.65), lock_after(None)
good = clear is not None and unknown is not None and 8 <= clear <= 10 and unknown >= 20
ok &= good
print(f"  a clear mandala is a lock after {clear} s of standing still, any other pattern after {unknown} s  {'ok' if good else 'BAD'}")


data = ROOT / "harness" / "data"
said = replay(data / "mandala_41.5Hz_2026-12-27.csv", 41.5)
# It reached 0.66 at the drive it grew at and had melted there by 48 s.
eased = [x[0] for x in said if "easing down" in x[3]]
locked_jumble = [x for x in said if "LOCKED" in x[3] and (x[2] or 0) < 0.5 and x[0] < 120]
good = bool(eased) and eased[0] < 40 and not locked_jumble
ok &= good
print(f"  41.5 Hz as it happened: eased down with the mandala at {eased[0] if eased else '-'} s  {'ok' if good else 'BAD'}")
f = data / "mandala_40.6Hz_2026-12-28.csv"
for n, what in ((1, "kaleidoscope: must lock"), (2, "jumble: must not lock"), (3, "jumble: must not lock"), (4, "slipped: must move on"),
                (5, "loud and shaking: must come down"), (6, "melted at 0.1815: must leave before")):
    print(f"  40.6 Hz, run {n}, {what}")
    said = replay(f, 40.6, n, hold=0 if n in (4, 5) else 12)
    looks = [x for x in said if "looking for" in x[3] or "easing down" in x[3]]
    locks = [x for x in said if "LOCKED" in x[3] and (x[2] or 0) < 0.45]
    good = (not looks and any("LOCKED" in x[3] for x in said)) if n == 1 else (bool(looks) and not locks)
    if n == 6:
        good &= looks[0][0] < 63                    # it had melted by then (the screen recording)
    ok &= good
    print(f"     {'went lower at %.0f s' % looks[0][0] if looks else 'stayed'}  {'ok' if good else 'BAD'}")
print("MANDALA TEST:", "passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
