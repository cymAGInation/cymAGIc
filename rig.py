"""Drive the real rig: the running finder's remote control (rig_control.py).

    python3 rig.py state                 what the finder is doing and reading now
    python3 rig.py find 45               go to 45 Hz and find resonance
    python3 rig.py stop                  stop, tone off
    python3 rig.py snapshot              save the camera frame (runs/snapshots/)
    python3 rig.py quit                  close the finder
    python3 rig.py launch [--freq 45]    the command that starts the finder from
                                         the saved settings, with no start dialog
    python3 rig.py sweep 30,45,60,75 [--max-total 120]
        The threshold sweep at each frequency in turn: the shaking raised in
        small steps until the pattern moves, then lowered until the water
        reads silent, each level held until the water has answered. What it
        measures is the dish's own physics: where a pattern first appears
        (onset), where it starts to move, and how far below the onset it
        survives on the way down (the memory gap, hysteresis). Report in
        runs/experiments/<time>-sweep/.
    python3 rig.py run 30,45,60,75 [--minutes 4] [--hold 60] [--max-total 30]
        An experiment: each frequency in turn, Find pressed, watched until the
        pattern has been LOCKED for --hold seconds or --minutes are up. Then
        the tone goes off. Everything watched goes to runs/experiments/<time>/
        (watch.jsonl, one line every 2 s) and a report in words (report.txt),
        printed at the end. Judged by the water and the physics only: locks,
        overshoots, motion, how much of the surface reads and how much the
        dish's shapes explain, and whether the bands sit where the wave law
        puts them.

The finder's own ceiling (the start dialog's, saved in the prefs) is the
limit on amplitude; nothing here can raise it. --max-total caps a whole run.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rig_control  # noqa: E402

FINDER = os.path.join(ROOT, "build", "cymatic_resonance_finder_hypergraph.py")
PREFS = os.path.expanduser("~/Downloads/cymagic_finder_prefs.json")


# ── talking to the finder ──
def _control():
    try:
        with open(rig_control.CONTROL_FILE) as fh:
            c = json.load(fh)
    except FileNotFoundError:
        raise SystemExit("The finder isn't running with its remote control (no ~/.cymagic/control.json). "
                         "Start it (python3 rig.py launch prints how).")
    try:
        os.kill(int(c["pid"]), 0)
    except (OSError, KeyError, ValueError):
        raise SystemExit("The finder that wrote ~/.cymagic/control.json is no longer running.")
    return c


def _call(path, body=None, timeout=5.0):
    c = _control()
    req = urllib.request.Request(f"http://127.0.0.1:{c['port']}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Cymagic-Token": c["token"], "Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"The finder refused: {e.read().decode(errors='replace')}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise SystemExit(f"Can't reach the finder ({e}).")


def state():
    return _call("/state")


def command(cmd, **kw):
    return _call("/command", dict(cmd=cmd, **kw))


# ── starting it ──
def launch_command(freq=None):
    """The finder from the saved settings (camera, audio, ceiling), no dialog."""
    try:
        with open(PREFS) as fh:
            p = json.load(fh)
    except FileNotFoundError:
        p = {}
    parts = ["python3", FINDER, "--cam", str(int(p.get("cam", 0))), "--nudge",
             "--amp-max", f"{float(p.get('amp_max', 0.5)):g}"]
    if p.get("audio_name"):
        parts += ["--audio-device", p["audio_name"]]
    if freq:
        parts += ["--freq", f"{float(freq):g}"]
    return parts


# ── an experiment ──
def _line(s):
    v = s.get("vision") or {}
    sh = ", ".join(f"({m},{n}) {um:.0f}um {a:.0f}deg" for m, n, um, a, *_ in (v.get("shapes") or [])[:2])
    return (f"{s.get('freq', 0):5.1f} Hz amp {s.get('amp', 0):.4f}  "
            f"{'LOCKED' if s.get('locked') else s.get('phase', ''):9s} "
            f"def {s.get('definition') or 0:.2f} motion {(s.get('motion') or 0):.0%}  "
            f"vision: {'locked' if v.get('locked') else 'looking'} match {v.get('match') or 0:.2f} "
            f"(flat {v.get('flat') or 0:.2f})  {sh}")


def run(plan, minutes, hold, max_total, leave_on=False):
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out = os.path.join(ROOT, "runs", "experiments", stamp)
    os.makedirs(out, exist_ok=True)
    watch = open(os.path.join(out, "watch.jsonl"), "w")
    t_start = time.time()
    first = state()
    print(f"Experiment {stamp}: {', '.join(f'{h:g}' for h in plan)} Hz, up to {minutes:g} min each, "
          f"done at {hold:g} s locked; the whole run stops by {max_total:g} min.  ceiling amp {first.get('amp_max')}")
    results = []
    try:
        for hz in plan:
            if time.time() - t_start > max_total * 60:
                print("Total time used up: stopping.")
                break
            command("find", hz=hz)
            t0 = time.time()
            locked_since, first_lock, last_print = None, None, 0.0
            seen = []
            tally0 = (first.get("tally") or {}).get(str(round(hz, 1)), {})
            while True:
                time.sleep(2.0)
                s = state()
                s["t"] = time.time() - t0
                watch.write(json.dumps(s) + "\n")
                watch.flush()
                if abs((s.get("freq") or 0) - hz) > 0.05:
                    continue                      # not there yet
                seen.append(s)
                if s.get("locked"):
                    locked_since = locked_since or time.time()
                    first_lock = first_lock or (time.time() - t0, s.get("lock_amp"))
                else:
                    locked_since = None
                if time.time() - last_print >= 10:
                    print(f"  {s['t']:5.0f}s  " + _line(s))
                    last_print = time.time()
                if locked_since is not None and time.time() - locked_since >= hold:
                    why = f"held LOCKED for {hold:g} s"
                    break
                if time.time() - t0 >= minutes * 60:
                    why = f"{minutes:g} min used"
                    break
                if time.time() - t_start > max_total * 60:
                    why = "total time used up"
                    break
            last = seen[-1] if seen else {}
            tally = (last.get("tally") or {}).get(str(round(hz, 1)), {})
            tail = seen[-max(1, len(seen) // 3):]

            def mean(key, sub=None):
                v = [((x.get(sub) or {}).get(key) if sub else x.get(key)) for x in tail]
                v = [a for a in v if a is not None]
                return sum(v) / len(v) if v else None
            shapes = {}
            for x in tail:
                for m, n, um, a in ((x.get("surface") or {}).get("shapes") or [])[:1]:
                    shapes[(m, n)] = shapes.get((m, n), 0) + 1
            top = max(shapes.items(), key=lambda kv: kv[1])[0] if shapes else None
            r = {"hz": hz, "why_stopped": why, "seconds": round(time.time() - t0),
                 "first_lock": first_lock, "locked_at_end": bool(last.get("locked")),
                 "amp_end": last.get("amp"),
                 "overshoots": tally.get("over", 0) - tally0.get("over", 0),
                 "back_after_overshoot": tally.get("back", 0) - tally0.get("back", 0),
                 "lost": tally.get("lost", 0) - tally0.get("lost", 0),
                 "definition": mean("definition"), "motion": mean("motion"),
                 "surface_explained": mean("explained", "surface"), "surface_luck": mean("luck", "surface"),
                 "surface_readable": mean("readable", "surface"), "surface_main_shape": top,
                 "bands_mm": mean("bands_mm"), "dish_measured_mm": last.get("dish_measured_mm")}
            results.append(r)
            print(f"  -> {hz:g} Hz: {why}" + (f"; first locked after {first_lock[0]:.0f} s at {first_lock[1]:.4f}"
                                              if first_lock else "; never locked"))
    finally:
        if not leave_on:
            try:
                command("stop")
            except SystemExit:
                pass
        watch.close()
    report = _report(results, stamp, time.time() - t_start)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    with open(os.path.join(out, "report.txt"), "w") as fh:
        fh.write(report)
    print("\n" + report)
    print(f"(files: {out})")
    return results


def sweep(plan, max_total, start=None):
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out = os.path.join(ROOT, "runs", "experiments", stamp + "-sweep")
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    print(f"Sweeps {stamp}: {', '.join(f'{h:g}' for h in plan)} Hz; the whole run stops by {max_total:g} min.")
    results = []
    try:
        for hz in plan:
            if time.time() - t_start > max_total * 60:
                print("Total time used up: stopping.")
                break
            command("sweep", hz=hz, **({"start": start} if start else {}))
            t0, last_print, sw = time.time(), 0.0, None
            while True:
                time.sleep(5.0)
                st = state()
                sw = st.get("sweep") or sw
                if time.time() - last_print >= 30 and sw:
                    print(f"  {time.time() - t0:5.0f}s  {hz:g} Hz {sw.get('phase', ''):8s} amp {sw.get('amp') or 0:.4f}"
                          f"  definition {st.get('faraday') or 0:.2f}  motion {(st.get('motion') or 0):.0%}"
                          f"  pattern from {sw.get('responds_up')}  moving from {sw.get('first_moving')}"
                          f"  levels {sw.get('levels')}")
                    last_print = time.time()
                if sw and sw.get("phase") == "DONE":
                    why = "done"
                    break
                if time.time() - t_start > max_total * 60:
                    why = "total time used up"
                    break
            command("sweep_off")
            r = dict(sw or {}, hz=hz, why=why, seconds=round(time.time() - t0))
            results.append(r)
            print(f"  -> {hz:g} Hz: {why} after {r['seconds']} s")
    finally:
        try:
            command("sweep_off"); command("stop")
        except SystemExit:
            pass
    lines = [f"Threshold sweeps {stamp}, {(time.time() - t_start) / 60:.1f} min on the dish", ""]
    for r in results:
        up, down, mv = r.get("responds_up"), r.get("responds_down_to"), r.get("first_moving")
        bits = [f"{r['hz']:g} Hz: " + (f"a pattern appears at {up:.4f} going up" if up else "no pattern going up")]
        if mv:
            bits.append(f"moves from {mv:.4f}")
        if down:
            bits.append(f"on the way down it survives to {down:.4f}"
                        + (f" ({(1 - down / up) * 100:.0f}% below where it appeared: the memory gap)"
                           if up and down < up else ""))
        bits.append(f"slowest answer {r.get('slowest_s')} s; {r.get('levels')} levels ({r['why']})")
        lines.append("  " + "; ".join(bits))
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out, "report.txt"), "w") as fh:
        fh.write(report)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print("\n" + report + f"(files: {out}; each level's readings: the sweep CSVs in recordings/)")
    return results


def _report(results, stamp, secs):
    try:
        import faraday
    except Exception:
        faraday = None
    lines = [f"Experiment {stamp}, {secs / 60:.1f} min on the dish", ""]
    locked = sum(1 for r in results if r["first_lock"])
    lines.append(f"Locked at {locked} of {len(results)} frequencies.")
    for r in results:
        bits = [f"{r['hz']:g} Hz: " + (f"locked after {r['first_lock'][0]:.0f} s at {r['first_lock'][1]:.4f}"
                                       if r["first_lock"] else "never locked")]
        if r["overshoots"]:
            bits.append(f"overshot {r['overshoots']}x (back to a lock {r['back_after_overshoot']}x)")
        if r["lost"]:
            bits.append(f"lost a lock {r['lost']}x")
        if r["definition"] is not None:
            bits.append(f"definition {r['definition']:.2f}, motion {r['motion'] or 0:.0%}")
        if r["surface_explained"] is not None:
            bits.append(f"surface: shapes explain {r['surface_explained']:.0%} of the slope "
                        f"(luck {r['surface_luck'] or 0:.0%}), {r['surface_readable'] or 0:.0%} of the dish readable"
                        + (f", mostly ({r['surface_main_shape'][0]},{r['surface_main_shape'][1]})"
                           if r["surface_main_shape"] else ""))
        if faraday is not None and r["bands_mm"]:
            want = faraday.faraday_mm(r["hz"]) / 2.0
            bits.append(f"bands {r['bands_mm']:.1f} mm (wave law {want:.1f})")
        lines.append("  " + "; ".join(bits))
    d = [r["dish_measured_mm"] for r in results if r["dish_measured_mm"]]
    if d:
        lines.append(f"Dish measured from the pattern: {d[-1]:.0f} mm.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Drive the real rig through the finder's remote control.")
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("state")
    f = sub.add_parser("find"); f.add_argument("hz", type=float)
    sub.add_parser("stop"); sub.add_parser("snapshot"); sub.add_parser("quit"); sub.add_parser("sweep_off")
    la = sub.add_parser("launch"); la.add_argument("--freq", type=float, default=None)
    sw = sub.add_parser("sweep")
    sw.add_argument("plan", help="frequencies, e.g. 30,45,60,75")
    sw.add_argument("--max-total", type=float, default=120.0, help="minutes for the whole run, at most")
    sw.add_argument("--start", type=float, default=None, help="amplitude to start from (default the sweep's own)")
    r = sub.add_parser("run")
    r.add_argument("plan", help="frequencies, e.g. 30,45,60,75")
    r.add_argument("--minutes", type=float, default=4.0, help="most time per frequency")
    r.add_argument("--hold", type=float, default=60.0, help="seconds LOCKED that end a frequency early")
    r.add_argument("--max-total", type=float, default=30.0, help="minutes for the whole run, at most")
    r.add_argument("--leave-on", action="store_true", help="don't stop the tone at the end")
    a = ap.parse_args(argv)
    if a.what == "state":
        s = state()
        print(_line(s))
        print(json.dumps(s, indent=1, default=str))
    elif a.what == "find":
        print(command("find", hz=a.hz))
    elif a.what in ("stop", "snapshot", "quit", "sweep_off"):
        print(command(a.what))
    elif a.what == "launch":
        cmd = launch_command(a.freq)
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
    elif a.what == "sweep":
        sweep([float(x) for x in a.plan.split(",") if x.strip()], a.max_total, a.start)
    elif a.what == "run":
        plan = [float(x) for x in a.plan.split(",") if x.strip()]
        run(plan, a.minutes, a.hold, a.max_total, a.leave_on)
    return 0


if __name__ == "__main__":
    sys.exit(main())
