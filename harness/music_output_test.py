"""The music must think without a MIDI port, and must not change what MIDI hears.

Feeds the real HarmonicVoicer a fixed sequence of frames three ways and compares
the note stream exactly:

    A. the finder at git HEAD, port open   (what MIDI heard before this change)
    B. this finder, port open              (must equal A, message for message)
    C. this finder, no port                (must decide the same notes as B)
    D. this finder, port open, Send off    (same decisions, nothing reaches it)

Also checks Panic reaches the port with Send off, and that a run which plays
nothing does not create the note log.

    python3 harness/music_output_test.py [HEAD-ish]
"""
import importlib.util, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import headless_tk
headless_tk.install()

REL = "build/cymatic_resonance_finder_hypergraph.py"
REV = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
TMP = tempfile.mkdtemp(prefix="music_output_")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def frames(n=2400, seed=3):
    """A pattern with cells that drift, flicker and break up; 30 fps."""
    rng = np.random.default_rng(seed)
    nodes = [{"sx": rng.uniform(.1, .9), "sy": rng.uniform(.1, .9),
              "persistence": rng.uniform(.05, .4), "life": 1, "age": 5,
              "_v": rng.normal(0, .002, 2)} for _ in range(14)]
    for i in range(n):
        for t in nodes:
            t["sx"] = float(np.clip(t["sx"] + t["_v"][0] + rng.normal(0, .001), 0, 1))
            t["sy"] = float(np.clip(t["sy"] + t["_v"][1] + rng.normal(0, .001), 0, 1))
            t["persistence"] = float(np.clip(t["persistence"] + rng.normal(0, .01), .01, .6))
            t["life"] = 1 if rng.random() > .03 else 0
        reg = .7 + .2 * np.sin(i / 90.0) - (.3 if i % 400 == 0 else 0)
        yield nodes, {"regularity": float(reg), "fold": 6, "n1": 10 + i % 7,
                      "jitter": float(2 + 2 * np.sin(i / 200.0)), "energy": .5,
                      "cx": .5, "cy": .5, "n_triangles": 20}, 1 / 30.0


def play(hg, port, just, send=True):
    """Returns (midi messages at the port, every note event decided, last_pcs)."""
    v = hg.HypergraphVoicer(enabled=False)
    v.enabled = True
    v.out = port
    v.just = just
    if hasattr(v, "send"):
        v.send = send
    events = []
    log = v._log_note if hasattr(v, "_log_note") else None
    if log is not None:
        def spy(kind, note, velocity, channel):
            events.append((kind, note, velocity, channel))
        v._log_note = spy
    h = hg.HarmonicVoicer(v, bpm=72.0)
    for tracked, feats, dt in frames():
        h.update(tracked, feats, dt)
    return ([str(m) for m in port.sent] if port else []), events, h.net.x.copy()


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return ok


old_src = subprocess.run(["git", "-C", ROOT, "show", f"{REV}:{REL}"],
                         capture_output=True, text=True, check=True).stdout
old_path = os.path.join(TMP, "finder_head.py")
open(old_path, "w").write(old_src)
old = load("finder_head", old_path)
new = load("finder_now", os.path.join(ROOT, REL))

results = []
for just in (True, False):
    print(f"just={just}")
    a, _, xa = play(old, headless_tk.FakeMidiOut(), just)
    b, eb, xb = play(new, headless_tk.FakeMidiOut(), just)
    results.append(check("port open: MIDI identical to the old code", a == b and len(a) > 50,
                         f"{len(a)} vs {len(b)} messages"))
    results.append(check("port open: reservoir state identical", np.array_equal(xa, xb)))
    _, ec, xc = play(new, None, just)
    results.append(check("no port: same notes decided", ec == eb and len(ec) > 50,
                         f"{len(ec)} note events"))
    results.append(check("no port: reservoir state identical", np.array_equal(xc, xb)))
    d, ed, xd = play(new, headless_tk.FakeMidiOut(), just, send=False)
    results.append(check("Send off: nothing reaches the port", d == [], f"{len(d)} messages"))
    results.append(check("Send off: same notes decided", ed == eb and np.array_equal(xd, xb)))

print("the old code, for contrast")
_, _, x0 = play(old, None, True)
h_old = old.HarmonicVoicer(old.HypergraphVoicer(enabled=False), bpm=72.0)
x_start = h_old.net.x.copy()
for tracked, feats, dt in frames(n=60):
    h_old.update(tracked, feats, dt)
results.append(check("old code, no port: reservoir frozen (the bug)",
                     np.array_equal(h_old.net.x, x_start)))

print("panic and the log")
v = new.HypergraphVoicer(enabled=False)
v.enabled, v.out = True, headless_tk.FakeMidiOut()
v.voice_on(("k", 1), 60.0, 100)
v.send = False
v.all_off_now()
sent = [str(m) for m in v.out.sent]
results.append(check("Panic with Send off still silences the port",
                     any("note_off" in m for m in sent)
                     and sum("control_change" in m for m in sent) == 16))
results.append(check("Panic leaves Send as it was", v.send is False))
quiet = os.path.join(TMP, "quiet.csv")
v = new.HypergraphVoicer(enabled=False)
v.start_log(quiet)
v.close()
results.append(check("playing nothing does not create the log", not os.path.exists(quiet)))
noisy = os.path.join(TMP, "noisy.csv")
v = new.HypergraphVoicer(enabled=False)
v.start_log(noisy)
v.voice_on(("k", 1), 60.0, 100)
v.voice_off(("k", 1))
v.close()
rows = open(noisy).read().splitlines() if os.path.exists(noisy) else []
results.append(check("no port: notes still reach the log", len(rows) == 3, f"{len(rows)} rows"))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
