"""Two finders open at once: only the first may feed the website.

On 12-27 Jeff had the old finder playing 41.3 Hz for the site and opened a new
one beside it. The new one, idle at 120 Hz, wrote its blank graphs over the
playing one's, and the site's readouts flickered twice a second.

Here "the other finder" is a control server holding the port, with its graphs
already written. The real finder loop (headless, the lead harness's fake dish)
starts beside it, and must leave those graphs alone; then the other one closes,
and it must take the port over and write its own.

    python3 harness/two_finders_test.py

Everything is in a throwaway home folder and on a free port: the live finder,
its token and the site's graphs are never touched.
"""
import json, os, runpy, shutil, socket, sys, tempfile, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HOME = tempfile.mkdtemp(prefix="two_finders_")
REAL = os.path.expanduser("~/.cymagic")
os.environ["HOME"] = HOME                       # before rig_control works out its paths
sys.path[:0] = [ROOT, os.path.join(ROOT, "build"), HERE]
import rig_control
assert rig_control.CONTROL_FILE.startswith(HOME) and not rig_control.CONTROL_FILE.startswith(REAL)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]
assert PORT != 8775

PANELS = os.path.join(HOME, ".cymagic", "panels")
GRAPHS = os.path.join(PANELS, "finder.json")
os.makedirs(PANELS)
THEIRS = json.dumps({"freq": 41.3, "chart": {}, "who": "the finder that is playing"})
with open(GRAPHS, "w") as fh:
    fh.write(THEIRS)
other = rig_control.ControlServer(PORT)
other_token = other.token

import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
headless_tk.fake_midi(hg)

CLOSE_AT, SECS = 12.0, 30.0
got = {}

def read():
    with open(GRAPHS) as fh:
        return fh.read()

def script():
    while getattr(hg, "_display_ref", None) is None:
        time.sleep(0.2)
    t0 = time.time()
    touched = []
    while time.time() - t0 < CLOSE_AT:
        if read() != THEIRS or len(os.listdir(PANELS)) != 1:
            touched.append(round(time.time() - t0, 1))
        time.sleep(0.1)
    got["touched"] = touched
    got["had_graphs"] = hg._display_ref._web is not None     # it did have some it could have written
    got["mine_before"] = getattr(hg._display_ref, "_web_mine", None)
    other.close(); other.httpd.server_close()                # the other finder closes
    t1 = time.time()
    while time.time() - t1 < 15:
        if read() != THEIRS:
            got["took"] = time.time() - t1
            break
        time.sleep(0.1)
    try:
        got["graphs"] = json.loads(read())
        with open(rig_control.CONTROL_FILE) as fh:
            cfg = json.load(fh)
        got["cfg"] = cfg
        time.sleep(1.0)
        rq = urllib.request.Request(f"http://127.0.0.1:{cfg['port']}/state",
                                    headers={"X-Cymagic-Token": cfg["token"]})
        with urllib.request.urlopen(rq, timeout=3) as r:
            got["state"] = json.load(r)
    except Exception as e:
        got["error"] = repr(e)
threading.Thread(target=script, daemon=True).start()

os.environ["LEAD_ARGS"] = f"--control-port {PORT}"
sys.argv = [os.path.join(HERE, "lead_harness.py"), str(SECS), "60", "15", "nosend"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    shutil.rmtree(HOME, ignore_errors=True)
print("\nTWO FINDERS:", {k: v for k, v in got.items() if k not in ("graphs", "state", "cfg")})
assert got.get("had_graphs") and got["mine_before"] is False
assert got["touched"] == [], f"the second finder wrote over the playing one's graphs at {got['touched'][:5]} s"
assert "took" in got and "error" not in got, f"it never took over: {got.get('error')}"
assert got["graphs"]["freq"] == 60.0 and "who" not in got["graphs"], "the graphs are its own now"
assert got["cfg"]["port"] == PORT and got["cfg"]["token"] != other_token, "and so is the control file"
assert "freq" in got["state"], got["state"]
print(f"TWO FINDERS: checks passed (left alone for {CLOSE_AT:.0f} s, took over {got['took']:.1f} s after the other closed)")
