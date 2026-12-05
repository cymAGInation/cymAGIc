"""Run harness/lead_harness.py with no window server and no MIDI server: the
real run(), the stand-in tkinter, and a port that records what it was sent.

    python3 harness/lead_headless.py [secs] [dwell] [pct] [nosend]
"""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "build"))
sys.path.insert(0, os.path.join(HERE, ".."))
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
ports = headless_tk.fake_midi(hg)

sys.argv = [os.path.join(HERE, "lead_harness.py")] + sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    n = sum(len(p.sent) for p in ports)
    print(f"HEADLESS: {len(ports)} MIDI port(s) opened, {n} messages reached them")
