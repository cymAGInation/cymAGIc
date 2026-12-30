"""The finder's smooth Knots panel (knot_panel.py): python3 harness/knot_panel_test.py"""
import os
import shutil
import subprocess
import sys
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import knot_panel
from braid_test import flower


def play(panel, pictures, every=.12, size=236):
    """Feed pictures as the finder does; every different picture the panel shows, and the longest it kept us waiting."""
    seen, wait = [], 0.0
    for p in pictures:
        a = time.perf_counter()
        if p is not None:
            panel.feed(p, time.monotonic())
        got = panel.picture(size)
        wait = max(wait, time.perf_counter() - a)
        if got is not None and (not seen or got[0] is not seen[-1][0]):
            seen.append(got)
        time.sleep(every)
    return seen, wait


class KnotPanelTest(unittest.TestCase):
    def test_smooth_and_never_in_the_way(self):
        panel = knot_panel.Panel(window=False)
        seen, wait = play(panel, (flower(6, (.3, .58, .85), seed=k) for k in range(90)))
        self.assertGreater(len(seen), 20)
        self.assertLess(wait, .05)
        late = [s[0].astype(int) for s in seen[len(seen) // 2:]]
        change = [float((np.abs(a - b).max(-1) > 40).mean()) for a, b in zip(late, late[1:])]
        print(f"{len(seen)} pictures, longest wait {wait * 1e3:.0f} ms, most of a picture that changed at once {max(change):.1%}, {seen[-1][1]} crossings")
        self.assertLess(max(change), .05)
        self.assertGreater(seen[-1][1], 10)

    def test_the_drive_goes_off_and_comes_back(self):
        panel = knot_panel.Panel(window=False)
        play(panel, (flower(6, (.3, .58, .85), seed=k) for k in range(40)))
        bright = panel.picture(236)[0].mean()
        panel.rest()
        time.sleep(knot_panel.FADE_S / 2)
        self.assertLess(panel.picture(236)[0].mean(), .8 * bright)
        time.sleep(knot_panel.FADE_S)
        self.assertIsNone(panel.picture(236))
        seen, _ = play(panel, (flower(6, (.3, .58, .85), seed=k) for k in range(30)))
        self.assertGreater(seen[-1][0].mean(), .7 * bright)

    def test_its_program_dies(self):
        started, popen = [], knot_panel.subprocess.Popen
        knot_panel.subprocess.Popen = lambda *a, **k: started.append(popen(*a, **k)) or started[-1]
        said = []
        panel = knot_panel.Panel(log=said.append, window=False)
        try:
            play(panel, (flower(6, (.3, .58, .85), seed=k) for k in range(30)))
            started[0].kill()
            seen, _ = play(panel, (flower(6, (.3, .58, .85), seed=k) for k in range(40)))
            self.assertEqual((len(started), len(said)), (2, 1))
            self.assertGreater(len(seen), 3)
            hidden, knot_panel.HIDDEN_S = knot_panel.HIDDEN_S, .5       # and when the panel is hidden, it ends
            time.sleep(1.5)
            knot_panel.HIDDEN_S = hidden
            self.assertIsNotNone(started[1].poll())
        finally:
            knot_panel.subprocess.Popen = popen

    @unittest.skipUnless(shutil.which("swiftc") and sys.platform == "darwin", "needs Apple's compiler")
    def test_the_window_comes_and_goes(self):
        """Opens a real window for some seconds."""
        def windows():
            return subprocess.run(["pgrep", "-f", "knot_window_.* http://127"], capture_output=True, text=True).stdout.split()
        before = set(windows())
        mine = lambda: [w for w in windows() if w not in before]
        panel = knot_panel.Panel()
        pictures = [flower(6, (.3, .58, .85), seed=k) for k in range(40)]
        play(panel, pictures * 2)
        self.assertEqual(len(mine()), 1)                             # Knots is ticked: there it is
        subprocess.run(["kill", *mine()])                            # closed by hand (its program ends): it stays closed
        play(panel, pictures[:15])
        self.assertEqual(mine(), [])
        time.sleep(knot_panel.AWAY_S + .5)                           # unticked and ticked again: back
        play(panel, pictures[:20])
        self.assertEqual(len(mine()), 1)
        time.sleep(knot_panel.AWAY_S + .5)                           # unticked: gone
        self.assertEqual(mine(), [])


if __name__ == "__main__":
    unittest.main()
