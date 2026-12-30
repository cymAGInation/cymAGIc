"""The live weaver without a dish: made-up water in, weaves out.

    python3 harness/live_weaver_test.py
"""
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import braid
import live_weaver as lw

lw.phase_view.SAY_S = 1e20
lw.PATTERN = 200                 # the made-up water is plainer than the real
y, x = np.mgrid[:600, :600] - 299.5
R, TURN = np.hypot(x, y) / 300, np.arctan2(y, x)


class Water:
    """Six arms and three rings that rock at half the tone, caught at any moment."""

    def __init__(self):
        self.hz, self.amp, self.looks, self.broken = 40., .2, 0, False
        self.rng, self.asked = np.random.default_rng(0), []

    def playing(self):
        if self.broken:
            raise OSError("gone")
        return self.hz, self.amp, True

    def glance(self, after):
        time.sleep(.05)
        return after + 1, Water.look(self)[0]

    def last(self):
        amp, self.amp = self.amp, .2
        pic, hz, _, _ = Water.look(self)
        self.amp = amp
        return pic, 41.5

    def play(self, hz):
        self.asked.append(hz)

    def stop(self):
        self.asked.append("stop")

    def look(self):
        if self.broken:
            raise OSError("gone")
        self.looks += 1
        now = self.rng.uniform(0, 2 * np.pi)
        lines = np.exp(-(np.sin(3 * TURN) * R * 9) ** 2) * (1 + .5 * np.cos(now)) + np.exp(-(np.sin(3 * np.pi * R) * 4) ** 2) * (1 + .5 * np.sin(now))
        pic = 40 + 90 * lines * (R < .9) + self.rng.normal(0, 2, R.shape)
        return pic.clip(0, 255).astype(np.uint8), self.hz, self.amp, True


def unpack(data):
    size = int.from_bytes(data[:4], "little")
    head = json.loads(data[4:4 + size])
    n, at = head["points"], 4 + size
    xy = np.frombuffer(data, "<u2", 2 * n, at).reshape(-1, 2) / head.get("places", 1)
    rest = np.frombuffer(data, np.uint8, 4 * n, at + 4 * n).reshape(4, -1)
    assert len(data) == at + 8 * n
    return head, xy, rest


class WeaverTest(unittest.TestCase):
    def setUp(self):
        self.water, self.stop = Water(), threading.Event()
        self.weaver = lw.Weaver(self.water, log=lambda s: self.fail(s))
        self.braider = lw.Braider(self.water, log=lambda s: self.fail(s))
        self.server = lw.serve(self.weaver, 0, self.braider)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        for job in (self.weaver.watch, self.weaver.work, self.braider.work, self.braider.rocking):
            threading.Thread(target=job, args=(self.stop,), daemon=True).start()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=15) as r:
            return r.headers, r.read()

    def weave(self, after, want=lambda head: True):
        for _ in range(12):
            headers, data = self.get(f"/weave?after={after}")
            after, (head, xy, rest) = int(headers["X-Weave"]), unpack(data)
            if want(head):
                return after, head, xy, rest
        self.fail("the weave asked for never came")

    def test_the_whole_of_it(self):
        time.sleep(.5)
        self.assertEqual(self.water.looks, 0)                              # nobody is looking: it rests
        n, head, xy, rest = self.weave(0, lambda h: h["playing"])
        self.assertEqual((head["hz"], sum(head["lengths"])), (40., head["points"]))
        self.assertGreater(head["crossings"], 60)
        self.assertTrue((np.hypot(*(xy / head["side"] - .5).T) < .5).all())
        first = 0
        for k in head["lengths"]:                                          # every loop is closed
            loop = xy[first:first + k]
            first += k
            self.assertLess(np.hypot(*(loop[0] - loop[-1])), 2.5 * head["step"])
        self.assertLess(rest[1].min(), 40)                                 # some of it under, some of it over
        self.assertGreater(rest[1].max(), 215)
        self.assertEqual(self.get("/water.jpg")[1][:2], b"\xff\xd8")
        self.assertIn(b"Live weaver", self.get("/")[1])
        while len(self.weaver.view.full) < lw.ENOUGH + 2:                  # enough of the cycle: colours
            n = self.weave(n)[0]
        n, head, xy, rest = self.weave(self.weave(n)[0])
        self.assertGreater(rest[3].max(), 60)
        self.water.amp = 0.                                                # the tone stops
        n, head, *_ = self.weave(n, lambda h: not h["playing"])
        self.assertEqual((head["rests"], head["trouble"]), (40., None))    # it rests on the last live pattern
        self.assertGreater(head["points"], 0)
        self.water.broken = True                                           # the dish is gone, and says so
        n, head, *_ = self.weave(n, lambda h: h["trouble"])
        self.assertFalse(head["playing"])
        self.water.broken, self.water.amp, self.water.hz = False, .2, 43.  # and back
        n, head, *_ = self.weave(n, lambda h: h["playing"])
        self.assertEqual(head["hz"], 43.)

    def post(self, path, body=b"{}", **headers):
        ask = urllib.request.Request(self.url + path, data=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
        try:
            with urllib.request.urlopen(ask, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_quiet_from_the_start_shows_the_gallery(self):
        self.water.amp = 0.
        head = self.weave(0)[1]
        self.assertEqual((head["playing"], head["rests"]), (False, 41.5))
        self.assertGreater(head["points"], 0)

    def test_play_and_stop(self):
        self.assertEqual(self.post("/play", b'{"hz": 40.62}', X_Weaver="1"), 200)
        self.assertEqual(self.post("/stop", X_Weaver="1"), 200)
        self.assertEqual(self.water.asked, [40.6, "stop"])
        for body in (b'{"hz": 400}', b'{"hz": "nan"}', b'{"hz": null}', b"loud", b"[]"):
            self.assertEqual(self.post("/play", body, X_Weaver="1"), 400, body)
        self.assertEqual(self.post("/play", b'{"hz": 40}'), 403)                             # some other page
        self.assertEqual(self.post("/play", b'{"hz": 40}', X_Weaver="1", Host="evil.example"), 403)
        self.assertEqual(self.water.asked, [40.6, "stop"])

        def closed(hz):
            raise SystemExit("The finder isn't running")
        self.water.play = closed
        self.assertEqual(self.post("/play", b'{"hz": 40}', X_Weaver="1"), 503)               # said, and the weaver lives on
        self.assertEqual(self.post("/stop", X_Weaver="1"), 200)

    def braid(self, after):
        with urllib.request.urlopen(f"{self.url}/braid?after={after}", timeout=15) as r:
            n, data = int(r.headers["X-Weave"]), r.read()
        size = int.from_bytes(data[:4], "little")
        head = json.loads(data[4:4 + size])
        xy = np.frombuffer(data, "<u2", 2 * head["points"], 4 + size).reshape(-1, 2) * head["side"] / 65535
        many, ends = head["points"], 4 + size + 6 * head["points"]
        if head["names"] == "new":                                   # last of all: who is who (every point once), and the colours
            ways = np.frombuffer(data, "<u2", 4 * many // 22, len(data) - many - 4 * many // 11).reshape(-1, 2)
            who = np.stack(braid.points(ways)[:2], 1)
            self.assertEqual(len(np.unique(who, axis=0)), many)
            self.edge = who[:, 0] // 4
        rows = {"new": many, "some": np.isin(self.edge, head.get("fresh", [])).sum()}.get(head["sway"], 0)
        self.assertEqual(len(data), ends + 13 * rows + (many + 4 * many // 11) * (head["names"] == "new"))
        return n, head, xy

    def test_the_braid_page(self):
        self.assertIn(b"BraidView", self.get("/braid_view.js")[1])
        n, first, a = self.braid(0)
        self.assertTrue(first["playing"])
        self.assertEqual((len(first["hues"]), sum(first["lengths"])), (first["loops"], first["points"]))
        self.assertLess(abs(first["now"] - first["at"]), 3000)
        time.sleep(3)
        head = self.braid(0)[1]                                      # the same braid, not a new one every look
        self.assertEqual((head["weave"], head["points"]), (first["weave"], first["points"]))
        self.water.amp = 0.                                          # the tone stops: it stays as it lies
        while head["playing"]:
            n, head, b = self.braid(n)
        self.assertEqual((head["weave"], head["points"]), (first["weave"], first["points"]))
        self.water.broken, self.water.amp = True, .2
        self.braider.told = None
        while not head["trouble"]:
            n, head, b = self.braid(n)
        self.assertFalse(head["playing"])

    def test_the_ropes_rock_with_the_water(self):
        n, head, _ = self.braid(0)
        until = time.monotonic() + 25
        while head["sway"] != "new" and time.monotonic() < until:
            n, head, _ = self.braid(n)
        self.assertEqual(head["sway"], "new")
        self.assertEqual(self.braid(0)[1]["sway"], "new")            # a newcomer gets it too
        self.assertIn(self.braid(n)[1]["sway"], ("same", "new"))     # who has it isn't sent it again
        self.water.amp = 0.                                          # the tone stops: the ropes come to rest
        while head["playing"]:
            n, head, _ = self.braid(n)
        self.assertIsNone(head["sway"])

    def test_a_mend_sends_only_what_is_new(self):
        """Another ring comes: who has seen the braid before gets the new names, and the movement of just the new pieces."""
        n, head, _ = self.braid(0)
        until = time.monotonic() + 30
        while head["sway"] is None and time.monotonic() < until:
            n, head, _ = self.braid(n)
        first, known, seen = head["weave"], set(self.edge.tolist()), []
        real, cut = self.braider.braid._mend, []
        def once(threads, g, now, dt):                               # as if the longest thread had been gone for long
            if not cut:
                cut.append(1)
                self.braider.braid.absent[:] = 99.
                threads = sorted(threads, key=lambda t: len(t[2]))[:-1]
            return real(threads, g, now, dt)
        self.braider.braid._mend = once
        while time.monotonic() < until and len(seen) < 2:
            n, head, _ = self.braid(n)
            if head["names"] == "new":
                now = set(self.edge.tolist())
                if head["sway"] == "some":
                    self.assertEqual(set(head["fresh"]), now - known)
                seen.append(len(now & known) / len(now))
                known = now
        self.assertGreater(head["weave"], first)
        self.assertGreater(min(seen), .7)                            # nearly all of it is the same rope
        self.assertEqual(self.braid(0)[1]["names"], "new")           # a newcomer gets every name
        self.assertEqual(self.braid(n)[1]["names"], "same")

    def test_a_still_pattern_keeps_its_weave(self):
        """Two weaves of one still pattern lie on each other, whatever moments the camera caught."""
        n = 0
        while len(self.weaver.view.full) < 34:
            n = self.weave(n)[0]
        n, a, xa, _ = self.weave(n)
        n, b, xb, _ = self.weave(n)
        from scipy.spatial import cKDTree
        moved = cKDTree(xa).query(xb)[0]
        print(f"still pattern: {np.mean(moved < 6):.0%} of the new ropes lie on the old ones ({a['crossings']} and {b['crossings']} crossings)")
        self.assertGreater(np.mean(moved < 6), .9)


if __name__ == "__main__":
    unittest.main()
