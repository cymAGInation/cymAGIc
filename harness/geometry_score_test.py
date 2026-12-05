"""Score regressions through real GUDHI/scorer and Learn's teacher, no rig I/O.

Run: python3 harness/geometry_score_test.py
These check measurement/control contracts, not performance on real water.
"""
import collections
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT)]
# Imports must not create a cache in the user's home directory.
_cache = tempfile.TemporaryDirectory(prefix="cymagic-score-")
os.environ["MPLCONFIGDIR"] = _cache.name
import cymatic_resonance_finder_hypergraph as hg
from nudge_controller import NeuralNudger, ResonanceMap


class GeometryScoreTests(unittest.TestCase):
    def measured_pattern(self):
        yy, xx = np.mgrid[:96, :96]
        image = np.full((96, 96), 0.8)
        # Unequal, irregularly spaced dark features: no hexagonal template.
        for r, c, width in [(15, 18, 3), (20, 47, 5), (14, 78, 3),
                            (45, 12, 4), (49, 42, 3), (40, 75, 6),
                            (78, 20, 5), (72, 52, 3), (81, 80, 4)]:
            image -= 0.5 * np.exp(-((yy-r)**2 + (xx-c)**2) / (2 * width**2))
        pers, _ = hg.compute_cubical_ph(image, sigma=1, min_persist=0.01)
        self.assertGreater(len(pers), 3)
        stats = hg.pers_stats(pers)
        stats["delaunay"] = hg.compute_delaunay_regularity(stats["h0"], image.shape)
        s = hg.StabilityScorer(window=8, score_mode="geometry")
        for _ in range(8):
            s.update(pers, stats)
        return s

    def test_static_irregular_geometry_is_not_zero(self):
        s = self.measured_pattern()
        self.assertGreater(s.score, 0)
        self.assertEqual(s.legacy_score, 0)  # no persistence oscillation
        before = s.score
        s.regularity_history = collections.deque([0.0] * 8, maxlen=8)
        self.assertEqual(s.score, before)  # no uniform-lattice requirement
        s.score_mode = "legacy"
        self.assertEqual(s.score, 0)
        s.reset()
        self.assertEqual(s.score, 0)

    def test_breathing_is_not_required_or_rewarded(self):
        s = self.measured_pattern()
        steady = s.score
        mean = s.mean_persistence
        s.persistence_history = collections.deque([mean * v for v in
                                                   (0.5, 1.5) * 4], maxlen=8)
        self.assertAlmostEqual(s.score, steady)
        expected_old = mean * min(1, s.total_features / 12) * s.mean_regularity
        self.assertAlmostEqual(s.legacy_score, expected_old)

    def test_learn_still_penalizes_motion_and_faintness(self):
        s = self.measured_pattern()
        n = NeuralNudger(freq=60, memory=ResonanceMap(), verbose=False)
        n._baseline_score = 0.0
        n.scale = s.score
        for _ in range(20):
            n.sense(0.0, 0.0, 0.0)
        defined, still = n._teacher(s.score)
        good = n._food(s.score, defined, still)
        self.assertGreater(good, 0)
        n._sense = []
        for _ in range(20):
            n.sense(0.0, 0.0, n.MOVING_X * 2)
        defined, still = n._teacher(s.score)
        self.assertLess(n._food(s.score, defined, still), good)
        defined, still = n._teacher(0.0)
        self.assertEqual(n._food(0.0, defined, still), 0)
        # Static texture on the silent dish is not newly formed geometry.
        n._baseline_score = s.score
        defined, still = n._teacher(s.score)
        self.assertEqual(n._food(s.score, defined, still), 0)

    def test_score_memories_are_isolated_and_explicit_paths_preserved(self):
        new = SimpleNamespace(score_mode="geometry")
        old = SimpleNamespace(score_mode="legacy")
        hg.resolve_score_memory_paths(new)
        hg.resolve_score_memory_paths(old)
        for key in vars(old).keys() - {"score_mode"}:
            self.assertNotEqual(getattr(new, key), getattr(old, key))
            self.assertIn("_geometry_v1", getattr(new, key))
        paths = vars(new).copy()
        hg.resolve_score_memory_paths(new)
        self.assertEqual(vars(new), paths)
        explicit = SimpleNamespace(score_mode="geometry", map="/tmp/test.jsonl",
                                   dish_map="/tmp/test.json", locks="/tmp/locks.csv")
        hg.resolve_score_memory_paths(explicit)
        self.assertEqual(explicit.map, "/tmp/test.jsonl")
        self.assertEqual(explicit.dish_map, "/tmp/test.json")
        self.assertEqual(explicit.locks, "/tmp/locks.csv")

    def test_every_strategy_defaults_to_legacy(self):
        # Geometry fell as patterns formed on the real dish (10-23): Learn
        # included, every strategy keeps the legacy score and original files.
        for strategy in ("nudge", "nudge_rules", "slime", "peak_seek", "ramp"):
            with self.subTest(strategy=strategy):
                args = SimpleNamespace(**{strategy: True})
                hg.resolve_score_memory_paths(args)
                self.assertEqual(args.score_mode, "legacy")
                self.assertNotIn("_geometry_v1", args.dish_map)
                self.assertEqual(args.locks, "locks.csv")
        self.assertEqual(hg.StabilityScorer().score_mode, "legacy")
        explicit = SimpleNamespace(nudge=True, score_mode="geometry")
        hg.resolve_score_memory_paths(explicit)
        self.assertEqual(explicit.score_mode, "geometry")
        self.assertIn("_geometry_v1", explicit.amp_codex)


class BarcodeHistoryTests(unittest.TestCase):
    def test_saved_bars_round_trip_with_capture_context_and_empty_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "bars.jsonl")
            writer = hg.BarcodeHistory(path)
            bars = np.array([[0, 0.1, 0.8, 2, 3, 4, 5],
                             [1, 0.2, 0.7, 6, 7, 8, 9]])
            capture = {"time": 123.0, "frequency_hz": 60.0,
                       "command_amplitude": 0.2,
                       "mask": {"cx": 10, "cy": 11, "radius": 8}}
            writer.append(bars, capture, (24, 32), 4.0, 0.001)
            writer.append(np.empty((0, 7)), capture, (24, 32), 4.0, 0.001)
            rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            np.testing.assert_array_equal(rows[0]["bars"], bars)
            self.assertEqual(rows[0]["capture"], capture)
            self.assertEqual(rows[0]["image_shape"], [24, 32])
            self.assertEqual(rows[1]["bars"], [])
            self.assertEqual(rows[0]["session"], rows[1]["session"])
            self.assertNotEqual(writer.session, hg.BarcodeHistory(path).session)

    def test_worker_keeps_input_settings_even_if_caller_retunes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "bars.jsonl")
            worker = hg.TDAWorker(sigma=1, barcode_path=path)
            capture = {"frequency_hz": 60.0, "time": 1.0}
            image = np.full((32, 32), 0.8)
            image[8:12, 8:12] = 0.1
            image[20:24, 20:24] = 0.2
            worker.put(image, capture)
            capture["frequency_hz"] = 90.0
            worker.start()
            try:
                pers, stats, smooth = worker._out.get(timeout=10)
            finally:
                worker.stop()
                worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            row = json.loads(Path(path).read_text())
            self.assertEqual(row["capture"]["frequency_hz"], 60.0)
            # Saved to 5 decimals, pixels as integers.
            np.testing.assert_allclose(row["bars"], pers, rtol=0, atol=5e-6)
            self.assertTrue(all(isinstance(v, int) for b in row["bars"]
                                for v in (b[0], *b[3:])))
            self.assertEqual(smooth.shape, image.shape)


if __name__ == "__main__":
    try:
        unittest.main()
    finally:
        _cache.cleanup()
