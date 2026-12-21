"""
Cymatic Resonance Finder
========================
Drives a speaker/transducer at a fixed frequency, watches the live topology of
a dish of water through a camera, and tunes the amplitude until a standing wave
forms.

How it works
------------
  1. Outputs a sine wave at your chosen frequency through system audio
  2. Starts at low amplitude and ramps up
  3. Measures the dish with persistent homology every frame:
       - H0 = peaks, H1 = enclosed loops
       - low bottleneck distance  = the pattern is not changing (stable)
       - high total persistence   = strong, defined features (resonant)
  4. Tracks  stability_score = persistence / (1 + bottleneck)
  5. Locks when the score clears both a RELATIVE rise over its resting value
     and an ABSOLUTE floor, then backs the amplitude off to where the pattern
     first appeared rather than where confirmation finished
  6. Records every lock to CSV and builds a frequency -> best-amplitude map
     that sharpens across sessions

Reading the score
-----------------
The stability score is the number that matters. On the rig this was developed
on, sloshing and noise topped out around 0.22 while real standing waves ran
0.6-1.6, with an empty gap between them -- so --score-floor sits at 0.45. Your
dish will differ. Every RAMP line prints the live score; watch where your
pattern actually forms and set the floor in the gap.

Usage
-----
  python3 resonance_finder.py --freq 120
  python3 resonance_finder.py --freq 80 --amp-max 0.9
  python3 resonance_finder.py --list-audio
  python3 resonance_finder.py --help

Dependencies
------------
  pip install opencv-python numpy scikit-image Pillow sounddevice
  pip install cripser        # fast cubical persistent homology
  pip install gudhi          # optional fallback
"""

import argparse
import os
import json
import collections
import queue
import sys
import threading
import time
import tkinter as tk

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except ImportError:
    print("ERROR: Pillow not found.  pip install Pillow"); sys.exit(1)

import cv2
import numpy as np
from skimage.filters import gaussian

# --- GUDHI ---
try:
    from gudhi import CubicalComplex
    HAVE_CUBICAL = True
except ImportError:
    HAVE_CUBICAL = False
    print("[!] gudhi.CubicalComplex not available")

try:
    from gudhi.bottleneck import bottleneck_distance
    HAVE_BOTTLENECK = True
except ImportError:
    HAVE_BOTTLENECK = False

try:
    from gudhi import DelaunayComplex
    HAVE_DELAUNAY = True
except ImportError:
    HAVE_DELAUNAY = False
    print("[!] gudhi.DelaunayComplex not available")

# --- Audio ---
try:
    import sounddevice as sd
    HAVE_AUDIO = True
except ImportError:
    HAVE_AUDIO = False
    print("[!] sounddevice not found -- audio disabled.  pip install sounddevice")


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
#  Audio driver -- continuous sine wave with adjustable amplitude
# ──────────────────────────────────────────────────────────────────────────────

class SineDriver:
    """Outputs a continuous tone. Amplitude can be changed at any time.

    Normally one sine — the finder's single carrier. It can also drive SEVERAL
    frequencies at once (`set_partials`), which is useful for probing how two
    modes interact: their patterns superpose in the dish itself rather than
    being mixed electrically.
    """

    # Hard ceiling on the summed output. This drives a real amplifier and
    # transducer, so partials are scaled DOWN to fit rather than allowed to add
    # up: two carriers at their individually measured amplitudes would sum
    # past unity, clip, and put a square wave into the coil.
    MAX_SUM = 0.85

    def __init__(self, freq=120.0, amp=0.0, samplerate=None,
                 device=None, blocksize=1024):
        self.freq = freq
        self.amp = amp
        # Follow the DEVICE's native rate rather than assuming 44100. A rate
        # mismatch makes CoreAudio resample, and a resampler in the drive path
        # is both a latency source and a place for artefacts to appear.
        self.device = device
        self.blocksize = int(blocksize)
        self.samplerate = int(samplerate) if samplerate else self._device_rate()
        # Phase in RADIANS, accumulated per sample — not a sample counter.
        # The old form computed sin(2*pi*f*t) from absolute time t, so changing
        # f moved the whole argument at once: at t=60s a 2 Hz change jumps the
        # phase by 2*pi*2*60 ≈ 754 radians. That discontinuity is a click, and
        # through an amp into a transducer it is a thud that disturbs the very
        # standing wave the new frequency is trying to form. Accumulating phase
        # makes a retune inaudible and leaves the pattern intact.
        self._phase = 0.0
        # Extra partials beyond the main carrier: freq -> [target, phase, cur].
        # Phase is kept PER FREQUENCY and carried across changes, so a partial
        # that stays in the set is never restarted. Amplitude is kept as a
        # target the output GLIDES toward: switching a partial off instantly
        # cuts it mid-cycle, which is a step of up to its full amplitude and
        # clicks exactly as loudly as a phase jump would. A frequency that is
        # dropped fades over a block and is removed once it is silent.
        self._partials = {}
        self._amp_cur = float(amp)
        self.glitches = 0            # audio underruns reported by the device
        self._last_glitch_msg = 0.0
        self._lock = threading.Lock()
        self._stream = None

    @staticmethod
    def list_devices():
        """Every output device, so the drive can be pointed at the interface
        directly instead of whatever happens to be the system default."""
        if not HAVE_AUDIO:
            return []
        try:
            return [(i, d["name"], int(d["default_samplerate"]))
                    for i, d in enumerate(sd.query_devices())
                    if d["max_output_channels"] > 0]
        except Exception:
            return []

    def _resolve_device(self):
        """Accept an index or a name fragment; None = system default."""
        if self.device is None or not HAVE_AUDIO:
            return None
        try:
            return int(self.device)
        except (TypeError, ValueError):
            pass
        want = str(self.device).lower()
        for i, name, _sr in self.list_devices():
            if want in name.lower():
                return i
        print(f"[SineDriver] no output device matching {self.device!r}; "
              f"using the system default")
        return None

    def _device_rate(self, default=44100):
        if not HAVE_AUDIO:
            return default
        try:
            idx = self._resolve_device()
            info = sd.query_devices(idx if idx is not None
                                    else sd.default.device[1])
            return int(info["default_samplerate"])
        except Exception:
            return default

    def start(self):
        if not HAVE_AUDIO:
            print("[SineDriver] No audio -- running in silent mode")
            return
        idx = self._resolve_device()
        try:
            name = (sd.query_devices(idx if idx is not None
                                     else sd.default.device[1])["name"])
        except Exception:
            name = "default"
        self._stream = sd.OutputStream(
            samplerate=self.samplerate, channels=1, dtype="float32",
            callback=self._callback, blocksize=self.blocksize, device=idx)
        self._stream.start()
        print(f"[SineDriver] Started: {self.freq:.1f} Hz -> '{name}' "
              f"@ {self.samplerate} Hz, block {self.blocksize} "
              f"({self.blocksize / self.samplerate * 1000:.0f} ms)")

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def set_amp(self, amp):
        with self._lock:
            self.amp = float(np.clip(amp, 0.0, 1.0))

    def set_freq(self, freq):
        with self._lock:
            self.freq = float(freq)

    def set_partials(self, partials):
        """Drive several frequencies at once. `partials` is [(freq, amp), ...];
        the first is the main carrier (so the finder's own view of `freq`/`amp`
        stays meaningful), the rest are driven alongside it.

        Give each frequency the amplitude the finder measured for it. They
        are scaled together if they would sum past MAX_SUM — proportionally,
        so the balance is preserved and each still sits at the relative
        level that makes its pattern form."""
        items = [(float(f), max(0.0, float(a))) for f, a in partials
                 if f and f > 0]
        with self._lock:
            if not items:
                for st in self._partials.values():
                    st[0] = 0.0            # fade out, do not cut
                self.amp = 0.0
                return
            total = sum(a for _, a in items)
            scale = min(1.0, self.MAX_SUM / total) if total > 0 else 0.0
            self.freq, self.amp = items[0][0], items[0][1] * scale
            wanted = {f: a * scale for f, a in items[1:]}
            for f, st in self._partials.items():
                st[0] = wanted.pop(f, 0.0)   # departing modes fade to zero
            for f, a in wanted.items():
                self._partials[f] = [a, 0.0, 0.0]   # new ones fade in from zero
            # Reclaim anything already silent. The callback does this too, but
            # it is the only thing that does — and with no audio device there IS
            # no callback, so without this the dict grows without bound every
            # time the driven set changes.
            for f in [f for f, st in self._partials.items()
                      if st[0] <= 1e-6 and st[2] <= 1e-6]:
                self._partials.pop(f, None)

    @property
    def partial_freqs(self):
        """What is actually being driven — a partial on its way out is still in
        the dict for a few milliseconds, but it is no longer being driven."""
        with self._lock:
            return [self.freq] + sorted(f for f, st in self._partials.items()
                                        if st[0] > 1e-6)

    def _callback(self, outdata, frames, time_info, status):
        # ── Realtime callback discipline ──
        # Take the lock EXACTLY TWICE: once to snapshot, once to write back.
        # It used to be taken once per partial inside the mixing loop, which is
        # an audio-thread antipattern: the main thread holds this same lock and
        # is busy with persistent homology, OpenCV and Tk, so every extra
        # acquisition is another chance for the audio thread to block past its
        # deadline. A missed deadline is an underrun, and an underrun is a POP.
        if status:
            # sounddevice reports underflow here and we used to throw it away,
            # which made "why is it popping?" unanswerable. Count it, and say so
            # occasionally rather than on every block.
            self.glitches += 1
            now = time.time()
            if now - self._last_glitch_msg > 5.0:
                self._last_glitch_msg = now
                print(f"[SineDriver] audio underrun ({self.glitches} total) — "
                      f"{status}. That is the popping: the callback missed its "
                      f"deadline. Try a larger --audio-block, or send straight "
                      f"to the interface with --audio-device.")
        with self._lock:
            freq, amp_t = self.freq, self.amp
            amp_c, self._amp_cur = self._amp_cur, amp_t
            extra = [(f, v[0], v[1], v[2]) for f, v in self._partials.items()]
            phase0 = self._phase

        n = np.arange(1, frames + 1)
        # Amplitude glides linearly across the block (~23 ms at 1024 frames),
        # which keeps the per-sample step far below the waveform's own slope.
        ramp = np.linspace(0.0, 1.0, frames, endpoint=True)
        ph = phase0 + (2.0 * np.pi * freq / self.samplerate) * n
        sig = (amp_c + (amp_t - amp_c) * ramp) * np.sin(ph)
        new_phase = float(ph[-1] % (2.0 * np.pi))     # float64 keeps precision
        updates, done = [], []
        for f, a_t, p0, a_c in extra:
            pph = p0 + (2.0 * np.pi * f / self.samplerate) * n
            sig = sig + (a_c + (a_t - a_c) * ramp) * np.sin(pph)
            if a_t <= 1e-6 and a_c <= 1e-6:
                done.append(f)               # faded out; safe to forget
            else:
                updates.append((f, float(pph[-1] % (2.0 * np.pi)), a_t))

        with self._lock:
            self._phase = new_phase
            for f, pend, a_t in updates:
                st = self._partials.get(f)
                if st is not None:
                    st[1], st[2] = pend, a_t
            for f in done:
                self._partials.pop(f, None)
        outdata[:, 0] = np.clip(sig, -1.0, 1.0).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
#  Topology helpers (reused from cymatic_gudhi_camera.py)
# ──────────────────────────────────────────────────────────────────────────────

def make_mask(H, W, cx, cy, radius):
    ys, xs = np.ogrid[:H, :W]
    return (xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2


def apply_mask(gray_u8, mask):
    img = gray_u8.astype(np.float64) / 255.0
    fill = float(img[mask].mean()) if mask.any() else 0.5
    out = np.full_like(img, fill)
    out[mask] = img[mask]
    return out


def compute_cubical_ph(masked_f64, sigma=4.0, min_persist=0.001):
    """Returns (pers_array_7col, smooth_image).
    Each row: [dim, birth, death, birth_row, birth_col, death_row, death_col].
    Death location is needed for the geoCanvas H1 loop ellipses."""
    img = np.clip(gaussian(masked_f64, sigma=sigma), 0.0, 1.0)
    if not HAVE_CUBICAL:
        return np.empty((0, 7)), img
    cc = CubicalComplex(top_dimensional_cells=img.astype(np.float64))
    pers = cc.persistence()
    h, w = img.shape
    used = np.zeros((h, w), dtype=bool)
    used_d = np.zeros((h, w), dtype=bool)
    rows = []
    for dim, (b, d) in pers:
        if d == float("inf"):
            continue
        lt = d - b
        if lt < min_persist or lt > 0.99:
            continue
        diff = np.abs(img - b)
        diff[used] = 999.0
        flat_idx = int(np.argmin(diff))
        br = flat_idx // w
        bc = flat_idx % w
        used[br, bc] = True
        # Destroyer location: nearest pixel to the death value
        diff_d = np.abs(img - d)
        diff_d[used_d] = 999.0
        flat_d = int(np.argmin(diff_d))
        dr = flat_d // w
        dc = flat_d % w
        used_d[dr, dc] = True
        rows.append([dim, b, d, br, bc, dr, dc])
    if rows:
        return np.array(rows), img
    return np.empty((0, 7)), img


def pers_stats(pers_arr):
    """Compute H0/H1 counts and total persistence from 5-col numpy array."""
    if len(pers_arr) == 0:
        return {"n0": 0, "n1": 0, "h0": np.empty((0, 5)), "h1": np.empty((0, 5)),
                "sum0": 0.0, "sum1": 0.0, "total_persistence": 0.0}
    h0 = pers_arr[pers_arr[:, 0] == 0]
    h1 = pers_arr[pers_arr[:, 0] == 1]
    sum0 = float((h0[:, 2] - h0[:, 1]).sum()) if len(h0) else 0.0
    sum1 = float((h1[:, 2] - h1[:, 1]).sum()) if len(h1) else 0.0
    return {
        "n0": len(h0), "n1": len(h1),
        "h0": h0, "h1": h1,
        "sum0": sum0, "sum1": sum1,
        "total_persistence": sum0 + sum1,
    }


def compute_bottleneck_dist(pers_a, pers_b):
    """Bottleneck distance between two 5-col persistence arrays."""
    if not HAVE_BOTTLENECK or len(pers_a) == 0 or len(pers_b) == 0:
        return 0.0
    try:
        dgm_a = pers_a[:, 1:3] if isinstance(pers_a, np.ndarray) else np.array([[b, d] for _, b, d, *_ in pers_a])
        dgm_b = pers_b[:, 1:3] if isinstance(pers_b, np.ndarray) else np.array([[b, d] for _, b, d, *_ in pers_b])
        return float(bottleneck_distance(dgm_a, dgm_b))
    except Exception:
        return 0.0


# ──────────────────────────────────────────────────────────────────────────────
#  Delaunay regularity — measures how close H0 peaks form a crystal lattice
# ──────────────────────────────────────────────────────────────────────────────

def compute_delaunay_regularity(h0, img_shape):
    """Compute Delaunay triangulation regularity from H0 peak locations.

    Returns dict with:
      regularity:    0→1  (1 = perfect hexagonal lattice)
      n_triangles:   number of Delaunay triangles
      mean_area:     mean triangle area
      area_cv:       coefficient of variation of triangle areas
      edge_cv:       coefficient of variation of edge lengths
      mean_degree:   mean vertex degree (6 = perfect hex)
    """
    empty = {"regularity": 0.0, "n_triangles": 0, "mean_area": 0.0,
             "area_cv": 999.0, "edge_cv": 999.0, "mean_degree": 0.0,
             "points": np.empty((0, 2)), "triangles": []}

    if not HAVE_DELAUNAY or len(h0) < 4:
        return empty

    try:
        # H0 cols: [dim, birth, death, row, col] — use (col, row) as 2D coords
        # Normalize to [0, 1] so regularity is scale-independent
        h_img, w_img = img_shape
        pts = np.column_stack([
            h0[:, 4] / max(w_img, 1),   # x = col normalized
            h0[:, 3] / max(h_img, 1),   # y = row normalized
        ])

        dc = DelaunayComplex(points=pts.tolist(), precision="fast")
        st = dc.create_simplex_tree()

        # Extract triangles (2-simplices)
        triangles = [s for s, _ in st.get_simplices() if len(s) == 3]
        if len(triangles) < 2:
            return empty

        # Compute triangle areas and edge lengths
        areas = []
        all_edges = []
        degree = {}
        for tri in triangles:
            p0, p1, p2 = pts[tri[0]], pts[tri[1]], pts[tri[2]]
            # Area via cross product
            area = 0.5 * abs((p1[0]-p0[0])*(p2[1]-p0[1]) -
                             (p2[0]-p0[0])*(p1[1]-p0[1]))
            areas.append(area)
            # Edge lengths
            for a, b in [(p0,p1), (p1,p2), (p0,p2)]:
                all_edges.append(np.hypot(a[0]-b[0], a[1]-b[1]))
            # Vertex degrees
            for v in tri:
                degree[v] = degree.get(v, 0) + 1

        areas = np.array(areas)
        edges = np.array(all_edges)

        mean_area = float(areas.mean())
        area_cv = float(areas.std() / max(mean_area, 1e-9))
        edge_cv = float(edges.std() / max(edges.mean(), 1e-9))
        mean_deg = float(np.mean(list(degree.values())))

        # Raw regularity: low area_cv + low edge_cv = regular lattice
        raw_reg = 1.0 / (1.0 + area_cv + edge_cv)
        # Scale by mesh density — few triangles = trivially regular = meaningless
        # Need ~10+ triangles for a meaningful regularity assessment
        density = min(1.0, len(triangles) / 10.0)
        regularity = raw_reg * density

        return {
            "regularity": regularity,
            "n_triangles": len(triangles),
            "mean_area": mean_area,
            "area_cv": area_cv,
            "edge_cv": edge_cv,
            "mean_degree": mean_deg,
            "points": pts,          # (N,2) normalized [x,y] — hypergraph vertices
            "triangles": triangles, # index triples — hyperedges
        }

    except Exception as e:
        return empty


# ──────────────────────────────────────────────────────────────────────────────
#  Inferno LUT
# ──────────────────────────────────────────────────────────────────────────────

_INFERNO_LUT = (
    plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3] * 255
).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
#  TDA Worker (background thread)
# ──────────────────────────────────────────────────────────────────────────────

class TDAWorker(threading.Thread):
    def __init__(self, sigma=4.0, min_persist=0.001):
        super().__init__(daemon=True, name="tda")
        self.sigma = sigma
        self.min_persist = min_persist
        self._in = queue.Queue(maxsize=1)
        self._out = queue.Queue(maxsize=1)
        self._run = threading.Event(); self._run.set()
        _empty5 = np.empty((0, 5))
        _empty_del = {"regularity": 0.0, "n_triangles": 0, "mean_area": 0.0,
                      "area_cv": 999.0, "edge_cv": 999.0, "mean_degree": 0.0,
                      "points": np.empty((0, 2)), "triangles": []}
        self._last = (_empty5,
                      {"n0": 0, "n1": 0, "h0": _empty5, "h1": _empty5,
                       "sum0": 0.0, "sum1": 0.0, "total_persistence": 0.0,
                       "delaunay": _empty_del},
                      np.zeros((32, 32)))

    def put(self, arr):
        try: self._in.put_nowait(arr)
        except queue.Full:
            try: self._in.get_nowait()
            except queue.Empty: pass
            try: self._in.put_nowait(arr)
            except queue.Full: pass

    def get(self):
        try: self._last = self._out.get_nowait()
        except queue.Empty: pass
        return self._last

    def stop(self): self._run.clear()

    def run(self):
        while self._run.is_set():
            try: arr = self._in.get(timeout=0.05)
            except queue.Empty: continue
            try:
                pers, smooth = compute_cubical_ph(arr, self.sigma, self.min_persist)
                stats = pers_stats(pers)
                # Delaunay regularity from H0 peak locations
                stats["delaunay"] = compute_delaunay_regularity(
                    stats["h0"], arr.shape)
                res = (pers, stats, smooth)
            except Exception as e:
                print(f"  [TDA] {e}"); continue
            try: self._out.put_nowait(res)
            except queue.Full:
                try: self._out.get_nowait()
                except queue.Empty: pass
                try: self._out.put_nowait(res)
                except queue.Full: pass


# ──────────────────────────────────────────────────────────────────────────────
#  Stability Scorer
# ──────────────────────────────────────────────────────────────────────────────

class StabilityScorer:
    """
    Tracks topology stability over a sliding window.

    stability_score = total_persistence / (1 + mean_bottleneck)

    High score = strong features that aren't changing = resonant standing wave.
    """

    def __init__(self, window=30):
        self.window = window
        self.bottleneck_history = collections.deque(maxlen=window)
        self.persistence_history = collections.deque(maxlen=window)
        self.betti0_history = collections.deque(maxlen=window)
        self.betti1_history = collections.deque(maxlen=window)
        self.regularity_history = collections.deque(maxlen=window)
        self.jitter_history = collections.deque(maxlen=window)
        self.lifespan_history = collections.deque(maxlen=window)
        self._prev_pers = np.empty((0, 5))
        self._prev_h0_positions = None  # (N, 2) array of [row, col]

    def reset(self):
        self.bottleneck_history.clear()
        self.persistence_history.clear()
        self.betti0_history.clear()
        self.betti1_history.clear()
        self.regularity_history.clear()
        self.jitter_history.clear()
        self.lifespan_history.clear()
        self._prev_pers = np.empty((0, 5))
        self._prev_h0_positions = None

    def _compute_node_jitter(self, h0):
        """Mean nearest-neighbor displacement of H0 nodes vs previous frame."""
        if len(h0) < 2:
            self._prev_h0_positions = None
            return 0.0

        positions = np.column_stack([h0[:, 3], h0[:, 4]])  # [row, col]

        if self._prev_h0_positions is None or len(self._prev_h0_positions) < 2:
            self._prev_h0_positions = positions
            return 0.0

        # For each current node, find nearest previous node
        from scipy.spatial import cKDTree
        tree = cKDTree(self._prev_h0_positions)
        dists, _ = tree.query(positions, k=1)
        jitter = float(np.mean(dists))

        self._prev_h0_positions = positions
        return jitter

    def update(self, pers_list, stats):
        bn = compute_bottleneck_dist(self._prev_pers, pers_list)
        self._prev_pers = pers_list

        self.bottleneck_history.append(bn)
        self.persistence_history.append(stats["total_persistence"])
        self.betti0_history.append(stats["n0"])
        self.betti1_history.append(stats["n1"])
        del_stats = stats.get("delaunay", {})
        self.regularity_history.append(del_stats.get("regularity", 0.0))

        # Node jitter: how much H0 peaks move between frames
        h0 = stats.get("h0", np.empty((0, 5)))
        jitter = self._compute_node_jitter(h0)
        self.jitter_history.append(jitter)

        # Mean lifespan per feature (not total persistence)
        n_features = stats["n0"] + stats["n1"]
        if n_features > 0:
            self.lifespan_history.append(stats["total_persistence"] / n_features)
        else:
            self.lifespan_history.append(0.0)

    @property
    def mean_bottleneck(self):
        if not self.bottleneck_history:
            return 0.0
        return float(np.mean(self.bottleneck_history))

    @property
    def mean_persistence(self):
        if not self.persistence_history:
            return 0.0
        return float(np.mean(self.persistence_history))

    @property
    def mean_h0(self):
        if not self.betti0_history:
            return 0.0
        return float(np.mean(self.betti0_history))

    @property
    def mean_h1(self):
        if not self.betti1_history:
            return 0.0
        return float(np.mean(self.betti1_history))

    @property
    def betti_cv(self):
        """Coefficient of variation of Betti counts — relative stability."""
        if len(self.betti0_history) < 3:
            return 999.0
        std_sum = (float(np.std(list(self.betti0_history))) +
                   float(np.std(list(self.betti1_history))))
        mean_sum = self.mean_h0 + self.mean_h1
        return std_sum / max(mean_sum, 1e-6)

    @property
    def persistence_std(self):
        if len(self.persistence_history) < 3:
            return 0.0
        return float(np.std(list(self.persistence_history)))

    @property
    def persistence_cv(self):
        """Coefficient of variation of persistence — relative oscillation."""
        mp = self.mean_persistence
        if mp < 1e-9:
            return 0.0
        return self.persistence_std / mp

    @property
    def mean_jitter(self):
        """Mean node position displacement between frames."""
        if not self.jitter_history:
            return 0.0
        return float(np.mean(self.jitter_history))

    @property
    def mean_lifespan(self):
        """Mean persistence lifespan per feature (bar length)."""
        if not self.lifespan_history:
            return 0.0
        return float(np.mean(self.lifespan_history))

    @property
    def total_features(self):
        return self.mean_h0 + self.mean_h1

    @property
    def mean_regularity(self):
        if not self.regularity_history:
            return 0.0
        return float(np.mean(self.regularity_history))

    @property
    def score(self):
        """Higher = active standing wave with regular Delaunay lattice.

        Components (all frequency-independent):
          richness:    total features must be high (phase transition)
          oscillation: bars must be breathing (not static artifacts)
          regularity:  Delaunay mesh must be regular (crystal lattice)
          betti_cv:    same topology repeats (not chaos)

        At resonance: many features, oscillating, forming a regular
        Voronoi/Delaunay lattice with consistent Betti numbers.
        """
        mp = self.mean_persistence
        richness = min(1.0, self.total_features / 12.0)
        oscillation = min(1.0, self.persistence_cv / 0.15)
        reg = self.mean_regularity  # 0→1, from Delaunay triangle uniformity
        return mp * richness * oscillation * reg / (1.0 + self.betti_cv)

    @property
    def is_settled(self):
        """True if we have enough samples and topology is consistent."""
        if len(self.bottleneck_history) < self.window // 2:
            return False
        return self.mean_bottleneck < 0.02 and self.betti_cv < 0.3


# ──────────────────────────────────────────────────────────────────────────────
#  Rig profile — the learned physics of the dish
# ──────────────────────────────────────────────────────────────────────────────
#
# The "analog neural cymatic computer": the dish is a physical oracle, the finder
# measures it, and this learns its transfer function — frequency → resonant
# amplitude and the achievable standing-wave score. The model is a radial-basis
# network (a Gaussian bump on every measured frequency); reading it out gives
# both a prediction AND an uncertainty (low where samples are sparse), which is
# exactly what tells the explorer where to sample next. Persisted per rig as
# JSON, so the understanding sharpens across sessions instead of restarting cold.

class RigProfile:
    def __init__(self, path, band=(28.0, 120.0), bandwidth=4.0):
        self.path = path
        self.band = band
        self.bw = float(bandwidth)              # RBF width in Hz
        self.samples = {}                       # freq_bin(int) -> (freq, amp, score)
        self.load()

    # ── measurement ──
    def add(self, freq, amp, score):
        b = int(round(freq))
        prev = self.samples.get(b)
        # Keep the best standing wave seen at each frequency.
        if prev is None or score >= prev[2]:
            self.samples[b] = (float(freq), float(amp), float(score))
            self.save()

    def _pts(self):
        return list(self.samples.values())

    # ── RBF read-out: weighted by a Gaussian on distance in Hz ──
    def _weights(self, freq):
        pts = self._pts()
        if not pts:
            return [], 0.0
        w = [np.exp(-((freq - f) / self.bw) ** 2) for (f, _a, _s) in pts]
        return w, float(sum(w))

    def predict_amp(self, freq, default=0.25):
        pts = self._pts()
        w, sw = self._weights(freq)
        if sw < 1e-6:
            return default
        return float(sum(wi * a for wi, (_f, a, _s) in zip(w, pts)) / sw)

    def predict_score(self, freq):
        pts = self._pts()
        w, sw = self._weights(freq)
        if sw < 1e-6:
            return 0.0
        return float(sum(wi * s for wi, (_f, _a, s) in zip(w, pts)) / sw)

    def confidence(self, freq):
        """0…1 — how well-sampled this frequency is (nearest-bump strength)."""
        pts = self._pts()
        if not pts:
            return 0.0
        return float(max(np.exp(-((freq - f) / self.bw) ** 2) for (f, _a, _s) in pts))

    def suggest_next(self, avoid=None, explore=0.6, known_conf=0.8):
        """Acquisition: pick the frequency maximising predicted score plus an
        exploration bonus where the model is unsure. Frequencies already well
        measured (confidence ≥ known_conf) are skipped — re-testing a known point
        wastes a measurement — which forces the loop to cover the whole band and
        find every resonance, not camp on the first. Empty model → sweep."""
        lo, hi = self.band
        cands = (np.asarray(self.grid.targets(lo, hi), dtype=float)
                 if getattr(self, "grid", None) else np.linspace(lo, hi, 96))
        if cands.size == 0:
            cands = np.linspace(lo, hi, 96)
        if not self.samples:
            return float(cands[len(cands) // 3])
        best_f, best_a = None, -1e9
        for f in cands:
            if avoid is not None and abs(f - avoid) < self.bw * 0.5:
                continue
            conf = self.confidence(f)
            if conf >= known_conf:
                continue
            acq = self.predict_score(f) + explore * (1.0 - conf)
            if acq > best_a:
                best_a, best_f = acq, float(f)
        if best_f is None:               # whole band learned → probe the weakest spot
            best_f = float(min(cands, key=lambda f: self.confidence(f)))
        return best_f

    def ranking(self, n=8):
        return sorted(self._pts(), key=lambda p: -p[2])[:n]

    # ── persistence ──
    def load(self):
        try:
            import json
            with open(self.path) as fh:
                d = json.load(fh)
            self.samples = {int(k): tuple(v) for k, v in d.get("samples", {}).items()}
            self.band = tuple(d.get("band", self.band))
            self.bw = d.get("bandwidth", self.bw)
            print(f"[RigProfile] loaded {len(self.samples)} measured "
                  f"frequencies from {self.path}")
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[RigProfile] load failed ({e})")

    def save(self):
        try:
            import json
            with open(self.path, "w") as fh:
                json.dump({"band": list(self.band), "bandwidth": self.bw,
                           "samples": {str(k): list(v)
                                       for k, v in self.samples.items()}}, fh)
        except Exception as e:
            print(f"[RigProfile] save failed ({e})")


# ──────────────────────────────────────────────────────────────────────────────
#  Resonance explorer — the active-learning loop over the dish
# ──────────────────────────────────────────────────────────────────────────────
#
# Predict, test, refine. Picks a frequency (exploit high score / explore the
# unknown), seeds the amplitude finder near the model's predicted resonant amp so
# it locks fast, lets the finder measure the real standing wave, records it into
# the RigProfile (sharpening the model), holds it a moment,
# then moves on. Over time it maps the dish's whole resonance manifold.

class ResonanceExplorer:
    def __init__(self, profile: RigProfile, dwell_secs=6.0, explore=0.6):
        self.profile = profile
        self.dwell_secs = float(dwell_secs)
        self.explore = float(explore)
        self.phase = "SEARCH"           # SEARCH → DWELL → (next) SEARCH
        self.target_freq = None
        self._dwell_start = 0.0
        self.last_result = None         # (freq, amp, score, predicted_amp)

    def seed_freq(self, current_freq):
        """First frequency to test — reuse where we are if unmeasured, else the
        acquisition pick."""
        self.target_freq = current_freq
        return current_freq

    def amp_bracket(self, freq, controller):
        """Seed the amplitude search near the predicted resonant amp so a known
        frequency locks quickly; widen where the model is unsure."""
        conf = self.profile.confidence(freq)
        pred = self.profile.predict_amp(freq)
        if conf > 0.5:
            lo = max(0.0, pred * 0.6)
            hi = min(controller.amp_max, max(pred * 1.5, lo + 0.05))
        else:
            lo, hi = 0.0, controller.amp_max
        return lo, hi, pred, conf

    def on_locked(self, freq, amp, score):
        """Finder settled — record the measurement and start the dwell."""
        self.profile.add(freq, amp, score)
        self.last_result = (freq, amp, score, self.profile.predict_amp(freq))
        self.phase = "DWELL"
        self._dwell_start = time.time()

    def dwell_done(self):
        return self.phase == "DWELL" and \
            (time.time() - self._dwell_start) >= self.dwell_secs

    def next_target(self):
        avoid = self.target_freq
        self.target_freq = self.profile.suggest_next(avoid=avoid,
                                                     explore=self.explore)
        self.phase = "SEARCH"
        return self.target_freq


# ──────────────────────────────────────────────────────────────────────────────
#  Amplitude Search Controller
# ──────────────────────────────────────────────────────────────────────────────

class AmplitudeController:
    """
    Continuous real-time resonance finder.

    Detects the Faraday instability as a phase transition by watching
    the topology derivative. Ramps amplitude smoothly from zero.

    Phases:
      BASELINE  — sit at zero volume, measure resting topology
      RAMP      — smooth increase, watch dH0/dt for phase transition
      TRANSIT   — topology changing fast (transition in progress)
      SETTLING  — topology stabilizing at new level (lock in when stable)
    """

    BASELINE_SECS = 3.0     # seconds at zero volume
    DERIV_WINDOW = 5.0      # seconds over which to compute derivative
    SETTLE_SECS = 3.0       # seconds of stable topology = locked in
    # A substantial pattern must persist this long to lock. 2 s was too short:
    # sloshing sustains that easily, and a mode that builds slowly had not
    # finished forming, so the finder locked and backed off part-way up.
    PATTERN_HOLD_SECS = 4.0
    ONSET_MEDIAN_SECS = 0.4 # debounce window for spotting where it first formed

    def __init__(self, amp_min=0.0, amp_max=0.85, amp_rate=0.015,
                 amp_lock_min=0.06, peak_seek=False, h1_rise=42.0,
                 score_rise=3.0, score_floor=0.45,   # keep in step with --score-floor
                 life_rise=0.0, jit_max_mult=float('inf'), hold_secs=None,
                 **_kwargs):
        # How many times its resting value the stability score must reach to
        # count as "the pattern formed". The score separates rest from
        # resonance far more cleanly than the H1 count on a textured dish.
        self.score_rise = float(score_rise)
        # How much longer features must survive, and how much more they may
        # move, than they did on the silent dish. Both are RELATIVE to the
        # measured baseline rather than absolute, because "holding still" means
        # something different on foamy water than on clean water.
        self.life_rise = float(life_rise)
        self.jit_max_mult = float(jit_max_mult)
        if hold_secs is not None:
            self.PATTERN_HOLD_SECS = float(hold_secs)
        # ...and the absolute value it must reach. Guards against the resting
        # score being so near zero that any multiple of it is still noise.
        self.score_floor = float(score_floor)
        self.h1_rise_override = h1_rise  # fixed H1-rise threshold, or None=auto
        self.amp_min = amp_min
        self.amp_max = amp_max
        self.amp_rate = amp_rate
        # Never lock below this amplitude. At some frequencies (e.g. 42Hz) a
        # faint ring pattern appears at near-zero volume, but that onset edge
        # is NOT the resonant standing wave — the developed pattern needs real
        # amplitude. Without this gate the finder locks at ~0.02 every time.
        self.amp_lock_min = amp_lock_min
        # Peak-seek: instead of locking the FIRST stable pattern, sweep the
        # whole amplitude range, track the amplitude where the stability score
        # peaked, then jump back and lock there. This is what finds the BEST
        # pattern rather than riding past it to a lesser one.
        self.peak_seek = peak_seek

        self._init_state()

    def _init_state(self):
        self.current_amp = self.amp_min
        self.best_amp = self.amp_min
        self.best_score = 0.0
        self.found = False
        self.not_found = False
        self.aborted = False

        self._phase = "BASELINE"
        self._last_tick = time.time()
        self._last_print = 0.0
        self.results: list[tuple[float, float]] = []
        self._last_log = 0.0

        # Baseline
        self._baseline_start = time.time()
        self._baseline_h0 = None
        self._baseline_h1 = None
        self._baseline_life = 1e-4
        self._baseline_jit = 1e-4
        self._stable_since = None
        # H1 thresholds are calibrated from measured noise during BASELINE
        self._baseline_score = 1e-4
        self._h1_noise = 3.0
        self._h1_min_rise = 10.0
        self._h1_onset = 2.0

        # Rolling topology buffer: (timestamp, h0, h1)
        # H1 matters as much as H0 on this rig: at some frequencies the
        # transition merges peaks into rings — H0 barely moves while H1 jumps.
        self._h0_buf: list[tuple[float, float, float]] = []

        # TRANSIT/SETTLING state
        self._transit_start = None     # when transition was first detected
        self._transit_amp = None       # amp at transition start
        self._detect_amp = None        # amp when the trigger fired (pre-snapback)
        self._settle_start = None      # when topology started settling
        self._peak_deriv = 0.0         # highest dH0/dt seen during transit

        # Peak-seek state: best score seen while a pattern was present, and
        # whether we've entered the amplitude window where a pattern exists.
        self._seek_best_score = 0.0
        self._seek_best_amp = self.amp_lock_min
        self._seek_peak_time = time.time()  # when the current peak was set
        self._pattern_seen = False     # has a real pattern appeared yet?
        self._verify_start = None      # confirm the returned-to peak is stable
        self._pattern_hold_start = None  # when the current sustained pattern began
        self._onset_amp = None           # amp where the pattern FIRST appeared

    def reset(self, amp_min=None, amp_max=None, amp_rate=None):
        if amp_min is not None: self.amp_min = amp_min
        if amp_max is not None: self.amp_max = amp_max
        if amp_rate is not None: self.amp_rate = amp_rate
        self._init_state()

    def abort(self, silence=True):
        """Stop immediately. By default this also SILENCES the tone (amp 0) —
        pressing Stop should actually stop the sound, not just freeze the ramp.
        Marks the search finished (but not a real lock)."""
        was_at = self.current_amp
        self.found = True
        self.aborted = True
        if silence:
            self.current_amp = 0.0
            self.best_amp = 0.0
        else:
            self.best_amp = was_at
        print(f"\n  === SEARCH STOPPED at amp={was_at:.4f}"
              f"{' — tone off' if silence else ''} ===\n")

    @property
    def searching(self):
        """True while a search is actively running."""
        return not self.found

    def _chan_deriv(self, now, idx):
        """d/dt of buffer channel idx (1=H0, 2=H1) in features/second."""
        t_start = now - self.DERIV_WINDOW
        old_vals = [s[idx] for s in self._h0_buf if t_start <= s[0] <= t_start + 1.0]
        new_vals = [s[idx] for s in self._h0_buf if s[0] >= now - 1.0]
        if not old_vals or not new_vals:
            return 0.0
        old_mean = sum(old_vals) / len(old_vals)
        new_mean = sum(new_vals) / len(new_vals)
        return (new_mean - old_mean) / self.DERIV_WINDOW

    def _chan_std(self, secs, idx):
        now = time.time()
        vals = [s[idx] for s in self._h0_buf if s[0] >= now - secs]
        if len(vals) < 3:
            return 999.0
        mean = sum(vals) / len(vals)
        return (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5

    def _chan_median(self, secs, idx):
        now = time.time()
        vals = sorted(s[idx] for s in self._h0_buf if s[0] >= now - secs)
        if not vals:
            return None
        return vals[len(vals) // 2]

    def _h0_deriv(self, now):
        return self._chan_deriv(now, 1)

    def _h1_deriv(self, now):
        return self._chan_deriv(now, 2)

    def _h0_std(self, secs=3.0):
        return self._chan_std(secs, 1)

    def tick(self, scorer: StabilityScorer, raw_n1=None) -> float:
        """Called each frame. Returns the amplitude to use.

        raw_n1: the per-frame CubicalRipser H1 count from the visual pass —
        the rig-proven detection signal (n1 growth above the rings baseline).
        Unlike scorer.mean_h1 (GUDHI, 30-frame window at ~5fps = seconds of
        lag), it responds within a frame. Falls back to scorer.mean_h1."""
        now = time.time()
        dt = now - self._last_tick
        self._last_tick = now

        if self.found:
            return self.best_amp

        score = scorer.score
        h0 = scorer.mean_h0
        h1 = float(raw_n1) if raw_n1 is not None else scorer.mean_h1

        # Always log H0+H1 to rolling buffer (keep last 30s)
        self._h0_buf.append((now, h0, h1))
        cutoff = now - 30.0
        while self._h0_buf and self._h0_buf[0][0] < cutoff:
            self._h0_buf.pop(0)

        # ── BASELINE: sit at zero, measure resting topology ──
        if self._phase == "BASELINE":
            elapsed = now - self._baseline_start
            if now - self._last_print >= 1.0:
                print(f"  [BASELINE] {elapsed:.1f}/"
                      f"{self.BASELINE_SECS:.0f}s  "
                      f"H0={h0:.0f}  H1={h1:.0f}  score={score:.4f}")
                self._last_print = now
            if elapsed >= self.BASELINE_SECS:
                self._baseline_h0 = h0
                # Robust H1 baseline + noise from the quiet window; the raw
                # cripser count spikes on glitch frames, so median/std-capped
                med = self._chan_median(2.5, 2)
                self._baseline_h1 = med if med is not None else h1
                # Resting stability score. On a dish with textured/foamy water
                # the resting H1 count is nearly as high as the resonant one
                # (measured ~29 vs 30, a 1.03x margin), so H1 alone is a poor
                # discriminator. The score separates the same states by ~18x,
                # which makes it the far better onset signal.
                self._baseline_score = max(score, 1e-4)
                # Resting STABILITY, not just resting magnitude. Both existing
                # tests ask "is there a lot of structure?" — neither asks "is it
                # holding still?", which is the entire difference between a
                # standing wave and the surface sloshing. Below the dish's first
                # mode (roughly 20-30 Hz here) the whole surface heaves: big
                # long-persistence blobs that score well and are not a pattern.
                self._baseline_life = max(scorer.mean_lifespan, 1e-4)
                self._baseline_jit = max(scorer.mean_jitter, 1e-4)
                noise = self._chan_std(2.5, 2)
                self._h1_noise = max(3.0, min(noise if noise < 999 else 3.0, 8.0))
                # Rise threshold: if the user pinned one with --h1-rise use it
                # verbatim; otherwise derive from noise (capped so a real
                # pattern always clears it).
                if self.h1_rise_override is not None:
                    self._h1_min_rise = self.h1_rise_override
                else:
                    self._h1_min_rise = min(15.0, max(8.0, 2.5 * self._h1_noise))
                self._h1_onset = max(2.0, self._h1_min_rise / self.DERIV_WINDOW)
                self._phase = "RAMP"
                print(f"  === BASELINE: H0={h0:.0f} H1={self._baseline_h1:.0f} "
                      f"(noise ±{self._h1_noise:.1f}, need dH1>"
                      f"{self._h1_onset:.1f}/s rise>{self._h1_min_rise:.0f}) "
                      f"— starting ramp ===")
            return 0.0

        if score > self.best_score:
            self.best_score = score
            self.best_amp = self.current_amp

        # Log data for chart every ~1s
        if now - self._last_log >= 1.0:
            self.results.append((self.current_amp, score))
            self._last_log = now

        # Compute topology derivatives — both channels
        dh0 = self._chan_deriv(now, 1)
        dh1 = self._chan_deriv(now, 2)
        h0_std = self._chan_std(3.0, 1)
        h1_std = self._chan_std(3.0, 2)

        # ── RAMP: smooth increase ──
        if self._phase == "RAMP":
            # Keep amplitude STILL while confirming a held pattern (first-stable
            # mode) so the lock amplitude is where the pattern appeared, not
            # ~0.03 higher after the 2s hold. Peak-seek always keeps ramping.
            holding = (not self.peak_seek and self._pattern_hold_start is not None)
            if not holding:
                self.current_amp += self.amp_rate * dt
            pattern_present = h1 > (self._baseline_h1 or 0) + self._h1_min_rise

            # ═══ PEAK-SEEK: sweep the whole range, remember the BEST pattern ═══
            # This is what stops the finder riding past the good resonance —
            # it doesn't lock the first stable one, it finds the highest-scoring
            # amplitude across the sweep, then returns to it.
            if self.peak_seek:
                # Track the best score, but only where a real pattern exists
                # above the lock floor (ignore faint low-amp onsets).
                if pattern_present and self.current_amp >= self.amp_lock_min:
                    self._pattern_seen = True
                    if score > self._seek_best_score:
                        self._seek_best_score = score
                        self._seek_best_amp = self.current_amp
                        self._seek_peak_time = now

                if now - self._last_print >= 2.0:
                    star = " *BEST*" if (pattern_present and score >= self._seek_best_score
                                         and self.current_amp >= self.amp_lock_min) else ""
                    print(f"  [SWEEP] amp={self.current_amp:.4f}  "
                          f"H1={h1:.0f} score={score:.4f}  "
                          f"peak={self._seek_best_score:.4f}@{self._seek_best_amp:.3f}{star}")
                    self._last_print = now

                # ── Stop the sweep EARLY once we're clearly past the peak ──
                # Don't blast the dish up to amp_max: once we've seen a real
                # peak and the score has fallen well below it for a sustained
                # stretch (chaos onset), the best is behind us — return now.
                past_peak = (self._pattern_seen and self._seek_best_score > 0
                             and score < 0.6 * self._seek_best_score
                             and (now - self._seek_peak_time) > 2.0
                             and self.current_amp > self._seek_best_amp + 0.05)
                reached_top = self.current_amp >= self.amp_max

                if past_peak or reached_top:
                    if self._pattern_seen and self._seek_best_score > 0:
                        self._phase = "RETURN"
                        reason = "past peak (chaos onset)" if past_peak else "reached amp_max"
                        print(f"\n  >>> SWEEP DONE ({reason}) — best pattern at "
                              f"amp={self._seek_best_amp:.4f} "
                              f"(score={self._seek_best_score:.4f}). "
                              f"Returning to it. <<<\n")
                    else:
                        self.found = True
                        self.not_found = True
                        print(f"\n  === RESONANCE NOT FOUND (no pattern in "
                              f"amp range) ===\n")
                        return self.best_amp
                return self.current_amp

            # ═══ First-stable-pattern mode (default) ═══
            # LOCK when a substantial pattern has been SUSTAINED above baseline
            # for a short window, above the amplitude floor. The pattern does
            # NOT need to be static — a cymatic standing wave churns frame to
            # frame; requiring stillness (small dH1) meant 42Hz never locked.
            if now - self._last_print >= 1.5:
                held = (now - self._pattern_hold_start) if self._pattern_hold_start else 0
                print(f"  [RAMP] amp={self.current_amp:.4f}  "
                      f"H1={h1:.0f} (base {self._baseline_h1:.0f}+{self._h1_min_rise:.0f}) "
                      f"score={score:.4f}  held={held:.1f}s")
                self._last_print = now

            # Use the MEDIAN H1 over the last ~2s, not the instantaneous value.
            # A churning cymatic pattern dips below threshold on individual
            # frames; the median rides through the churn so the hold timer
            # doesn't reset every time a single frame drops.
            # ── ONSET: the amplitude where the pattern FIRST appeared ──
            # Confirmation is deliberately slow (a 2s median must cross, then a
            # 2s hold), but the amp keeps ramping while the median catches up —
            # so locking at confirmation time lands well above where the pattern
            # actually formed. Remember the onset from the INSTANTANEOUS H1 and
            # lock back to it.
            # A SHORT median (not the instantaneous value) — noise flickers the
            # raw count either side of the threshold every few frames, which
            # would otherwise keep re-arming the onset. Still ~5x faster to
            # respond than the 2s confirmation median.
            h1_fast = self._chan_median(self.ONSET_MEDIAN_SECS, 2) or h1
            # EITHER signal can call it: the H1 count rising above the quiet
            # baseline, OR the stability score lifting off its resting value.
            # The score is usually the one that fires — it separates rest from
            # resonance by a far wider margin than the raw loop count.
            h1_hit = h1_fast > (self._baseline_h1 or 0) + self._h1_min_rise
            # A RELATIVE rise alone is not evidence: the resting score is near
            # zero, so 3x it is still near zero and ordinary noise clears it
            # (observed locking at score 0.059 on a visibly still dish, where
            # real patterns score 0.65-2.0). The score must ALSO reach a
            # substantial absolute value.
            score_hit = (score > self._baseline_score * self.score_rise
                         and score > self.score_floor)
            # ── Optional stillness gate — NEUTRAL BY DEFAULT, and here is why ──
            # It is tempting to require that a "standing" wave hold still:
            # long-lived features, little frame-to-frame movement. That is true
            # of sand on a Chladni plate. It is NOT true of Faraday waves in
            # water, which are visually structured and topologically churning at
            # the same time — measured on this rig, a textbook pattern scoring
            # 1.26 had lifespan 0.053 and jitter 11.1: SHORTER-lived and far MORE
            # mobile than the silent dish. Requiring stillness rejected every
            # real resonance. The score is the discriminator; this is kept for a
            # rig where stillness does mean something, and off otherwise.
            # Disabled means DISABLED. life_rise=1.0 still demanded "at least
            # as long-lived as the silent dish", which a water pattern fails by
            # a hair (0.053 vs 0.055) — so the gate kept rejecting real
            # resonances even at what looked like a neutral setting.
            life_ok = (self.life_rise <= 0.0
                       or scorer.mean_lifespan
                       >= self._baseline_life * self.life_rise)
            jit_ok = (not np.isfinite(self.jit_max_mult)
                      or scorer.mean_jitter
                      <= self._baseline_jit * self.jit_max_mult)
            standing = life_ok and jit_ok

            # The onset is the amplitude the finder BACKS OFF TO, so it must
            # also be a standing one — recording it on the first flicker is
            # precisely how it ended up parked below where the pattern forms.
            onset_now = ((h1_hit or score_hit) and standing
                         and self.current_amp >= self.amp_lock_min)
            if onset_now and self._onset_amp is None:
                self._onset_amp = self.current_amp
                print(f"  >>> Pattern onset at amp={self.current_amp:.4f} "
                      f"(H1={h1_fast:.0f} life={scorer.mean_lifespan:.3f} "
                      f"jit={scorer.mean_jitter:.1f}) — confirming <<<")
            elif not onset_now and self._pattern_hold_start is None:
                self._onset_amp = None      # false start, forget it

            h1_med = self._chan_median(self.PATTERN_HOLD_SECS, 2) or h1
            substantial = ((h1_med > (self._baseline_h1 or 0) + self._h1_min_rise
                            or score_hit)
                           and standing
                           and self.current_amp >= self.amp_lock_min)
            if substantial and self._stable_since is None:
                self._stable_since = now
                print(f"  >>> Pattern STANDING at amp={self.current_amp:.4f} "
                      f"(life {scorer.mean_lifespan:.3f} vs base "
                      f"{self._baseline_life:.3f}, jit {scorer.mean_jitter:.1f} "
                      f"vs base {self._baseline_jit:.1f}) <<<")
            elif not substantial:
                self._stable_since = None
            if substantial:
                if self._pattern_hold_start is None:
                    self._pattern_hold_start = now
                    print(f"  >>> Pattern present at amp={self.current_amp:.4f} "
                          f"(H1 median={h1_med:.0f}) — holding {self.PATTERN_HOLD_SECS:.0f}s "
                          f"to confirm <<<")
                # Sustained (by median) for the hold window -> lock at ONSET
                elif now - self._pattern_hold_start >= self.PATTERN_HOLD_SECS:
                    self.found = True
                    lock_at = self._onset_amp if self._onset_amp is not None \
                        else self.current_amp
                    over = self.current_amp - lock_at
                    self.best_amp = lock_at
                    self.current_amp = lock_at      # drive returns there
                    self.best_score = score
                    print(f"\n  === RESONANCE FOUND: {self.best_amp:.4f} "
                          f"(H1 median={h1_med:.0f} score={score:.4f}"
                          f"{f'; backed off {over:.4f} to the onset' if over > 1e-4 else ''}) ===\n")
                    return self.best_amp
            else:
                # Median dropped below threshold — pattern genuinely gone
                if self._pattern_hold_start is not None:
                    print(f"  >>> Pattern faded at amp={self.current_amp:.4f} "
                          f"(H1 median={h1_med:.0f}) — resetting hold <<<")
                self._pattern_hold_start = None
                self._onset_amp = None

            if self.current_amp >= self.amp_max:
                self.found = True
                self.not_found = True
                print(f"\n  === RESONANCE NOT FOUND ===\n")
                return self.best_amp

        # ── RETURN: drive back to the best amplitude found during the sweep,
        # verify the pattern re-forms there, then lock ──
        elif self._phase == "RETURN":
            target = self._seek_best_amp
            # Ease toward the target (fast but not instant — lets the dish
            # respond so we can verify the pattern actually re-forms)
            step = self.amp_rate * 4 * dt
            if self.current_amp > target + step:
                self.current_amp -= step
            elif self.current_amp < target - step:
                self.current_amp += step
            else:
                self.current_amp = target

            at_target = abs(self.current_amp - target) < 1e-3
            pattern_here = h1 > (self._baseline_h1 or 0) + self._h1_min_rise * 0.6

            if now - self._last_print >= 1.0:
                print(f"  [RETURN] amp={self.current_amp:.4f}->{target:.4f}  "
                      f"H1={h1:.0f}  pattern={'yes' if pattern_here else 'no'}")
                self._last_print = now

            if at_target:
                if self._verify_start is None:
                    self._verify_start = now
                # Hold at the target for a short verify window, then lock —
                # regardless of whether the pattern looks identical (the score
                # we measured on the way up was real; hysteresis may make the
                # return look slightly different, but this IS the best amp).
                if now - self._verify_start >= min(self.SETTLE_SECS, 2.0):
                    self.found = True
                    self.best_amp = self.current_amp
                    self.best_score = self._seek_best_score
                    print(f"\n  === RESONANCE FOUND (peak): {self.best_amp:.4f} "
                          f"(H1={h1:.0f} score={self._seek_best_score:.4f}) ===\n")
                    return self.best_amp

        # ── TRANSIT: topology changing rapidly, HOLD amplitude ──
        elif self._phase == "TRANSIT":
            # Don't ramp — hold at the amplitude where transition started

            if max(dh0, dh1) > self._peak_deriv:
                self._peak_deriv = max(dh0, dh1)

            if now - self._last_print >= 1.0:
                print(f"  [TRANSIT] amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} dH0={dh0:+.1f}/s  "
                      f"H1={h1:.0f} dH1={dh1:+.1f}/s  "
                      f"std={h0_std:.1f}/{h1_std:.1f}")
                self._last_print = now

            # Transition ending: both derivatives dropping, topology stabilizing
            # (H1 stability thresholds scale with its measured noise)
            if dh0 < 1.0 and dh1 < max(1.0, self._h1_onset * 0.5) \
                    and h0_std < 3.0 and h1_std < max(3.0, 1.5 * self._h1_noise):
                self._phase = "SETTLING"
                self._settle_start = now
                print(f"  >>> TOPOLOGY STABILIZING at "
                      f"amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} H1={h1:.0f} <<<")

            # Safety: if we've been in transit too long, something's wrong
            elif self._transit_start is not None and now - self._transit_start > 30.0:
                self._phase = "RAMP"
                print(f"  >>> TRANSIT TIMEOUT — resuming ramp <<<")

        # ── SETTLING: topology stable at new level — confirm and lock in ──
        elif self._phase == "SETTLING":
            # Stop ramping — hold amplitude
            if now - self._last_print >= 1.0:
                elapsed = now - self._settle_start
                print(f"  [SETTLING] {elapsed:.1f}/"
                      f"{self.SETTLE_SECS:.1f}s  "
                      f"amp={self.current_amp:.4f}  "
                      f"H0={h0:.0f} H1={h1:.0f}  "
                      f"dH0={dh0:+.1f}/s dH1={dh1:+.1f}/s  "
                      f"std={h0_std:.1f}/{h1_std:.1f}")
                self._last_print = now

            if h0_std > 5.0 or h1_std > max(5.0, 2.5 * self._h1_noise) \
                    or dh0 > 2.0 or dh1 > self._h1_onset:
                # Topology destabilized — back to transit
                print(f"  >>> DESTABILIZED — back to transit <<<")
                self._phase = "TRANSIT"
                self._settle_start = None
            elif h1 < (self._baseline_h1 or 0) + self._h1_min_rise / 2 and \
                    h0 < (self._baseline_h0 or 0) + 5:
                # Both channels back at baseline — no pattern here. The
                # trigger was noise (or the snapback killed the pattern);
                # resume ramping from where the trigger fired instead of
                # locking at silence.
                self._phase = "RAMP"
                self._settle_start = None
                self.current_amp = min(self._detect_amp or self.current_amp,
                                       self.amp_max)
                print(f"  >>> FALSE ALARM — no pattern above baseline, "
                      f"resuming ramp from amp={self.current_amp:.4f} <<<")
            elif self.current_amp < self.amp_lock_min:
                # Pattern IS present and stable, but at too low an amplitude to
                # be the resonant standing wave (faint onset ring). Keep
                # climbing toward the developed pattern instead of locking here.
                self._phase = "RAMP"
                self._settle_start = None
                self.current_amp = max(self._detect_amp or self.current_amp,
                                       self.amp_lock_min * 0.7)
                if now - self._last_print >= 1.0:
                    print(f"  >>> Onset at amp={self.current_amp:.4f} below lock "
                          f"floor {self.amp_lock_min:.3f} — ramping to developed "
                          f"pattern <<<")
                    self._last_print = now
            elif now - self._settle_start >= self.SETTLE_SECS:
                # Stable for long enough AND above the lock floor — lock in
                self.found = True
                self.best_amp = self.current_amp
                self.best_score = score
                print(f"\n  === RESONANCE FOUND: {self.best_amp:.4f} "
                      f"(H0={h0:.0f} H1={h1:.0f}  score={score:.4f}) ===\n")
                return self.best_amp

        return self.current_amp


# ──────────────────────────────────────────────────────────────────────────────
#  Renderers
# ──────────────────────────────────────────────────────────────────────────────

def render_stability_chart(results, current_amp, current_score, best_amp,
                           best_score, found, w, h, dpi=90, not_found=False):
    """Amplitude vs stability score chart."""
    BG = "#12121E"
    fig = plt.figure(figsize=(w/dpi, h/dpi), dpi=dpi, facecolor=BG)
    ax = fig.add_subplot(111, facecolor="#1A1A2E")
    fig.subplots_adjust(left=0.14, right=0.95, top=0.88, bottom=0.15)

    if results:
        amps = [r[0] for r in results]
        scores = [r[1] for r in results]
        ax.plot(amps, scores, "o-", color="#4C9BE8", markersize=5, lw=1.5,
                label="Stability score")
        ax.axvline(best_amp, color="#50C878", ls="--", lw=1, alpha=0.8,
                   label=f"Best: {best_amp:.3f}")
        if not found:
            ax.axvline(current_amp, color="#E84C4C", ls=":", lw=1, alpha=0.8,
                       label=f"Current: {current_amp:.3f}")

    title = "NOT FOUND — increase amp range" if not_found else \
            ("RESONANCE FOUND" if found else "Searching...")
    ax.set_title(f"Amplitude vs Stability  [{title}]",
                 color="#BBBDD0", fontsize=9, pad=4)
    ax.set_xlabel("Amplitude", color="#9999BB", fontsize=8)
    ax.set_ylabel("Stability Score", color="#9999BB", fontsize=8)
    ax.tick_params(colors="#777799", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333355")
    ax.legend(fontsize=7, framealpha=0.3, labelcolor="white",
              facecolor="#222244", loc="upper left")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[:, :, :3])
    plt.close(fig)
    return img


def render_live_metrics(scorer, amp, freq, state, w, h):
    """Live topology metrics panel."""
    BG_RGB = (18, 18, 30)
    PANEL_RGB = (26, 26, 46)
    TEXT_RGB = (187, 189, 208)
    DIM_RGB = (119, 119, 153)
    GREEN = (80, 200, 120)
    BLUE = (76, 155, 232)
    RED = (232, 76, 76)

    img = Image.new("RGB", (w, h), BG_RGB)
    draw = ImageDraw.Draw(img)
    M = 6
    draw.rectangle([M, M, w-M, h-M], fill=PANEL_RGB)

    y = M + 8
    LH = 18  # line height

    draw.text((w//2, y), "Live Topology Metrics", fill=TEXT_RGB, anchor="mt")
    y += LH + 4

    draw.text((M+12, y), f"Frequency:  {freq:.1f} Hz", fill=BLUE, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Amplitude:  {amp:.3f}", fill=GREEN, anchor="lt")
    y += LH
    draw.text((M+12, y), f"State:      {state}", fill=TEXT_RGB, anchor="lt")
    y += LH + 8

    draw.line([(M+8, y), (w-M-8, y)], fill=(50, 50, 80), width=1)
    y += 8

    n0 = list(scorer.betti0_history)[-1] if scorer.betti0_history else 0
    n1 = list(scorer.betti1_history)[-1] if scorer.betti1_history else 0
    draw.text((M+12, y), f"H0 (peaks):   {n0}", fill=BLUE, anchor="lt")
    y += LH
    draw.text((M+12, y), f"H1 (rings):   {n1}", fill=RED, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Persistence:  {scorer.mean_persistence:.3f}", fill=TEXT_RGB, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Bottleneck:   {scorer.mean_bottleneck:.4f}", fill=TEXT_RGB, anchor="lt")
    y += LH
    draw.text((M+12, y), f"Betti var:    {scorer.betti_variance:.3f}", fill=TEXT_RGB, anchor="lt")
    y += LH + 8

    draw.line([(M+8, y), (w-M-8, y)], fill=(50, 50, 80), width=1)
    y += 8

    score = scorer.score
    # Color the score by value
    sc = min(score / max(0.5, score + 0.1), 1.0)
    sr = int(232 * (1 - sc) + 80 * sc)
    sg = int(76 * (1 - sc) + 200 * sc)
    sb = int(76 * (1 - sc) + 120 * sc)
    draw.text((M+12, y), f"STABILITY SCORE: {score:.4f}", fill=(sr, sg, sb), anchor="lt")
    y += LH

    # Bottleneck sparkline
    y += 8
    draw.text((M+12, y), "Bottleneck trend:", fill=DIM_RGB, anchor="lt")
    y += LH
    bn_data = list(scorer.bottleneck_history)
    if len(bn_data) > 2:
        bn_max = max(max(bn_data), 0.001)
        spark_left = M + 12
        spark_right = w - M - 12
        spark_w = spark_right - spark_left
        spark_h = 30
        prev = None
        for i, val in enumerate(bn_data):
            px = spark_left + int(i / max(len(bn_data)-1, 1) * spark_w)
            py = y + spark_h - int(val / bn_max * spark_h)
            if prev:
                draw.line([prev, (px, py)], fill=GREEN, width=1)
            prev = (px, py)

    return img


def render_barcodes(stats, w, h):
    """Persistence barcodes panel -- H0 blue, H1 red."""
    BG_RGB    = (18,  18,  30)
    PANEL_RGB = (26,  26,  46)
    H0_RGB    = (76,  155, 232)
    H1_RGB    = (232, 76,  76)
    TEXT_RGB  = (187, 189, 208)
    DIM_RGB   = (119, 119, 153)

    img  = Image.new("RGB", (w, h), BG_RGB)
    draw = ImageDraw.Draw(img)
    M    = 6
    draw.rectangle([M, M, w-M, h-M], fill=PANEL_RGB)

    TITLE_H = 22; FOOT_H = 18
    LEFT = 28; RIGHT = w - M - 4
    TOP = M + TITLE_H; BOT = h - M - FOOT_H
    plot_w = RIGHT - LEFT; plot_h = BOT - TOP

    draw.text((w//2, M+4), "Persistence Barcodes", fill=TEXT_RGB, anchor="mt")
    draw.text((w//2, h-M-14), "Filtration value", fill=DIM_RGB, anchor="mt")

    for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xp = LEFT + int(v * plot_w)
        draw.line([(xp, BOT), (xp, BOT+3)], fill=DIM_RGB, width=1)
        draw.text((xp, BOT+4), f"{v:.2f}", fill=DIM_RGB, anchor="mt")

    h0 = stats.get("h0", np.empty((0, 5)))
    h1 = stats.get("h1", np.empty((0, 5)))
    n0, n1 = stats.get("n0", 0), stats.get("n1", 0)

    # Build sorted bar lists: (birth, death, alpha)
    def _bars(pairs, rgb):
        if len(pairs) == 0:
            return []
        lt = pairs[:, 2] - pairs[:, 1]
        mx = max(float(lt.max()), 1e-9)
        items = [(float(pairs[i, 1]), float(pairs[i, 2]),
                  0.35 + 0.65 * lt[i] / mx) for i in range(len(pairs))]
        items.sort(key=lambda x: -(x[1] - x[0]))
        return [(b, d, a, rgb) for b, d, a in items]

    all_bars = _bars(h0, H0_RGB) + _bars(h1, H1_RGB)
    n_total = max(len(all_bars), 1)
    bar_h = max(3, min(14, plot_h // n_total - 2))
    gap = max(1, (plot_h - n_total * bar_h) // (n_total + 1))

    y = TOP + gap
    h0_label_y = None; h1_label_y = None

    for birth, death, alpha, col in all_bars:
        x0 = LEFT + int(np.clip(birth, 0, 1) * plot_w)
        x1 = LEFT + int(np.clip(death, 0, 1) * plot_w)
        x1 = max(x1, x0 + 2)
        a = float(np.clip(alpha, 0, 1))
        rc = int(PANEL_RGB[0] + (col[0] - PANEL_RGB[0]) * a)
        gc = int(PANEL_RGB[1] + (col[1] - PANEL_RGB[1]) * a)
        bc = int(PANEL_RGB[2] + (col[2] - PANEL_RGB[2]) * a)
        draw.rectangle([x0, y, x1, y + bar_h], fill=(rc, gc, bc))
        if col == H0_RGB and h0_label_y is None: h0_label_y = y + bar_h // 2
        if col == H1_RGB and h1_label_y is None: h1_label_y = y + bar_h // 2
        y += bar_h + gap

    if h0_label_y: draw.text((M+2, h0_label_y), "H0", fill=H0_RGB, anchor="lm")
    if h1_label_y: draw.text((M+2, h1_label_y), "H1", fill=H1_RGB, anchor="lm")

    # Legend
    lx = RIGHT - 4
    draw.rectangle([lx-60, TOP+2, lx, TOP+14], fill=(34, 34, 60))
    draw.rectangle([lx-58, TOP+4, lx-44, TOP+12], fill=H0_RGB)
    draw.text((lx-42, TOP+8), f"H0 n={n0}", fill=TEXT_RGB, anchor="lm")
    draw.rectangle([lx-60, TOP+16, lx, TOP+28], fill=(34, 34, 60))
    draw.rectangle([lx-58, TOP+18, lx-44, TOP+26], fill=H1_RGB)
    draw.text((lx-42, TOP+22), f"H1 n={n1}", fill=TEXT_RGB, anchor="lm")

    return img


# ─── Smoothed barcode — port of index.html's easeBarTracks + drawBarcode ───
# Bars are matched frame-to-frame (per dimension, by persistence rank) and
# eased toward new endpoints; appearing/vanishing bars fade instead of
# popping. Ranks are stamped on the top bars (same numbering as index).
BAR_EASE = 0.25

# How many top-ranked features get a number. Shared by the barcode panel and the
# numbered nodes on the inferno mask so the two panels use the same labels.
_BAR_LABEL_MAX = 12


class BarcodeSmooth:
    def __init__(self):
        self.min_val = None
        self.max_val = None
        self.tracks = []

    def update(self, pairs):
        """pairs: list of (dim, birth, death). Returns eased tracks."""
        mn = min((p[1] for p in pairs), default=None)
        mx = max((p[2] for p in pairs), default=None)
        if mn is None:
            mn = self.min_val if self.min_val is not None else 0.0
            mx = self.max_val if self.max_val is not None else 1.0
        if self.min_val is None:
            self.min_val, self.max_val = mn, mx
        self.min_val += (mn - self.min_val) * BAR_EASE
        self.max_val += (mx - self.max_val) * BAR_EASE

        nxt = []
        for dim in (0, 1):
            targets = sorted((p for p in pairs if p[0] == dim),
                             key=lambda p: -(p[2] - p[1]))
            prev = sorted((t for t in self.tracks if t["dim"] == dim),
                          key=lambda t: -(t["death"] - t["birth"]))
            n = max(len(targets), len(prev))
            for i in range(n):
                tgt = targets[i] if i < len(targets) else None
                tr = prev[i] if i < len(prev) else None
                if tgt and tr:
                    tr["birth"] += (tgt[1] - tr["birth"]) * BAR_EASE
                    tr["death"] += (tgt[2] - tr["death"]) * BAR_EASE
                    tr["alpha"] += (1 - tr["alpha"]) * BAR_EASE
                    tr["rank"] = i + 1
                    nxt.append(tr)
                elif tgt:
                    nxt.append({"dim": dim, "birth": tgt[1], "death": tgt[2],
                                "alpha": 0.15, "rank": i + 1})
                elif tr["alpha"] > 0.06:
                    tr["alpha"] *= 0.65
                    nxt.append(tr)
        self.tracks = nxt
        return nxt


def render_barcodes_smooth(state, stats, w, h):
    """index.html drawBarcode: eased bars on #0a0a12, blue H0 / purple H1,
    rank numbers left of the top bars.

    The rank numbers are the correspondence to the masked-topology panel: bars
    are ranked by persistence (longest-lived = 1) per dimension, and the nodes
    drawn on the inferno mask are numbered the same way — so bar 3 and node 3
    are the same topological feature, one shown as a lifetime, one in space."""
    BG = (10, 10, 18)
    H0C = (79, 195, 247)
    H1C = (171, 71, 188)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img, "RGBA")
    pad = 40

    pairs = []
    for arr in (stats.get("h0"), stats.get("h1")):
        if arr is None or len(arr) == 0:
            continue
        for i in range(len(arr)):
            pairs.append((int(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])))
    tracks = state.update(pairs)
    if not tracks:
        return img

    mn, mx = state.min_val, state.max_val
    rng_ = (mx - mn) or 1.0
    to_x = lambda v: pad + ((v - mn) / rng_) * (w - 2 * pad)

    srt = sorted(tracks, key=lambda t: -(t["death"] - t["birth"]))
    bar_h = max(2, min(6, (h - 20) // max(len(srt), 1)))
    gap = 1
    f10 = _hg_font(11)
    # Labelled bars get their own (taller) row so the digits stay legible even
    # when there are hundreds of features and the rest of the bars are hairlines.
    LABEL_ROW_H = 12

    y = 10
    for t in srt:
        labelled = (t.get("rank") and t["rank"] <= _BAR_LABEL_MAX
                    and t["alpha"] > 0.4)
        row_h = max(bar_h, LABEL_ROW_H) if labelled else bar_h
        if y + row_h > h - 10:
            break
        x1 = to_x(t["birth"])
        x2 = to_x(t["death"])
        pers = abs(t["death"] - t["birth"]) / rng_
        a = (0.3 + pers * 0.7) * t["alpha"]
        col = H0C if t["dim"] == 0 else H1C
        bh = min(bar_h if not labelled else max(bar_h, 6), row_h)
        draw.rectangle([x1, y, max(x2, x1 + 1), y + bh],
                       fill=col + (int(max(0.0, min(1.0, a)) * 255),))
        # Rank label — same numbering as the numbered nodes on the inferno mask
        if labelled:
            txt = str(t["rank"])
            tw = draw.textlength(txt, font=f10)
            draw.text((x1 - 4 - tw, y + bh / 2 - 6), txt, fill=col, font=f10)
        y += row_h + gap

    # Axis + counts
    draw.line([(pad, h - 5), (w - pad, h - 5)], fill=(68, 68, 68))
    draw.text((pad, h - 17), f"{mn:.2f}", fill=(85, 85, 85), font=f10)
    draw.text((w - pad - 26, h - 17), f"{mx:.2f}", fill=(85, 85, 85), font=f10)
    draw.text((w - pad - 90, 2), f"H0 n={stats.get('n0', 0)}", fill=H0C, font=f10)
    draw.text((w - pad - 34, 2), f"H1 n={stats.get('n1', 0)}", fill=H1C, font=f10)
    return img


# ──────────────────────────────────────────────────────────────────────────────
#  Cymatic Hypergraph — Delaunay topology as a live graph + frequency memory
#  (ported from the browser detector's CymaticsHypergraph panel)
# ──────────────────────────────────────────────────────────────────────────────

class HypergraphMemory:
    """Per-frequency accumulation of hypergraph observations.

    Every TDA frame is binned by frequency (1 Hz) and its stability score,
    hyperedge count, and holes are folded in.  Resonance locks from the
    controller are recorded as anchors.  ranking() yields the freq -> best-amp
    map the browser detector shows in its hypergraph panel.
    """

    def __init__(self, lock_file="locks.csv"):
        self.freqs = {}   # freq_bin -> {count, best_score, best_amp, sum_he, holes}
        self.locks = []   # [(freq, amp, score)] — controller lock-ins
        # Absolute path next to the script: a double-click launch has an
        # unpredictable working directory, so a bare filename can vanish.
        if not os.path.isabs(lock_file):
            lock_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), lock_file)
        self.lock_file = lock_file  # every lock is appended here as it happens

    def observe(self, freq, amp, score, del_stats, n1):
        fb = int(round(freq))
        e = self.freqs.setdefault(fb, {"count": 0, "best_score": 0.0,
                                       "best_amp": 0.0, "sum_he": 0, "holes": 0})
        e["count"] += 1
        e["sum_he"] += del_stats.get("n_triangles", 0)
        e["holes"] = max(e["holes"], n1)
        if score > e["best_score"]:
            e["best_score"] = score
            e["best_amp"] = amp

    def record_lock(self, freq, amp, score, h1=0, extra=""):
        self.locks.append((freq, amp, score))
        print(f"  [HYPERGRAPH] lock recorded: {freq:.1f}Hz @ amp={amp:.3f} "
              f"(score={score:.4f}) — {len(self.locks)} total")
        # APPEND TO DISK IMMEDIATELY. A sweep is ~40 minutes of work and it
        # used to live only in memory — closing the window threw it away.
        try:
            import datetime
            new = not os.path.exists(self.lock_file)
            with open(self.lock_file, "a") as fh:
                if new:
                    fh.write("timestamp,freq,amp,score,h1,note\n")
                fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')},"
                         f"{freq:.2f},{amp:.4f},{score:.4f},{h1:.0f},{extra}\n")
        except Exception as e:
            print(f"  [!] could not append to {self.lock_file}: {e}")

    def locked_amp(self, freq):
        """Most recent lock at (or nearest to) this frequency, else None."""
        if not self.locks:
            return None
        best = min(self.locks, key=lambda l: abs(l[0] - freq))
        return best if abs(best[0] - freq) <= 2.0 else None

    def ranking(self, n=10):
        rows = sorted(self.freqs.items(), key=lambda kv: -kv[1]["best_score"])
        return rows[:n]


_HG_FONT_CACHE = {}
# Monospace faces to try in order: Windows Consolas first (original rig), then
# common macOS/Linux ones, so the panel text renders at the right size on any
# platform instead of collapsing to PIL's tiny default bitmap font.
_HG_FONT_CANDIDATES = [
    "consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    "Menlo.ttc", "Monaco.ttf",
    "DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def _hg_font(sz=12):
    if sz in _HG_FONT_CACHE:
        return _HG_FONT_CACHE[sz]
    font = None
    for name in _HG_FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(name, sz)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(sz)   # Pillow >= 10.1 accepts a size
        except TypeError:
            font = ImageFont.load_default()
    _HG_FONT_CACHE[sz] = font
    return font


def _lerp(c0, c1, t):
    return tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))


# ─── Cymatic Geometry Viewer — faithful port of index.html's geoCanvas ───
# Same temporal tracker (matchAndSmooth), Delaunay -> Voronoi dual, translucent
# hyperedge fills, and colors/draw order as the browser panel. This is what
# makes the graph flow instead of jittering: nodes are matched frame-to-frame
# and EMA-eased toward their new positions, unmatched nodes fade out.

import colorsys

try:
    from scipy.spatial import Delaunay as _SciDelaunay
    HAVE_SCIPY_DELAUNAY = True
except ImportError:
    HAVE_SCIPY_DELAUNAY = False
    print("[!] scipy.spatial.Delaunay not available — geoCanvas panel disabled")

# CubicalRipser — index.html's actual topology engine (via server.py).
# Raw unsmoothed 96x96 PH in ~4ms gives the dense, fast-flowing graph the
# browser panel shows. The DETECTOR still uses the smoothed GUDHI pipeline;
# this feeds only the geoCanvas visual layer.
try:
    import cripser
    HAVE_CRIPSER = True
except ImportError:
    HAVE_CRIPSER = False
    print("[!] cripser not installed — geoCanvas falls back to sparse GUDHI features")

GEO_RES = 96                 # same capture resolution as index.html
GEO_MIN_PERS_RAW = 2.5 / 255.0  # server.py's min_persistence noise floor

# Constants copied from index.html
GEO_SMOOTH_FACTOR = 0.3      # EMA alpha: lower = smoother
GEO_MATCH_RADIUS = 0.12      # normalized coord match radius
GEO_FADE_LIFE = 8            # frames before unmatched node fades out
GEO_PERS_NORM = 150.0 / 255.0  # index: normP = min(pers/150, 1) on 0-255 scale
GEO_MIN_PERS_H0 = 3.0 / 255.0  # MIN_PERS_DISPLAY, rescaled to GUDHI's 0-1
GEO_MIN_PERS_H1 = 5.0 / 255.0


def parse_geo_nodes(pers, mcx, mcy, mr):
    """index.html updatePointCloud: split pairs into raw normalized H0/H1.

    Coordinates are normalized to the MASK CIRCLE's bounding square (not the
    full frame) so the dish fills the square geoCanvas exactly like index,
    where the capture itself is a centered square around the dish.
    """
    raw_h0, raw_h1 = [], []
    d = max(2.0 * mr, 1.0)
    x0 = mcx - mr
    y0 = mcy - mr

    def _norm(col, row):
        return (float(col) - x0) / d, (float(row) - y0) / d

    for row in pers:
        lt = float(row[2] - row[1])
        norm_p = min(lt / GEO_PERS_NORM, 1.0)
        nx, ny = _norm(row[4], row[3])   # col = x, row = y
        # Drop features outside the dish (mask fill can create rim artifacts)
        if not (-0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05):
            continue
        if int(row[0]) == 0:
            raw_h0.append({"nx": nx, "ny": ny, "persistence": lt, "normP": norm_p})
        else:
            if len(row) > 6:
                dnx, dny = _norm(row[6], row[5])
            else:
                dnx, dny = nx, ny
            raw_h1.append({"nx": nx, "ny": ny, "dnx": dnx, "dny": dny,
                           "persistence": lt, "normP": norm_p})
    return raw_h0, raw_h1


def compute_visual_ph(gray_full, gcx, gcy, gr):
    """index.html's frame pipeline: crop the dish square, resize to 96x96,
    circle-mask with inside-mean fill, invert (dark nodal lines -> high),
    CubicalRipser maxdim=1, noise-floor filter. Returns rows in
    [dim, b, d, row, col, drow, dcol] at GEO_RES scale, or None."""
    if not HAVE_CRIPSER:
        return None
    H, W = gray_full.shape[:2]
    x0 = int(max(gcx - gr, 0)); x1 = int(min(gcx + gr, W))
    y0 = int(max(gcy - gr, 0)); y1 = int(min(gcy + gr, H))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = gray_full[y0:y1, x0:x1]
    g = cv2.resize(crop, (GEO_RES, GEO_RES),
                   interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    c = GEO_RES / 2.0
    m = make_mask(GEO_RES, GEO_RES, int(c), int(c), int(c))
    fill = float(g[m].mean()) if m.any() else 0.5
    g[~m] = fill
    ph = cripser.computePH(1.0 - g, maxdim=1)
    rows = []
    for r in ph:
        b = float(r[1]); d = float(r[2])
        if d > 1e300:
            d = b + GEO_PERS_NORM      # essential class -> normP 1, like index
        if d - b < GEO_MIN_PERS_RAW:
            continue
        rows.append([int(r[0]), b, d,
                     float(r[3]), float(r[4]), float(r[6]), float(r[7])])
    return rows


def match_and_smooth(tracked, incoming, match_radius=GEO_MATCH_RADIUS):
    """Port of index.html matchAndSmooth — EMA position smoothing + fade."""
    used = set()
    for t in tracked:
        best_d = match_radius
        best_i = -1
        for i, n in enumerate(incoming):
            if i in used:
                continue
            d = ((t["nx"] - n["nx"]) ** 2 + (t["ny"] - n["ny"]) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            n = incoming[best_i]
            used.add(best_i)
            # High persistence = more smoothing (more stable)
            alpha = GEO_SMOOTH_FACTOR * (0.5 + 0.5 * (1 - n["normP"]))
            t["sx"] += alpha * (n["nx"] - t["sx"])
            t["sy"] += alpha * (n["ny"] - t["sy"])
            t["nx"] = n["nx"]; t["ny"] = n["ny"]
            if "dnx" in n:
                t["dsx"] = t.get("dsx", n["dnx"]) + alpha * (n["dnx"] - t.get("dsx", n["dnx"]))
                t["dsy"] = t.get("dsy", n["dny"]) + alpha * (n["dny"] - t.get("dsy", n["dny"]))
            t["persistence"] = n["persistence"]
            t["normP"] = n["normP"]
            t["life"] = GEO_FADE_LIFE
            t["age"] = t.get("age", 0) + 1
        else:
            t["life"] -= 1
    alive = [t for t in tracked if t["life"] > 0]
    for i, n in enumerate(incoming):
        if i in used:
            continue
        t = dict(n)
        t["sx"] = n["nx"]; t["sy"] = n["ny"]
        if "dnx" in n:
            t["dsx"] = n["dnx"]; t["dsy"] = n["dny"]
        t["life"] = GEO_FADE_LIFE
        t["age"] = 0
        alive.append(t)
    return alive


def geo_delaunay(h0nodes):
    """Delaunay triangulation on smoothed pixel positions (scipy backend,
    same result as index's Bowyer-Watson)."""
    if not HAVE_SCIPY_DELAUNAY or len(h0nodes) < 3:
        return [], set()
    pts = np.array([[n["px"], n["py"]] for n in h0nodes])
    try:
        tri = _SciDelaunay(pts)
    except Exception:
        return [], set()
    tris = [tuple(int(v) for v in s) for s in tri.simplices]
    edges = set()
    for (i, j, k) in tris:
        edges.add((min(i, j), max(i, j)))
        edges.add((min(j, k), max(j, k)))
        edges.add((min(i, k), max(i, k)))
    return tris, edges


def geo_voronoi_edges(h0nodes, tris, S, pad):
    """Port of voronoiFromDelaunay: circumcenters + dual edges, clipped."""
    centers = []
    for (i, j, k) in tris:
        ax, ay = h0nodes[i]["px"], h0nodes[i]["py"]
        bx, by = h0nodes[j]["px"], h0nodes[j]["py"]
        cx, cy = h0nodes[k]["px"], h0nodes[k]["py"]
        D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(D) < 1e-10:
            centers.append(None)
            continue
        ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / D
        uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / D
        centers.append((ux, uy))
    edge_tri = {}
    for ti, (i, j, k) in enumerate(tris):
        for a, b in ((i, j), (j, k), (i, k)):
            edge_tri.setdefault((min(a, b), max(a, b)), []).append(ti)
    vor = []
    lo, hi = pad - 5, S - pad + 5
    for ts in edge_tri.values():
        if len(ts) == 2:
            c0, c1 = centers[ts[0]], centers[ts[1]]
            if c0 and c1 and lo < c0[0] < hi and lo < c0[1] < hi \
                    and lo < c1[0] < hi and lo < c1[1] < hi:
                vor.append((c0, c1))
    return vor


class GeoFlowState:
    """Port of computeEdgeRatios + matchEdgeRatios — feeds the ratio/topo
    footer readout exactly like index's geoCanvas."""

    def __init__(self):
        self.prev_ratios = None
        self.prev_positions = None
        self.ratio_smooth = 0.0
        self.topo_persist = 0.0

    def update(self, h0nodes, edges):
        lengths = {}
        arr = []
        for (ai, bi) in edges:
            dx = h0nodes[ai]["nx"] - h0nodes[bi]["nx"]
            dy = h0nodes[ai]["ny"] - h0nodes[bi]["ny"]
            L = (dx * dx + dy * dy) ** 0.5
            lengths[(ai, bi)] = L
            arr.append(L)
        arr.sort()
        median = arr[len(arr) // 2] if arr else 1.0
        ratios = {k: (v / median if median > 0 else 1.0) for k, v in lengths.items()}

        if self.prev_ratios is not None and self.prev_positions is not None:
            node_map = {}
            for ci, n in enumerate(h0nodes):
                best_d = 0.15
                best_j = -1
                for pi, p in enumerate(self.prev_positions):
                    d = ((n["nx"] - p[0]) ** 2 + (n["ny"] - p[1]) ** 2) ** 0.5
                    if d < best_d:
                        best_d = d
                        best_j = pi
                if best_j >= 0:
                    node_map[ci] = best_j
            matched = 0
            total_diff = 0.0
            preserved = 0
            for (ai, bi), r in ratios.items():
                pa, pb = node_map.get(ai), node_map.get(bi)
                if pa is None or pb is None:
                    continue
                pk = (min(pa, pb), max(pa, pb))
                if pk in self.prev_ratios:
                    preserved += 1
                    total_diff += abs(r - self.prev_ratios[pk])
                    matched += 1
            avg_diff = total_diff / matched if matched else 1.0
            self.ratio_smooth = max(0.0, 1 - avg_diff * 2)
            total_edges = max(len(ratios), len(self.prev_ratios))
            self.topo_persist = preserved / total_edges if total_edges else 0.0
        self.prev_ratios = ratios
        self.prev_positions = [(n["nx"], n["ny"]) for n in h0nodes]


def _hsla(hdeg, s_pct, l_pct, a):
    r, g, b = colorsys.hls_to_rgb((hdeg % 360) / 360.0, l_pct / 100.0, s_pct / 100.0)
    return (int(r * 255), int(g * 255), int(b * 255), int(max(0.0, min(1.0, a)) * 255))


def render_geo_canvas(tracked_h0, tracked_h1, geo_state, size,
                      geoflow=0, struct_score=0, music=None):
    """Faithful port of index.html's geoCanvas draw pass: translucent
    hyperedge fills, green Voronoi partition lines, cyan Delaunay edges,
    H0 vertices, purple H1 loop ellipses, footer readouts.

    `music`, if given, overlays where the sound is coming from: the pitch
    circle around the dish, the inscribed shape being played, and the vertices
    feeding each note. Shape: {"marks":[{nx,ny,pc,name,root}], "played":set(pc),
    "label":str, "circle":str}."""
    S = size
    pad = 10
    draw_w = S - 2 * pad
    img = Image.new("RGB", (S, S), (6, 6, 14))          # #06060e
    draw = ImageDraw.Draw(img, "RGBA")                   # alpha compositing

    h0nodes = []
    for t in tracked_h0:
        if t["persistence"] < GEO_MIN_PERS_H0:
            continue
        fade = min(t["life"] / GEO_FADE_LIFE, 1.0)
        h0nodes.append({"nx": t["sx"], "ny": t["sy"],
                        "px": pad + t["sx"] * draw_w,
                        "py": pad + t["sy"] * draw_w,
                        "normP": t["normP"], "fade": fade})
    h1nodes = []
    for t in tracked_h1:
        if t["persistence"] < GEO_MIN_PERS_H1:
            continue
        fade = min(t["life"] / GEO_FADE_LIFE, 1.0)
        h1nodes.append({"px": pad + t["sx"] * draw_w,
                        "py": pad + t["sy"] * draw_w,
                        "dpx": pad + t.get("dsx", 0.0) * draw_w,
                        "dpy": pad + t.get("dsy", 0.0) * draw_w,
                        "normP": t["normP"], "fade": fade})

    if 3 <= len(h0nodes) < 600:
        tris, edges = geo_delaunay(h0nodes)
        vor = geo_voronoi_edges(h0nodes, tris, S, pad)
        geo_state.update(h0nodes, edges)

        # Hyperedge fills — each Delaunay triangle, persistence-tinted hsla
        for (i, j, k) in tris:
            a, b, c = h0nodes[i], h0nodes[j], h0nodes[k]
            avg_p = (a["normP"] + b["normP"] + c["normP"]) / 3
            fade = min(a["fade"], b["fade"], c["fade"])
            col = _hsla(200 + avg_p * 80, 40 + avg_p * 40, 12 + avg_p * 10,
                        (0.08 + avg_p * 0.18) * fade)
            draw.polygon([(a["px"], a["py"]), (b["px"], b["py"]),
                          (c["px"], c["py"])], fill=col)

        # Voronoi cell boundaries (hyperedge partition lines)
        flow_a = 0.08 + (geoflow / 100) * 0.15
        vcol = (102, 187, 106, int(flow_a * 255))
        for (c0, c1) in vor:
            draw.line([c0, c1], fill=vcol, width=1)

        # Delaunay edges (hyperedge connections)
        for (ai, bi) in edges:
            a, b = h0nodes[ai], h0nodes[bi]
            avg_p = (a["normP"] + b["normP"]) / 2
            fade = min(a["fade"], b["fade"])
            alpha = (0.15 + avg_p * 0.45) * fade
            draw.line([(a["px"], a["py"]), (b["px"], b["py"])],
                      fill=(79, 195, 247, int(alpha * 255)),
                      width=max(1, round(0.4 + avg_p)))

        # H0 nodes (hypergraph vertices)
        for n in h0nodes:
            r = 1.5 + n["normP"] * 2.5
            alpha = (0.5 + n["normP"] * 0.5) * n["fade"]
            draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                         fill=(79, 195, 247, int(alpha * 255)))
    else:
        for n in h0nodes:
            r = 2 + n["normP"] * 3
            alpha = (0.5 + n["normP"] * 0.5) * n["fade"]
            draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                         fill=(79, 195, 247, int(alpha * 255)))

    # H1 loops — ellipse spanning creator -> destroyer, plus creator dot
    for n in h1nodes:
        mid_x = (n["px"] + n["dpx"]) / 2
        mid_y = (n["py"] + n["dpy"]) / 2
        rx = abs(n["px"] - n["dpx"]) / 2 + 3
        ry = abs(n["py"] - n["dpy"]) / 2 + 3
        a = (0.3 + n["normP"] * 0.6) * n["fade"]
        draw.ellipse([mid_x - rx, mid_y - ry, mid_x + rx, mid_y + ry],
                     outline=(171, 71, 188, int(a * 255)),
                     width=max(1, round(1 + n["normP"] * 1.5)))
    for n in h1nodes:
        r = 2 + n["normP"] * 2
        a = (0.6 + n["normP"] * 0.4) * n["fade"]
        draw.ellipse([n["px"] - r, n["py"] - r, n["px"] + r, n["py"] + r],
                     outline=(171, 71, 188, int(a * 255)), width=2)

    # ── MUSIC overlay — where the notes are coming from ──
    if music and music.get("marks"):
        played = music.get("played", set())
        ordering = music.get("circle", "fifths")
        n2p = lambda nx, ny: (pad + nx * draw_w, pad + ny * draw_w)
        ctr = n2p(0.5, 0.5)
        GOLD = (255, 213, 79)
        NOTE = (80, 200, 255)

        # Highlight the vertices whose dish-angle feeds a sounding note.
        if played:
            for n in h0nodes:
                dx, dy = n["nx"] - 0.5, n["ny"] - 0.5
                i = int(round((np.arctan2(dy, dx) % (2 * np.pi)) /
                              (2 * np.pi) * 12)) % 12
                pc = (i * 7) % 12 if ordering == "fifths" else i
                if pc in played:
                    draw.ellipse([n["px"] - 6, n["py"] - 6,
                                  n["px"] + 6, n["py"] + 6],
                                 outline=NOTE + (150,), width=1)

        # Faint 12-tick pitch ring around the dish.
        for i in range(12):
            a = i / 12.0 * 2 * np.pi
            tx, ty = n2p(0.5 + 0.46 * np.cos(a), 0.5 + 0.46 * np.sin(a))
            draw.ellipse([tx - 1.5, ty - 1.5, tx + 1.5, ty + 1.5],
                         fill=(120, 120, 150, 90))

        marks = music["marks"]
        pts = [n2p(mk["nx"], mk["ny"]) for mk in marks]
        # The inscribed shape: connect the sounding notes + translucent fill.
        if len(pts) >= 2:
            draw.line(pts + [pts[0]], fill=NOTE + (150,), width=2)
            if len(pts) >= 3:
                draw.polygon(pts, fill=NOTE + (34,))
        # Spokes from centre + a labelled dot per note (root in gold).
        f11m = _hg_font(11)
        for mk, (px, py) in zip(marks, pts):
            col = GOLD if mk.get("root") else NOTE
            draw.line([ctr, (px, py)], fill=col + (70,), width=1)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col + (235,))
            draw.text((px + 7, py - 6), mk["name"], fill=col, font=f11m)
        # Caption.
        draw.text((pad + 4, pad + 2),
                  f"♪ {music.get('label', '')}  ·  {ordering}",
                  fill=NOTE, font=_hg_font(12))

    # Footer readouts — same text/colors as index
    f13 = _hg_font(13)
    f11 = _hg_font(11)
    flow_col = (102, 187, 106) if geoflow > 60 else \
               (255, 213, 79) if geoflow > 30 else (239, 83, 80)
    draw.text((pad + 4, S - pad - 34), f"Geo Flow: {geoflow}%",
              fill=flow_col, font=f13)
    draw.text((pad + 4, S - pad - 16),
              f"ratio: {round(geo_state.ratio_smooth * 100)}%  "
              f"topo: {round(geo_state.topo_persist * 100)}%  "
              f"struct: {struct_score}%",
              fill=(136, 136, 136), font=f11)
    return img


# ──────────────────────────────────────────────────────────────────────────────
def render_freq_ranking(memory, cur_freq, w, h):
    """Per-frequency resonance ranking — colored rows + score bars like
    index.html's hgResonanceList."""
    BG    = (13, 13, 22)
    GOLD  = (255, 213, 79)
    CYAN  = (79, 195, 247)
    ORNG  = (255, 112, 67)
    GRAY  = (136, 136, 136)
    DIM   = (85, 85, 110)
    GREEN = (102, 187, 106)

    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f = _hg_font(13)
    fs = _hg_font(11)
    M = 8
    y = M

    # Lock anchors first
    for (lf, la, ls) in memory.locks[-3:]:
        draw.text((M, y), f"LOCK {lf:.0f}Hz @ amp {la:.3f}  score {ls:.4f}",
                  fill=GREEN, font=f, anchor="lt")
        y += 18

    rows = memory.ranking(n=max(1, (h - y - M) // 24))
    if not rows:
        draw.text((M, y), "observing...", fill=DIM, font=f, anchor="lt")
        return img

    max_score = max(e["best_score"] for _, e in rows) or 1.0
    for i, (fb, e) in enumerate(rows):
        if y + 24 > h - M:
            break
        medal = "*" if i == 0 else ("o" if i < 3 else "-")
        medal_col = GOLD if i == 0 else (CYAN if i < 3 else DIM)
        cur = (fb == int(round(cur_freq)))

        # Colored segments: medal | freq | amp | score | counts
        x = M
        draw.text((x, y), medal, fill=medal_col, font=f, anchor="lt")
        x += draw.textlength(medal + " ", font=f)
        seg = f"{fb}Hz"
        draw.text((x, y), seg, fill=CYAN if not cur else GOLD, font=f, anchor="lt")
        x += draw.textlength(seg + " ", font=f)
        seg = f"@ {e['best_amp']:.3f}"
        draw.text((x, y), seg, fill=ORNG, font=f, anchor="lt")
        x += draw.textlength(seg + " ", font=f)
        seg = f"score {e['best_score']:.3f}"
        draw.text((x, y), seg, fill=GRAY, font=f, anchor="lt")
        x += draw.textlength(seg + " ", font=f)
        avg_he = e["sum_he"] / max(e["count"], 1)
        draw.text((x, y), f"HE~{avg_he:.0f} holes {e['holes']} ({e['count']}x)",
                  fill=DIM, font=fs, anchor="lt")

        # Score bar with gradient tint like index
        bar_col = GREEN if i == 0 else (GOLD if i < 3 else ORNG)
        bw = int((w - 2 * M) * (e["best_score"] / max_score))
        draw.rectangle([M, y + 16, M + max(bw, 2), y + 18], fill=_lerp(BG, bar_col, 0.75))
        y += 24
    return img


# ──────────────────────────────────────────────────────────────────────────────
#  Camera picker (reused)
# ──────────────────────────────────────────────────────────────────────────────

def pick_camera():
    import platform
    backends = [(getattr(cv2, "CAP_MSMF", 0), "MSMF"), (0, "auto")] \
        if platform.system() == "Windows" else [(0, "auto")]

    root = tk.Tk()
    root.title("cymAGIc Resonance Finder")
    root.configure(bg="#12121E")
    root.resizable(False, False)

    tk.Label(root, text="cymAGIc Resonance Finder",
             bg="#12121E", fg="#4C9BE8",
             font=("Segoe UI", 12, "bold"), pady=8).pack()
    status = tk.StringVar(value="Scanning...")
    tk.Label(root, textvariable=status, bg="#12121E", fg="#7788AA",
             font=("Consolas", 8), pady=2).pack()

    lb = tk.Listbox(root, bg="#1A1A2E", fg="#BBBDD0",
                    selectbackground="#4C9BE8", selectforeground="white",
                    font=("Consolas", 9), width=50, height=6, bd=0)
    lb.pack(padx=24, pady=4)

    chosen = [(0, 0)]; found = []

    def on_start():
        sel = lb.curselection()
        if sel: chosen[0] = found[sel[0]]
        root.quit()

    btn = tk.Button(root, text="Start", command=on_start,
                    bg="#D6E4F7", fg="#12305C", highlightbackground="#12121E",
                    font=("Segoe UI", 10, "bold"),
                    relief="flat", padx=24, pady=7, bd=0, state="disabled")
    btn.pack(pady=12)

    def scan():
        for i in range(10):
            status.set(f"Scanning camera {i}...")
            root.update()
            for bid, bname in backends:
                try:
                    cap = cv2.VideoCapture(i, bid) if bid else cv2.VideoCapture(i)
                except Exception: continue
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    lb.insert(tk.END, f"  Camera {i}  {w}x{h}  [{bname}]")
                    found.append((i, bid)); cap.release(); break
                cap.release()
        if found:
            lb.selection_set(0); btn.configure(state="normal")
            status.set(f"Found {len(found)} camera(s)")
        else:
            status.set("No cameras -- defaulting to 0")
            root.after(1800, root.quit)

    root.after(120, scan)
    root.mainloop()
    try: root.destroy()
    except: pass
    return chosen[0] if found else (0, 0)


# ──────────────────────────────────────────────────────────────────────────────
#  Display
# ──────────────────────────────────────────────────────────────────────────────

class Display:
    def __init__(self, pw, ph, init_cx, init_cy, init_r, init_freq=120.0,
                 on_freq_change=None):
        self.pw = pw; self.ph = ph
        self.cx = init_cx; self.cy = init_cy; self.radius = init_r
        self._drag = False; self._off = (0, 0)
        self._on_freq_change = on_freq_change

        self.root = tk.Tk()
        self.root.title("cymAGIc Resonance Finder  |  drag=move  scroll=resize")
        self.root.configure(bg="#12121E")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._alive = True

        # --- Row 0: Frequency controls ---
        ctrl = tk.Frame(self.root, bg="#12121E", pady=4)
        ctrl.grid(row=0, column=0, columnspan=3, sticky="ew")
        tk.Label(ctrl, text="Frequency:", bg="#12121E", fg="#4C9BE8",
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(12, 4))
        self._freq_var = tk.StringVar(value=f"{init_freq:.1f}")
        self._freq_entry = tk.Entry(ctrl, textvariable=self._freq_var,
                                     bg="#1A1A2E", fg="#BBBDD0",
                                     insertbackground="#4C9BE8",
                                     font=("Consolas", 11), width=8, bd=0,
                                     relief="flat")
        self._freq_entry.pack(side="left", padx=2)
        tk.Label(ctrl, text="Hz", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 10)).pack(side="left", padx=(0, 8))
        self._find_btn = tk.Button(ctrl, text="Find Resonance",
                                    command=lambda: self._on_find(force_relock=True),
                                    bg="#D6E4F7", fg="#12305C",
                                    highlightbackground="#12121E",
                                    font=("Segoe UI", 10, "bold"),
                                    relief="flat", padx=16, pady=3, bd=0)
        self._find_btn.pack(side="left", padx=4)
        self._freq_entry.bind("<Return>", lambda e: self._on_find(force_relock=False))

        # Stop the in-progress search and silence the tone.
        self._stop_btn = tk.Button(ctrl, text="Stop", command=self._on_stop,
                                   bg="#F5D0D0", fg="#8A1414",
                                   highlightbackground="#12121E",
                                   font=("Segoe UI", 10, "bold"),
                                   relief="flat", padx=14, pady=3, bd=0)
        self._stop_btn.pack(side="left", padx=4)

        # --- Auto Scan: sweep the range, searching each frequency in turn ---
        # Purely additive: it drives the same freq-change path the user would by
        # typing a frequency and pressing Find Resonance.
        self.autoscan = False
        self._scan_restart = False
        self._scan_btn = tk.Button(ctrl, text="Auto Scan",
                                   command=self._toggle_autoscan,
                                   bg="#DED0F7", fg="#3A1A6E",
                                   highlightbackground="#12121E",
                                   font=("Segoe UI", 10, "bold"),
                                   relief="flat", padx=14, pady=3, bd=0)
        self._scan_btn.pack(side="left", padx=4)
        tk.Label(ctrl, text="range:", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(8, 2))
        self._scan_lo_var = tk.StringVar(value="20")
        tk.Entry(ctrl, textvariable=self._scan_lo_var, bg="#1A1A2E", fg="#BBBDD0",
                 insertbackground="#4C9BE8", font=("Consolas", 10), width=5,
                 bd=0, relief="flat").pack(side="left", padx=1)
        tk.Label(ctrl, text="-", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left")
        self._scan_hi_var = tk.StringVar(value="200")
        tk.Entry(ctrl, textvariable=self._scan_hi_var, bg="#1A1A2E", fg="#BBBDD0",
                 insertbackground="#4C9BE8", font=("Consolas", 10), width=5,
                 bd=0, relief="flat").pack(side="left", padx=1)
        tk.Label(ctrl, text="Hz", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(1, 6))
        sctrl = tk.Frame(self.root, bg="#12121E", pady=2)
        sctrl.grid(row=1, column=0, columnspan=3, sticky="ew")

        lbl_s = dict(bg="#12121E", fg="#8FA0C8", font=("Segoe UI", 10))
        ent_s = dict(bg="#1A1A2E", fg="#BBBDD0", insertbackground="#4C9BE8",
                     font=("Consolas", 10), width=6, bd=0, relief="flat")

        tk.Label(sctrl, text="Rate:", **lbl_s).pack(side="left", padx=(12, 2))
        self._rate_var = tk.StringVar(value="0.015")
        self._rate_entry = tk.Entry(sctrl, textvariable=self._rate_var, **ent_s)
        self._rate_entry.pack(side="left", padx=2)
        self._rate_entry.bind("<Return>", lambda e: self._apply_settings())

        tk.Label(sctrl, text="Deriv win(s):", **lbl_s).pack(side="left", padx=(8, 2))
        self._deriv_var = tk.StringVar(value="5.0")
        self._deriv_entry = tk.Entry(sctrl, textvariable=self._deriv_var, **ent_s)
        self._deriv_entry.pack(side="left", padx=2)
        self._deriv_entry.bind("<Return>", lambda e: self._apply_settings())

        tk.Label(sctrl, text="Settle(s):", **lbl_s).pack(side="left", padx=(8, 2))
        self._settle_var = tk.StringVar(value="3.0")
        self._settle_entry = tk.Entry(sctrl, textvariable=self._settle_var, **ent_s)
        self._settle_entry.pack(side="left", padx=2)
        self._settle_entry.bind("<Return>", lambda e: self._apply_settings())

        # Distinct from Settle(s), which times the SETTLING phase. This is how
        # long a pattern must persist before the lock is called — it was an
        # invisible constant, which made "Settle(s): 3.0" look like the hold
        # when it is not. Raise it for modes that take a long time to build.
        tk.Label(sctrl, text="Hold(s):", **lbl_s).pack(side="left", padx=(8, 2))
        self._hold_var = tk.StringVar(value="4.0")
        self._hold_entry = tk.Entry(sctrl, textvariable=self._hold_var, **ent_s)
        self._hold_entry.pack(side="left", padx=2)
        self._hold_entry.bind("<Return>", lambda e: self._apply_settings())

        # ── The two knobs for "it stops too high" ──
        # Lock floor: won't lock below this amplitude. H1 rise: how many extra
        # H1 loops above the quiet baseline count as "the pattern is here"
        # (lower = locks sooner / at lower amplitude). Both apply live.
        tk.Label(sctrl, text="Lock floor:", **lbl_s).pack(side="left", padx=(8, 2))
        self._lockmin_var = tk.StringVar(value="0.06")
        self._lockmin_entry = tk.Entry(sctrl, textvariable=self._lockmin_var, **ent_s)
        self._lockmin_entry.pack(side="left", padx=2)
        self._lockmin_entry.bind("<Return>", lambda e: self._apply_settings())

        tk.Label(sctrl, text="H1 rise:", **lbl_s).pack(side="left", padx=(8, 2))
        self._h1rise_var = tk.StringVar(value="42")
        self._h1rise_entry = tk.Entry(sctrl, textvariable=self._h1rise_var, **ent_s)
        self._h1rise_entry.pack(side="left", padx=2)
        self._h1rise_entry.bind("<Return>", lambda e: self._apply_settings())

        tk.Label(sctrl, text="Score rise:", **lbl_s).pack(side="left", padx=(8, 2))
        self._scorerise_var = tk.StringVar(value="3.0")
        self._scorerise_entry = tk.Entry(sctrl, textvariable=self._scorerise_var,
                                         **ent_s)
        self._scorerise_entry.pack(side="left", padx=2)
        self._scorerise_entry.bind("<Return>", lambda e: self._apply_settings())

        tk.Label(sctrl, text="min:", **lbl_s).pack(side="left", padx=(4, 2))
        self._scorefloor_var = tk.StringVar(value="0.15")
        self._scorefloor_entry = tk.Entry(sctrl, textvariable=self._scorefloor_var,
                                          **ent_s)
        self._scorefloor_entry.pack(side="left", padx=2)
        self._scorefloor_entry.bind("<Return>", lambda e: self._apply_settings())

        # --- Save locks under a custom name (e.g. one file per dish) ---
        tk.Label(sctrl, text="   Save as:", **lbl_s).pack(side="left", padx=(14, 2))
        self._savename_var = tk.StringVar(value="locks")
        tk.Entry(sctrl, textvariable=self._savename_var,
                 bg="#1A1A2E", fg="#BBBDD0", insertbackground="#4C9BE8",
                 font=("Consolas", 10), width=14, bd=0,
                 relief="flat").pack(side="left", padx=2)
        tk.Label(sctrl, text=".csv", **lbl_s).pack(side="left")
        self._save_btn = tk.Button(sctrl, text="Save Locks", command=self._on_save,
                                   bg="#CDEBD8", fg="#12401F",
                                   highlightbackground="#12121E",
                                   font=("Segoe UI", 9, "bold"),
                                   relief="flat", padx=10, pady=2, bd=0)
        self._save_btn.pack(side="left", padx=6)
        self._save_status = tk.StringVar(value="")
        tk.Label(sctrl, textvariable=self._save_status, bg="#12121E",
                 fg="#66BB6A", font=("Segoe UI", 9)).pack(side="left", padx=2)

        self._controller = None
        self._driver = None     # SineDriver, so Stop can silence immediately
        self._memory = None     # HypergraphMemory, so Save can dump its locks

        # --- Panel labels & panels: 3 columns x 2 rows so it fits on screen ---
        tk_t = dict(bg="#12121E", fg="#BBBDD0", font=("Segoe UI", 9), pady=2)
        tk.Label(self.root, text="Camera  [drag=move, scroll=resize]", **tk_t).grid(row=2, column=0)
        tk.Label(self.root, text="Masked (inferno + topology)", **tk_t).grid(row=2, column=1)
        tk.Label(self.root, text="Cymatic Hypergraph", **tk_t).grid(row=2, column=2)
        tk.Label(self.root, text="Persistence Barcodes", **tk_t).grid(row=4, column=0)
        tk.Label(self.root, text="Amplitude vs Stability", **tk_t).grid(row=4, column=1)
        tk.Label(self.root, text="Frequency Resonance Ranking", **tk_t).grid(row=4, column=2)

        self.lbl_cam = tk.Label(self.root, bg="#1A1A2E", bd=0, cursor="crosshair")
        self.lbl_mask = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_hg = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_bars = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_chart = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_rank = tk.Label(self.root, bg="#1A1A2E", bd=0)

        self.lbl_cam.grid(row=3, column=0, padx=3, pady=1)
        self.lbl_mask.grid(row=3, column=1, padx=3, pady=1)
        self.lbl_hg.grid(row=3, column=2, padx=3, pady=1)
        self.lbl_bars.grid(row=5, column=0, padx=3, pady=1)
        self.lbl_chart.grid(row=5, column=1, padx=3, pady=1)
        # Right column under the hypergraph holds the ranking (compact) with the
        # neural readout beneath it, so the window height stays on screen.
        rcol = tk.Frame(self.root, bg="#12121E")
        rcol.grid(row=5, column=2, padx=3, pady=1, sticky="n")
        self.lbl_rank.pack(in_=rcol, side="top")
        self.lbl_neural = tk.Label(rcol, bg="#0A0A12", bd=0)
        self.lbl_neural.pack(side="top", pady=(3, 0))


        self._status = tk.StringVar(value="Starting...")
        # width=1 + sticky="ew": the label fills the row but never asks for more
        # space than the panels above it, so a long status line cannot widen the
        # window. set_status() also truncates as a second line of defence.
        tk.Label(self.root, textvariable=self._status,
                 bg="#0E0E1A", fg="#8899BB", font=("Consolas", 10),
                 anchor="w", padx=6, width=1).grid(row=8, column=0, columnspan=3,
                                                   sticky="ew", pady=(2, 0))

        self._circle_overlay = None; self._circle_key = None

        ph_img = Image.new("RGB", (pw, ph), "#1A1A2E")
        for lbl in (self.lbl_cam, self.lbl_mask, self.lbl_bars, self.lbl_chart):
            self._set_img(lbl, ph_img)
        # geoCanvas panel is square, like index.html (aspect-ratio 1)
        self._set_img(self.lbl_hg, Image.new("RGB", (pw, pw), "#06060e"))
        # The right column splits the same height as the other panels: the
        # ranking as a compact strip, the neural diagram beneath it. Placeholders
        # must use those sizes or the column (and the window) grows.
        self.rank_h = 108
        from water_neurons import WaterNeurons
        self.water_neurons = WaterNeurons()
        self.lbl_neural.configure(cursor="hand2")
        self.lbl_neural.bind("<Button-1>", self.water_neurons.toggle)
        self.neural_w = pw
        self.neural_h = max(150, ph - self.rank_h - 6)
        self._set_img(self.lbl_rank, Image.new("RGB", (pw, self.rank_h), "#1A1A2E"))
        self._set_img(self.lbl_neural,
                      Image.new("RGB", (self.neural_w, self.neural_h), "#0A0A12"))

        self.lbl_cam.bind("<ButtonPress-1>", self._press)
        self.lbl_cam.bind("<B1-Motion>", self._motion)
        self.lbl_cam.bind("<ButtonRelease-1>", self._release)
        self.lbl_cam.bind("<MouseWheel>", self._scroll_win)
        self.lbl_cam.bind("<Button-4>", lambda e: self._scroll(7))
        self.lbl_cam.bind("<Button-5>", lambda e: self._scroll(-7))

    @staticmethod
    def _set_img(label, pil_img):
        ph = ImageTk.PhotoImage(pil_img)
        label.configure(image=ph); label._ph = ph

    def show_camera(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        key = (self.cx, self.cy, self.radius, h, w)
        if self._circle_key != key:
            self._circle_key = key
            ov = np.zeros((h, w, 3), dtype=np.uint8)
            cx, cy, r = self.cx, self.cy, self.radius
            for a in range(0, 360, 6):
                p1 = (int(cx + r*np.cos(np.radians(a))), int(cy + r*np.sin(np.radians(a))))
                p2 = (int(cx + r*np.cos(np.radians(a+3))), int(cy + r*np.sin(np.radians(a+3))))
                cv2.line(ov, p1, p2, (0, 230, 120), 2, cv2.LINE_AA)
            self._circle_overlay = ov
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mask = self._circle_overlay.any(axis=2)
        rgb[mask] = self._circle_overlay[mask]
        self._set_img(self.lbl_cam, Image.fromarray(rgb))

    def show_masked(self, smooth_f64, h0=None, h1=None, tda_mask=None):
        u8 = (np.clip(smooth_f64, 0, 1) * 255).astype(np.uint8)
        rgb = _INFERNO_LUT[u8]
        if tda_mask is not None and tda_mask.shape == smooth_f64.shape:
            rgb[~tda_mask] = [10, 10, 18]
        img = Image.fromarray(rgb).resize((self.pw, self.ph), Image.BILINEAR)

        has_h0 = h0 is not None and len(h0) and h0.shape[1] >= 5
        has_h1 = h1 is not None and len(h1) and h1.shape[1] >= 5
        if has_h0 or has_h1:
            draw = ImageDraw.Draw(img)
            th, tw = smooth_f64.shape
            sx, sy = self.pw / tw, self.ph / th
            font = _hg_font(13)

            def _draw_nodes(pairs, fill, outline, label_col, side=1):
                """Nodes are numbered by persistence rank — the SAME ordering
                the barcode panel labels its bars with — so node 3 here is bar 3
                there. That's the spatial<->barcode correspondence. H0 and H1
                each have their own 1..N sequence (as in the barcode), so they
                are labelled on opposite sides and in their own colour to keep a
                blue 1 and a purple 1 from colliding."""
                lt = pairs[:, 2] - pairs[:, 1]
                lt_max = max(float(lt.max()), 1e-9)
                order = np.argsort(-lt)          # longest-lived first = rank 1
                for rank, i in enumerate(order, start=1):
                    ry = int(pairs[i, 3]); cx_ = int(pairs[i, 4])
                    if tda_mask is not None:
                        if ry < 0 or ry >= tda_mask.shape[0] or \
                           cx_ < 0 or cx_ >= tda_mask.shape[1] or \
                           not tda_mask[ry, cx_]:
                            continue
                    px = cx_ * sx; py = ry * sy
                    r = max(4, int(4 + 14 * (lt[i] / lt_max)))
                    draw.ellipse([px-r, py-r, px+r, py+r], fill=fill, outline=outline)
                    # Label only the top ranks (same cutoff as the barcode), with
                    # a dark halo so the digits read over the inferno colours.
                    if rank <= _BAR_LABEL_MAX:
                        txt = str(rank)
                        tx = (px + r + 2) if side > 0 else \
                             (px - r - 2 - draw.textlength(txt, font=font))
                        draw.text((tx, py - 8), txt, font=font,
                                  fill=label_col, stroke_width=2,
                                  stroke_fill=(0, 0, 0))

            # Colours match the barcode panel exactly (H0 blue / H1 purple) so
            # the two views read as the same objects.
            if has_h0:
                _draw_nodes(h0, (79, 195, 247, 200), (200, 230, 255),
                            (79, 195, 247), side=1)
            if has_h1:
                _draw_nodes(h1, (171, 71, 188, 200), (240, 200, 255),
                            (211, 131, 228), side=-1)

        self._set_img(self.lbl_mask, img)

    def show_barcodes(self, pil_img):
        self._set_img(self.lbl_bars, pil_img)

    def show_chart(self, pil_img):
        self._set_img(self.lbl_chart, pil_img)

    def show_hypergraph(self, pil_img):
        self._set_img(self.lbl_hg, pil_img)

    def show_ranking(self, pil_img):
        self._set_img(self.lbl_rank, pil_img)

    def show_neural(self, pil_img):
        self._set_img(self.lbl_neural, pil_img)

    def set_controller(self, controller):
        """Link the controller so UI settings update it live."""
        self._controller = controller
        self._rate_var.set(f"{controller.amp_rate:.4f}")
        self._deriv_var.set(f"{controller.DERIV_WINDOW:.1f}")
        self._settle_var.set(f"{controller.SETTLE_SECS:.1f}")
        self._lockmin_var.set(f"{controller.amp_lock_min:.3f}")
        self._h1rise_var.set("auto" if controller.h1_rise_override is None
                             else f"{controller.h1_rise_override:.0f}")
        self._scorerise_var.set(f"{controller.score_rise:.1f}")
        self._scorefloor_var.set(f"{controller.score_floor:.2f}")
        self._hold_var.set(f"{controller.PATTERN_HOLD_SECS:.1f}")

    def _apply_settings(self):
        """Push UI values into the controller in real time."""
        if self._controller is None:
            return
        try:
            r = float(self._rate_var.get())
            if r > 0:
                self._controller.amp_rate = r
        except ValueError:
            pass
        try:
            d = float(self._deriv_var.get())
            if d > 0:
                self._controller.DERIV_WINDOW = d
        except ValueError:
            pass
        try:
            h = float(self._hold_var.get())
            if h > 0:
                self._controller.PATTERN_HOLD_SECS = h
        except ValueError:
            pass
        try:
            s = float(self._settle_var.get())
            if s > 0:
                self._controller.SETTLE_SECS = s
        except ValueError:
            pass
        try:
            lm = float(self._lockmin_var.get())
            if 0 <= lm <= 1:
                self._controller.amp_lock_min = lm
        except ValueError:
            pass
        # H1 rise: "auto" or blank restores noise-derived threshold; a number
        # pins it. Applied on the NEXT search (baseline recomputes min_rise).
        raw = self._h1rise_var.get().strip().lower()
        if raw in ("auto", ""):
            self._controller.h1_rise_override = None
        else:
            try:
                self._controller.h1_rise_override = float(raw)
            except ValueError:
                pass
        try:
            sr = float(self._scorerise_var.get())
            if sr > 0:
                self._controller.score_rise = sr
        except ValueError:
            pass
        try:
            sf = float(self._scorefloor_var.get())
            if sf >= 0:
                self._controller.score_floor = sf
        except ValueError:
            pass
        h1r = self._controller.h1_rise_override
        print(f"  [SETTINGS] rate={self._controller.amp_rate:.4f}  "
              f"deriv_win={self._controller.DERIV_WINDOW:.1f}s  "
              f"settle={self._controller.SETTLE_SECS:.1f}s  "
              f"lock_floor={self._controller.amp_lock_min:.3f}  "
              f"h1_rise={'auto' if h1r is None else f'{h1r:.0f}'}")

    def _on_save(self):
        """Write every lock collected this session to <name>.csv, sorted by
        frequency. Safe to press repeatedly — it rewrites the file each time,
        so you can save mid-sweep and again at the end."""
        if self._memory is None:
            self._save_status.set("NOT WIRED")
            print("  [!] SAVE FAILED: display._memory is None (app not fully started?)")
            return
        locks = sorted(self._memory.locks, key=lambda l: l[0])
        if not locks:
            self._save_status.set("0 locks yet")
            print("  [!] SAVE: no locks recorded yet — nothing to write")
            return
        name = (self._savename_var.get().strip() or "locks")
        if not name.lower().endswith(".csv"):
            name += ".csv"
        # Absolute path NEXT TO THE SCRIPT, so a double-click launch (whose
        # working directory can be anywhere) still lands somewhere findable.
        if not os.path.isabs(name):
            name = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        try:
            with open(name, "w") as fh:
                fh.write("freq,amp,score\n")
                for (f, a, s) in locks:
                    fh.write(f"{f:.2f},{a:.4f},{s:.4f}\n")
            self._save_status.set(f"saved {len(locks)}")
            print(f"\n  === SAVED {len(locks)} locks ===\n  {name}\n")
        except Exception as e:
            self._save_status.set("FAILED")
            print(f"  [!] SAVE FAILED writing {name}: {e}")

    def _on_stop(self):
        """Stop the running search and silence the tone. Also turns off Auto
        Scan so it doesn't immediately launch the next frequency."""
        if self.autoscan:
            self._toggle_autoscan()
        if self._controller is not None:
            self._controller.abort()
        # Silence the audio right now, without waiting for the next frame
        if self._driver is not None:
            self._driver.set_amp(0.0)

    def _toggle_autoscan(self):
        """Flip auto-scan. The main loop watches this flag and starts a new
        search whenever the controller finishes one."""
        self.autoscan = not self.autoscan
        if self.autoscan:
            self._scan_btn.configure(text="Stop Scan", bg="#F5D0D0", fg="#8A1414")
            lo, hi = self.scan_range
            print(f"\n  >>> AUTO SCAN ON — stepping {lo:.0f}Hz -> {hi:.0f}Hz "
                  f"sequentially <<<\n")
        else:
            self._scan_btn.configure(text="Auto Scan", bg="#DED0F7", fg="#3A1A6E")
            print("\n  >>> AUTO SCAN OFF <<<\n")

    @property
    def scan_range(self):
        """(lo, hi) Hz from the two scan entry boxes, sanity-clamped."""
        try:
            lo = float(self._scan_lo_var.get())
        except ValueError:
            lo = 20.0
        try:
            hi = float(self._scan_hi_var.get())
        except ValueError:
            hi = 200.0
        lo = max(1.0, min(lo, 20000.0))
        hi = max(lo + 1.0, min(hi, 20000.0))
        return lo, hi

    def set_freq_display(self, freq):
        """Update the frequency box (used by auto-scan)."""
        self._freq_var.set(f"{freq:.1f}")

    def _on_find(self, force_relock=False):
        self._apply_settings()
        try:
            freq = float(self._freq_var.get())
            if freq < 1.0: freq = 1.0
            if self._on_freq_change:
                # Clicking the button is an explicit request; the <Return>
                # binding is not (avoids stray keypresses restarting a lock).
                self._on_freq_change(freq, force_relock)
        except ValueError:
            pass

    # Both readouts update every frame with variable-length text. Their labels
    # are fixed-size; these caps keep the strings inside that size so nothing
    # ever gets clipped mid-word or nudges the layout.
    STATUS_CHARS = 168

    @staticmethod
    def _fit(text, n):
        return text if len(text) <= n else text[:n - 1] + "…"

    def set_status(self, text):
        self._status.set(self._fit(text, self.STATUS_CHARS))


    def tick(self):
        if not self._alive: return False
        try: self.root.update()
        except tk.TclError: self._alive = False
        return self._alive

    def _on_close(self): self._alive = False; self.root.destroy()
    def _press(self, ev):
        if np.hypot(ev.x - self.cx, ev.y - self.cy) <= self.radius:
            self._drag = True; self._off = (self.cx - ev.x, self.cy - ev.y)
    def _motion(self, ev):
        if self._drag:
            self.cx = int(ev.x + self._off[0]); self.cy = int(ev.y + self._off[1])
    def _release(self, ev): self._drag = False
    def _scroll_win(self, ev): self._scroll(7 if ev.delta > 0 else -7)
    def _scroll(self, d): self.radius = max(10, self.radius + d)

    @property
    def mask_params(self): return self.cx, self.cy, self.radius


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────


def run(args):
    cap = cv2.VideoCapture(args.cam, args.backend) if args.backend \
          else cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {args.cam}"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, first = cap.read()
    if not ret:
        print("ERROR: camera read failed"); cap.release(); sys.exit(1)
    orig_h, orig_w = first.shape[:2]

    PW = 420; PH = max(32, int(orig_h * (420 / orig_w)))
    tda_size = args.tda_size
    tda_sc = tda_size / max(orig_w, orig_h)
    tda_w = max(16, int(orig_w * tda_sc))
    tda_h = max(16, int(orig_h * tda_sc))

    init_cx = PW // 2; init_cy = PH // 2; init_r = min(PW, PH) // 2 - 4

    # Mutable state for frequency changes from UI
    state = {"freq": args.freq, "freq_changed": False, "force_relock": False}

    def on_freq_change(new_freq, force_relock=False):
        state["freq"] = new_freq
        state["freq_changed"] = True
        state["force_relock"] = force_relock

    print(f"\n{'='*58}")
    print(f"  cymAGIc Resonance Finder")
    print(f"{'='*58}")
    print(f"  Frequency : {args.freq:.1f} Hz")
    print(f"  Amp range : {args.amp_min:.3f} -> {args.amp_max:.3f}  rate={args.amp_rate:.4f}/s")
    print(f"  Lock floor: {args.amp_lock_min:.3f}  (won't lock below this)")
    print(f"  Strategy  : {'nudge (learn, find and hold)' if args.nudge else 'nudge rules (find and hold)' if args.nudge_rules else 'peak-seek (sweep for best)' if args.peak_seek else 'first stable pattern'}")
    print(f"  Camera    : {args.cam}  ({orig_w}x{orig_h})")
    print(f"  TDA       : {tda_w}x{tda_h}")
    print(f"{'='*58}\n")

    display = Display(PW, PH, init_cx, init_cy, init_r,
                      init_freq=args.freq, on_freq_change=on_freq_change,
                      )
    worker = TDAWorker(sigma=args.sigma, min_persist=args.min_persistence)
    worker.start()

    scorer = StabilityScorer(window=30)
    if args.nudge or args.nudge_rules:
        from nudge_controller import NudgeController, NeuralNudger, ResonanceMap
        map_path = args.map or os.path.expanduser(
            "~/Downloads/cymagic_resonance_map.jsonl")
        if args.nudge:
            policy_path = args.policy or os.path.expanduser(
                "~/Downloads/cymagic_nudge_policy.npz")
            controller = NeuralNudger(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path),
                policy_path=policy_path)
            print(f"  Nudge     : learning -- weights in {policy_path}")
        else:
            controller = NudgeController(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path))
            print(f"  Nudge     : hand rules, no learning")
        print(f"  Memory    : every settled answer appends to {map_path}")
    else:
        controller = AmplitudeController(
            amp_min=args.amp_min, amp_max=args.amp_max,
            amp_rate=args.amp_rate, amp_lock_min=args.amp_lock_min,
            peak_seek=args.peak_seek,
            h1_rise=(args.h1_rise if args.h1_rise > 0 else None),
            score_rise=args.score_rise, score_floor=args.score_floor,
            life_rise=args.life_rise, jit_max_mult=args.jit_max,
            hold_secs=args.hold_secs)
    display.set_controller(controller)

    def retune(new_freq):
        """Point the controller at a new frequency. The nudger keeps its
        memory across frequencies; the ramp just restarts."""
        if hasattr(controller, "set_freq"):
            controller.set_freq(new_freq)
        else:
            controller.reset()

    def settled():
        """The ramp is done when it locks; the nudger never locks, but it
        reports when it is sitting on the peak -- same meaning for the
        scan/explorer hop and for recording the lock."""
        if getattr(controller, "aborted", False):
            return False                # Stop is not a lock
        return controller.found or getattr(controller, "on_peak", False)

    # Optional amp/H1/score curve log — inspect after a run to see where the
    # pattern actually is (freq,amp,H1,baseline_H1,score,phase per line)
    amp_log = None
    if args.log_curve:
        amp_log = open(args.log_curve, "w")
        amp_log.write("freq,amp,H1,baseline_H1,score,phase\n")
        print(f"  Logging amp/H1 curve to {args.log_curve}")

    hg_mem = HypergraphMemory(lock_file=args.locks)
    display._memory = hg_mem   # so the Save Locks button can dump them
    print(f"  Locks     : auto-appending to {hg_mem.lock_file}")
    # The learned physics of the dish (freq -> resonant amp/score), persisted.
    profile_path = args.profile or os.path.expanduser("~/Downloads/cymagic_rig_profile.json")
    profile = RigProfile(profile_path, band=(args.explore_lo, args.explore_hi))
    explorer = ResonanceExplorer(profile, dwell_secs=args.explore_dwell)
    explorer.seed_freq(args.freq)
    tracked_h0 = []          # geoCanvas temporal node trackers
    tracked_h1 = []
    geo_state = GeoFlowState()
    barcode_smooth = BarcodeSmooth()
    vis_n1 = None            # raw cripser H1 count — the detection signal

    driver = SineDriver(freq=args.freq, amp=args.amp_min,
                        device=args.audio_device,
                        blocksize=args.audio_block)
    driver.start()
    display._driver = driver   # so the Stop button can silence instantly

    CHART_DT = 1.0
    t_chart = -CHART_DT
    HG_DT = 0.5
    t_hg = -HG_DT
    lock_recorded = False
    last_pers_id = None
    controller_freq = args.freq   # the freq the controller is currently searching
    scan_hold_until = 0.0         # let a lock sit visible before the next hop
    scan_next = None              # next frequency in the sequential sweep

    try:
        _prev_frame_t = time.perf_counter()
        while display.tick():
            t0 = time.perf_counter()
            dt_frame = t0 - _prev_frame_t
            _prev_frame_t = t0

            # ── Auto Scan: step sequentially through the range in --scan-step
            # increments, searching each. Drives the exact same path as typing a
            # frequency + pressing Find Resonance.
            if getattr(display, "autoscan", False):
                if settled():
                    if scan_hold_until == 0.0:
                        scan_hold_until = time.time() + args.scan_dwell
                    elif time.time() >= scan_hold_until:
                        lo, hi = display.scan_range
                        if getattr(display, "_scan_restart", False):
                            display._scan_restart = False
                            scan_next = None
                        if scan_next is None or not (lo <= scan_next <= hi):
                            nf = lo
                        else:
                            nf = scan_next
                        scan_next = nf + args.scan_step
                        if scan_next > hi:
                            scan_next = lo   # wrap for a continuous sweep
                            print(f"\n  >>> SWEEP WRAPPED — restarting at "
                                  f"{lo:.0f}Hz <<<\n")
                        nf = round(nf, 2)
                        scan_hold_until = 0.0
                        display.set_freq_display(nf)
                        state["freq"] = nf
                        state["freq_changed"] = True
                        state["force_relock"] = True
                else:
                    scan_hold_until = 0.0
            else:
                scan_next = None   # restart the sweep next time it is enabled

            # Check for frequency change from UI. Ignore a re-trigger at the
            # SAME frequency once we've locked — that's almost always a stray
            # Return keypress or a double-click, and restarting silently drops
            # the lock and rides past the resonance we already found.
            if state["freq_changed"]:
                state["freq_changed"] = False
                new_freq = state["freq"]
                same_freq = abs(new_freq - controller_freq) < 0.05
                if controller.found and same_freq and not state.get("force_relock"):
                    print(f"  >>> Ignoring re-trigger at {new_freq:.1f}Hz — already "
                          f"locked at amp={controller.best_amp:.3f}. Change the "
                          f"frequency or press Relock to search again. <<<")
                else:
                    print(f"\n  >>> New search: {new_freq:.1f} Hz <<<\n")
                    controller_freq = new_freq
                    driver.set_freq(new_freq)
                    scorer.reset()
                    retune(new_freq)
                    driver.set_amp(controller.amp_min)
                    last_pers_id = None
                    lock_recorded = False
                state["force_relock"] = False

            ret, frame = cap.read()
            if not ret: time.sleep(0.02); continue

            disp = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)

            # Mask
            cx_d, cy_d, r_d = display.mask_params
            sx = tda_w / PW; sy = tda_h / PH
            m_cx = cx_d * sx; m_cy = cy_d * sy; m_r = max(r_d * min(sx, sy), 1.0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tda_gray = cv2.resize(gray, (tda_w, tda_h), interpolation=cv2.INTER_AREA)
            tda_mask = make_mask(tda_h, tda_w, int(m_cx), int(m_cy), int(m_r))
            masked = apply_mask(tda_gray, tda_mask)
            worker.put(masked)

            # Get TDA result
            pers, stats, smooth = worker.get()
            new_tda = (id(pers) != last_pers_id)
            if new_tda:
                last_pers_id = id(pers)
                scorer.update(pers, stats)

            # Controller decides amplitude — fed the raw cripser H1 count
            # (previous frame's; 33ms stale is nothing next to GUDHI's lag)
            amp = controller.tick(scorer, vis_n1)
            driver.set_amp(amp)
            # Log the amp-vs-H1-vs-score curve so it can be inspected after a
            # run (tells us exactly where the pattern the user wants actually is)
            if amp_log is not None and controller._phase not in ("BASELINE",) \
                    and vis_n1 is not None:
                amp_log.write(f"{state['freq']:.1f},{amp:.4f},{vis_n1:.0f},"
                              f"{controller._baseline_h1 or 0:.0f},"
                              f"{scorer.score:.4f},{controller._phase}\n")
                amp_log.flush()

            # ── geoCanvas visual pass — CubicalRipser on the raw dish crop,
            # every frame at full rate (index.html's actual pipeline) ──
            if HAVE_CRIPSER:
                fxs = orig_w / PW; fys = orig_h / PH
                vis_rows = compute_visual_ph(
                    gray, cx_d * fxs, cy_d * fys,
                    max(r_d * min(fxs, fys), 8.0))
                if vis_rows is not None:
                    c = GEO_RES / 2.0
                    raw_h0, raw_h1 = parse_geo_nodes(vis_rows, c, c, c)
                    vis_n1 = float(len(raw_h1))
                    tracked_h0 = match_and_smooth(tracked_h0, raw_h0)
                    tracked_h1 = match_and_smooth(tracked_h1, raw_h1)
                    display.show_hypergraph(render_geo_canvas(
                        tracked_h0, tracked_h1, geo_state, PW, music=None))
            elif new_tda:
                # Fallback: sparse GUDHI features when cripser is missing
                raw_h0, raw_h1 = parse_geo_nodes(pers, m_cx, m_cy, m_r)
                tracked_h0 = match_and_smooth(tracked_h0, raw_h0)
                tracked_h1 = match_and_smooth(tracked_h1, raw_h1)
                display.show_hypergraph(render_geo_canvas(
                    tracked_h0, tracked_h1, geo_state, PW, music=None))

            if new_tda:
                hg_mem.observe(state["freq"], amp, scorer.score,
                               stats.get("delaunay", {}), stats.get("n1", 0))
            if settled() and not controller.not_found and not lock_recorded:
                lock_recorded = True
                hg_mem.record_lock(state["freq"], controller.best_amp,
                                   controller.best_score,
                                   h1=(vis_n1 or 0), extra=args.dish)
                # Every successful find teaches the rig profile (manual or auto).
                profile.add(state["freq"], controller.best_amp,
                            controller.best_score)

            # ── Auto-learn: the explorer drives the frequency, seeding the
            # amplitude search from the learned physics so each visit lands a
            # real standing wave, records it, then moves on (predict→test→refine).
            # Auto Scan and the learned explorer both retune on a finished
            # search, so they must not run together — the manual sweep wins.
            # Auto-learn also retunes, so it cannot run while the water is
            # composing — they would fight over the same carrier.
            if args.auto \
                    and not getattr(display, "autoscan", False):
                if explorer.phase == "SEARCH" and settled():
                    explorer.on_locked(controller_freq, controller.best_amp,
                                       controller.best_score)
                    print(f"[EXPLORE] measured {controller_freq:.0f}Hz -> "
                          f"amp {controller.best_amp:.3f} "
                          f"score {controller.best_score:.3f}  "
                          f"({len(profile.samples)} freqs mapped)")
                elif explorer.dwell_done():
                    nf = explorer.next_target()
                    lo, hi, pred, conf = explorer.amp_bracket(nf, controller)
                    controller_freq = nf
                    state["freq"] = nf
                    driver.set_freq(nf)
                    scorer.reset()
                    if hasattr(controller, "set_freq"):
                        controller.set_freq(nf)      # the map seeds the amp itself
                    else:
                        controller.reset(amp_min=lo, amp_max=hi)
                    driver.set_amp(controller.amp_min)
                    last_pers_id = None
                    lock_recorded = False
                    print(f"[EXPLORE] -> {nf:.0f}Hz  seed amp [{lo:.2f},{hi:.2f}] "
                          f"pred {pred:.3f} conf {conf:.2f}")

            # Display
            display.show_camera(disp)
            # Smoothed barcode redraws every frame so the easing animates
            # even between TDA updates (index.html behavior)
            display.show_barcodes(render_barcodes_smooth(
                barcode_smooth, stats, PW, PH))
            if new_tda:
                display.show_masked(smooth,
                                    h0=stats.get("h0"), h1=stats.get("h1"),
                                    tda_mask=tda_mask)

            now = time.perf_counter()
            display.water_neurons.update(tda_gray, m_cx, m_cy, m_r, now)
            if display.water_neurons.visible and now - display.water_neurons.rendered >= 0.1:
                display.show_neural(display.water_neurons.render(
                    display.neural_w, display.neural_h, now))
            if now - t_chart >= CHART_DT:
                display.show_chart(render_stability_chart(
                    controller.results, controller.current_amp,
                    scorer.score, controller.best_amp,
                    controller.best_score, controller.found, PW, PH,
                    not_found=controller.not_found))
                t_chart = now

            if now - t_hg >= HG_DT:
                display.show_ranking(render_freq_ranking(
                    hg_mem, state["freq"], PW, display.rank_h))
                t_hg = now

            cur_freq = state["freq"]
            if controller.not_found:
                state_str = "NOT FOUND"
            elif controller._phase == "NUDGE":
                state_str = controller.status()
            elif controller.found:
                state_str = "FOUND"
            elif controller._phase == "CONFIRM":
                elapsed = now - (controller._confirm_start or now)
                state_str = (f"CONFIRM {elapsed:.1f}/"
                             f"{controller.CONFIRM_SECS:.1f}s")
            elif controller._phase == "BASELINE":
                state_str = "BASELINE"
            elif controller._phase == "RAMP" and controller.peak_seek:
                state_str = (f"SWEEP  peak={controller._seek_best_score:.3f}"
                             f"@{controller._seek_best_amp:.3f}")
            elif controller._phase == "RETURN":
                state_str = f"RETURN -> {controller._seek_best_amp:.3f}"
            elif controller._phase == "TRANSIT":
                state_str = (f"TRANSIT dH0={controller._h0_deriv(time.time()):+.1f} "
                             f"dH1={controller._h1_deriv(time.time()):+.1f}/s")
            elif controller._phase == "SETTLING":
                elapsed = time.time() - (controller._settle_start or time.time())
                state_str = (f"SETTLING {elapsed:.1f}/"
                             f"{controller.SETTLE_SECS:.1f}s")
            else:
                state_str = (f"RAMP dH0={controller._h0_deriv(time.time()):+.1f} "
                             f"dH1={controller._h1_deriv(time.time()):+.1f}/s")
            del_r = stats.get("delaunay", {}).get("regularity", 0)
            display.set_status(
                f"{cur_freq:.0f}Hz  amp={amp:.3f}  [{state_str}]  "
                f"H0={stats.get('n0',0)}  H1={stats.get('n1',0)}  "
                f"reg={del_r:.3f}  life={scorer.mean_lifespan:.3f}  "
                f"jit={scorer.mean_jitter:.1f}  "
                f"score={scorer.score:.4f}  best={controller.best_amp:.3f}"
                )

            # Keep running so user can see the stable pattern or change freq
            spent = time.perf_counter() - t0
            remaining = (1.0 / 30.0) - spent
            if remaining > 0.001:
                time.sleep(remaining)

    except KeyboardInterrupt:
        print("\n  Interrupted.")
    finally:
        driver.stop()
        worker.stop()
        cap.release()
        if amp_log is not None:
            amp_log.close()
        try: display.root.destroy()
        except: pass

    # Print final results
    if controller.results:
        print(f"\n{'='*58}")
        print(f"  Results for {state['freq']:.1f} Hz")
        print(f"{'='*58}")
        print(f"  {'Amplitude':>10}  {'Score':>10}")
        print(f"  {'-'*10}  {'-'*10}")
        for amp_val, score_val in controller.results:
            marker = " <-- BEST" if abs(amp_val - controller.best_amp) < 0.001 else ""
            print(f"  {amp_val:>10.3f}  {score_val:>10.4f}{marker}")
        print(f"\n  Resonant amplitude: {controller.best_amp:.3f}")
        print(f"  Stability score:    {controller.best_score:.4f}")
        print(f"{'='*58}\n")

    # Hypergraph session summary
    if hg_mem.freqs:
        print(f"  Hypergraph frequency map ({len(hg_mem.freqs)} freqs observed):")
        for fb, e in hg_mem.ranking(10):
            print(f"    {fb:>5d}Hz  best {e['best_score']:.4f} @ amp {e['best_amp']:.3f}  "
                  f"({e['count']}x, holes {e['holes']})")
        for (lf, la, ls) in hg_mem.locks:
            print(f"    LOCK  {lf:.1f}Hz @ amp {la:.3f}  score {ls:.4f}")
        print()

    print("  Done.")


def main():
    p = argparse.ArgumentParser(
        description="cymAGIc Resonance Finder -- find optimal standing wave amplitude",
        formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument("--freq", type=float, default=120.0,
                   help="Drive frequency in Hz (default 120)")
    p.add_argument("--cam", type=int, default=None,
                   help="Camera index (omit for picker)")

    a = p.add_argument_group("Amplitude search")
    a.add_argument("--amp-min", type=float, default=0.0, help="Starting amplitude")
    a.add_argument("--amp-max", type=float, default=0.85, help="Max amplitude")
    a.add_argument("--amp-rate", type=float, default=0.015,
                   help="Amplitude increase per second during ramp")
    a.add_argument("--amp-lock-min", type=float, default=0.06,
                   help="Won't lock below this amplitude — skips faint onset\n"
                        "rings and holds out for the developed standing wave\n"
                        "(default 0.06; raise to hold out for louder patterns)")
    a.add_argument("--peak-seek", action="store_true",
                   help="Sweep the WHOLE amp range and lock the highest-scoring\n"
                        "pattern (overshoots the sweet spot). Default is to lock\n"
                        "the first well-developed stable pattern above the floor.")
    a.add_argument("--nudge", action="store_true",
                   help="Learner instead of the ramp: a small network decides\n"
                        "every amplitude nudge and updates its own weights from\n"
                        "what the water does -- and never stops, so the\n"
                        "resonance is held as the dish drifts. Weights persist\n"
                        "in --policy, every settled answer in --map.")
    a.add_argument("--nudge-rules", action="store_true",
                   help="The hand-written nudge controller (no learning),\n"
                        "same loop and memory. A baseline to compare against.")
    a.add_argument("--map", type=str, default=None,
                   help="Persistent resonance map (JSONL of every settled\n"
                        "answer) used by --nudge. Default\n"
                        "~/Downloads/cymagic_resonance_map.jsonl.")
    a.add_argument("--policy", type=str, default=None,
                   help="Where --nudge keeps its learned weights. Default\n"
                        "~/Downloads/cymagic_nudge_policy.npz.")
    a.add_argument("--h1-rise", type=float, default=42.0,
                   help="Fixed H1-count rise above baseline that counts as a\n"
                        "pattern (default 42, tuned on the rig). Lower = locks\n"
                        "sooner/at lower amplitude; pass a value <=0 for auto.")
    a.add_argument("--score-rise", type=float, default=3.0,
                   help="How many times its resting value the stability score\n"
                        "must reach to count as a formed pattern (default 3).\n"
                        "This usually fires before the H1 count does, since the\n"
                        "score separates rest from resonance much more widely.\n"
                        "Lower = locks earlier.")
    a.add_argument("--score-floor", type=float, default=0.45,
                   help="Absolute stability score the pattern must reach before\n"
                        "the score can call a lock (default 0.45). The relative\n"
                        "--score-rise test alone fires on noise, because the\n"
                        "resting score is near zero. THE main control: measured\n"
                        "on this rig, sloshing and noise top out around 0.22 and\n"
                        "real patterns run 0.6-1.6, with an empty gap between —\n"
                        "0.45 sits in that gap. The old 0.15 default was below\n"
                        "the noise band entirely, which is why 20-30 Hz locked\n"
                        "constantly. Every RAMP line prints the live score, so\n"
                        "watch where YOUR pattern forms and set it between.")
    a.add_argument("--scan-step", type=float, default=1.0,
                   help="Auto Scan step size in Hz — it sweeps the range\n"
                        "sequentially in these increments (default 1 Hz)")
    p.add_argument("--audio-device", type=str, default=None,
                   help="Output device for the DRIVE TONE, by index or name\n"
                        "fragment (e.g. \"AudioBox\"). Default is the system\n"
                        "default, which on a rig using Loopback is usually a\n"
                        "virtual device — that puts an extra hop and another\n"
                        "buffer between this tone and the transducer. Sending\n"
                        "straight to the interface removes both. See\n"
                        "--list-audio.")
    p.add_argument("--audio-block", type=int, default=1024,
                   help="Audio block size in frames (default 1024 = 23 ms at\n"
                        "44.1k). RAISE THIS FIRST if the tone pops: this process\n"
                        "also runs persistent homology, OpenCV and Tk, and if\n"
                        "the audio callback misses its deadline the device\n"
                        "underruns, which is heard as a pop. 2048 or 4096 buys\n"
                        "headroom at the cost of latency, which does not matter\n"
                        "for a continuous drive tone.")
    p.add_argument("--list-audio", action="store_true",
                   help="List output devices with their native sample rates "
                        "and exit.")
    a.add_argument("--life-rise", type=float, default=0.0,
                   help="Optional stillness gate, OFF by default (1.0 = no\n"
                        "constraint): how many times longer a feature must\n"
                        "survive than on the silent dish (0 = off entirely; even\n"
                        "1.0 is NOT neutral, it demands parity with the still\n"
                        "dish). Faraday waves in water\n"
                        "churn even when the pattern is textbook — a real one\n"
                        "here measured lifespan 0.053 against a still-dish 0.055\n"
                        "— so requiring stillness rejects real resonances. Use\n"
                        "--score-floor instead. Only raise this on a rig where a\n"
                        "pattern genuinely does hold still, such as a plate.")
    a.add_argument("--jit-max", type=float, default=float("inf"),
                   help="The other half of the stillness gate, also off by\n"
                        "default: how many times MORE than the silent baseline\n"
                        "the frame-to-frame movement may be. Water patterns\n"
                        "measured 11.1 against a baseline of ~4, i.e. far more\n"
                        "mobile, so any finite value here rejects them.")
    a.add_argument("--hold-secs", type=float, default=None,
                   help="Seconds a standing pattern must persist before the\n"
                        "lock is called (default 4). Raise it for modes that\n"
                        "take a long time to build, so the finder does not lock\n"
                        "part-way up and back off below the real resonance.")
    a.add_argument("--scan-dwell", type=float, default=4.0,
                   help="Seconds to hold a locked result on screen before\n"
                        "Auto Scan hops to the next frequency (default 4)")
    a.add_argument("--locks", type=str, default="locks.csv",
                   help="CSV every lock is APPENDED to as it happens, so a\n"
                        "sweep survives closing the app (default locks.csv)")
    a.add_argument("--dish", type=str, default="",
                   help="Label written into the locks CSV, e.g. big/med/small\n"
                        "or a diameter in inches — keeps dish sweeps apart")
    a.add_argument("--log-curve", type=str, default=None,
                   help="Write a CSV of amp,H1,score,phase each frame to this\n"
                        "path — use it to see exactly where the pattern is.")

    lrn = p.add_argument_group("Autonomous mapping (auto-learn)")
    lrn.add_argument("--auto", action=argparse.BooleanOptionalAction, default=False,
                     help="Autonomously map the dish: the explorer picks a\n"
                          "frequency, seeds the amplitude search from the learned\n"
                          "physics so it locks fast, records the standing wave,\n"
                          "holds it for the dwell, then moves on —\n"
                          "predict, test, refine across the whole band.")
    lrn.add_argument("--profile", type=str, default=None,
                     help="Persistent rig-profile JSON (freq->resonant amp/score).\n"
                          "Default ~/Downloads/cymagic_rig_profile.json. Improves\n"
                          "across sessions.")
    lrn.add_argument("--explore-dwell", type=float, default=6.0,
                     help="Seconds to hold each mapped resonance before\n"
                          "moving on (default 6).")
    lrn.add_argument("--explore-lo", type=float, default=28.0,
                     help="Low end of the frequency band to map (default 28 Hz).")
    lrn.add_argument("--explore-hi", type=float, default=120.0,
                     help="High end of the frequency band to map (default 120 Hz).")

    t = p.add_argument_group("TDA")
    t.add_argument("--sigma", type=float, default=4.0)
    t.add_argument("--min-persistence", type=float, default=0.001)
    t.add_argument("--tda-size", type=int, default=384)

    args = p.parse_args()

    # Before anything touches the camera — this is a diagnostic, and probing
    # for a camera first makes it fail on a machine that has none.
    if args.list_audio:
        print("Output devices (name, native rate):")
        for i, name, sr in SineDriver.list_devices():
            print(f"  [{i:2}] {name}  ({sr} Hz)")
        print("\nPass one to --audio-device by index or name fragment, e.g.\n"
              "  --audio-device \"AudioBox\"")
        return

    if args.cam is None:
        args.cam, args.backend = pick_camera()
    else:
        import platform
        args.backend = getattr(cv2, "CAP_MSMF", 0) if platform.system() == "Windows" else 0

    run(args)


if __name__ == "__main__":
    # A double-click / "Run with Python" launch has no visible console, so an
    # unhandled error was just a window vanishing with no explanation. Write the
    # traceback somewhere findable and put it on screen.
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback, datetime
        txt = traceback.format_exc()
        print(txt)
        path = os.path.expanduser("~/Downloads/cymagic_crash.log")
        try:
            with open(path, "a") as fh:
                fh.write(f"\n{'=' * 70}\n{datetime.datetime.now().isoformat()}\n"
                         f"{'=' * 70}\n{txt}\n")
        except Exception:
            path = "(could not write log)"
        try:
            import tkinter.messagebox as _mb
            _r = tk.Tk(); _r.withdraw()
            _mb.showerror("cymAGIc crashed",
                          f"{txt.strip().splitlines()[-1]}\n\n"
                          f"Full traceback appended to:\n{path}")
            _r.destroy()
        except Exception:
            pass
        raise
