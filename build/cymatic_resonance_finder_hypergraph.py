"""
cymAGIc Resonance Finder + Cymatic Hypergraph
=============================================
Drives a speaker at a fixed frequency, watches live topology from the dish
via camera + GUDHI, and tunes amplitude to find the resonant standing wave.

This build adds the Cymatic Hypergraph layer from the browser detector on top
of the working YESS finder: the Delaunay triangulation already computed for
the regularity score is rendered live (vertices = H0 peaks, hyperedges =
triangles, holes = H1), and a per-frequency memory accumulates observations
and resonance locks into a ranked freq -> best-amp map across the session.

How it works
------------
  1. Outputs a sine wave at your chosen frequency through system audio
  2. Starts at low amplitude, ramps up in small steps
  3. At each amplitude level, waits for the dish to settle
  4. Measures topology stability:
       - low bottleneck distance  = pattern isn't changing  (stable)
       - high total persistence   = strong defined features (resonant)
       - consistent Betti numbers = same # of peaks/rings   (standing wave)
  5. Tracks persistent feature strength; the learner judges motion separately
  6. When score peaks and begins to drop, backs off to the optimum
  7. Reports the resonant amplitude

Usage
-----
  python cymatic_resonance_finder.py --freq 120
  python cymatic_resonance_finder.py --freq 80 --amp-min 0.02 --amp-max 0.9
  python cymatic_resonance_finder.py --help

Dependencies
------------
  pip install gudhi opencv-python numpy scikit-image Pillow sounddevice
"""

import argparse
import os
import json
import collections
import textwrap
import itertools
import math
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

# --- MIDI ---
try:
    import mido
    # Force the rtmidi backend: it's the one that can create the macOS/Linux
    # virtual port synths subscribe to. Without this, mido may pick a backend
    # that can't, and MIDI silently does nothing.
    try:
        mido.set_backend("mido.backends.rtmidi")
    except Exception as _e:
        print(f"[!] mido rtmidi backend unavailable ({_e}); using default.")
    HAVE_MIDI = True
except ImportError:
    HAVE_MIDI = False
    print("[!] mido not found -- MIDI disabled.  pip install mido python-rtmidi")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Bit tuner: the A/B measurement that decides which two frequencies can
# hold a 1 and a 0. Kept in its own module because it is pure numpy and must
# stay testable without a camera or a dish. ---
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import bit_tuner
    import dish_word
    import dish_time
    HAVE_BIT_TUNER = True
except ImportError:
    HAVE_BIT_TUNER = False
    print("[!] bit_tuner.py / dish_word.py / dish_time.py not found -- "
          "--bit-tune, --hello, --pulse disabled")

from organisation import OrganisationObserver
import relational_motion
from threshold_sweep import ThresholdSweep
from faraday import FaradayReader
from pattern_lines import PatternLines
from symmetry import Symmetry
from modes import ModeAnalyzer
import synthesis
import live_fit
import rig_control
# Parts that can be changed while the finder runs (live.py): saving modes.py
# or kinds.py loads the new version into the running finder within a second,
# keeping what it had learned; a version that fails is put back or stopped,
# never the finder.
import modes
import kinds
import phase_view
import live

# --- Nudge controller: the finder that never stops finding. Same tick()
# interface as AmplitudeController; selected with --nudge. Pure numpy, tested
# offline against a synthetic dish in nudge_harness.py. ---
try:
    from nudge_controller import NudgeController, NeuralNudger, ResonanceMap, Codex
    from second_tone import SecondTone
    HAVE_NUDGE = True
except ImportError:
    HAVE_NUDGE = False
    print("[!] nudge_controller.py not found -- --nudge disabled")
# --- Standing tone: a whole sound file averaged into its one strongest
# frequency, so a bark or a word gets a pattern the dish can hold. ---
try:
    import standing_tone
    HAVE_STANDING_TONE = True
except ImportError:
    HAVE_STANDING_TONE = False
try:
    from slime_mold import SlimeMoldNudger
    HAVE_SLIME = True
except ImportError:
    HAVE_SLIME = False
# --- The Masked panel's Flow view: flow_view.py's own flow reader, so the
# picture here is the one the viewer shows. ---
try:
    from flow_view import FlowReader
    HAVE_FLOW_VIEW = True
except ImportError:
    HAVE_FLOW_VIEW = False
    print("[!] flow_view.py not found -- the Masked panel's Flow view disabled")


# ──────────────────────────────────────────────────────────────────────────────
#  Audio driver -- continuous sine wave with adjustable amplitude
# ──────────────────────────────────────────────────────────────────────────────

class SineDriver:
    """Outputs a continuous tone. Amplitude can be changed at any time.

    Normally one sine — the resonance finder's single carrier. It can also hold
    SEVERAL partials at once (`set_partials`), which is how a chord is played
    into the water: two resonant modes a 3:2 apart are a physical fifth, and
    their Chladni patterns superpose in the dish rather than in a mixer.
    """

    # Hard ceiling on the summed output. This drives a real amplifier and
    # transducer, so partials are scaled DOWN to fit rather than allowed to add
    # up: two carriers at their individually calibrated amplitudes would sum
    # past unity, clip, and put a square wave into the coil.
    MAX_SUM = 0.85

    # Fastest the output may CHANGE, in amplitude units per second. A change
    # used to be glided across exactly one block, however big it was: the
    # 120Hz->60Hz retune dropped the drive 0.99 -> 0.26 in 93 ms, about five
    # cycles at 60 Hz, and that is the thump through the coil. The water
    # settles over seconds, so spreading the same move over ~0.4 s is
    # physically identical and inaudible. Small moves (the learner's ±0.004
    # tastes) still land inside one block and are unaffected.
    MAX_SLEW = 2.0
    # A new carrier SHAPE (set_wave) is crossfaded in over this long: one
    # waveform swapped for another mid-cycle is a step, and a step is a click.
    WAVE_FADE = 0.25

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
        # that stays in the chord is never restarted. Amplitude is kept as a
        # target the output GLIDES toward: switching a partial off instantly
        # cuts it mid-cycle, which is a step of up to its full amplitude and
        # clicks exactly as loudly as a phase jump would. A mode that leaves the
        # chord fades over a block and is dropped once it is actually silent.
        self._partials = {}
        # Music played into the water: an EarSynth mixed in THIS callback, so
        # the carrier and the music share one limiter and one report. `music_on`
        # gates it (it fades over a block). With the carrier at zero it is off
        # too, so Stop and the silent-dish baseline really are silent. It only
        # ever gets what the carrier and partials leave free under MAX_SUM.
        # The amplitudes themselves are per note and live on the synth.
        # `music_peak` and
        # `out_peak` are what was really rendered in the last block.
        self.music = None
        self.music_on = False
        self._music_lim = 0.0
        self.music_peak = 0.0
        self.out_peak = 0.0
        # The carrier's shape: None = a sine; else (table, slope) -- one cycle
        # of waveform, peak 1, and its steepest slope per radian (a sine's is
        # 1) so the click self-check knows how fast this shape can move.
        # `_wave_want` is what was asked for, `_wave_on` what is sounding,
        # `_wave_m` how much of it: the callback fades the old shape out to
        # the sine, swaps, and fades the new one in.
        self._wave_want = self._wave_on = None
        self._wave_m = 0.0
        self._amp_cur = float(amp)
        self._slew = self.MAX_SLEW      # per-move; the pulse probe lifts it
        self.glitches = 0            # audio underruns reported by the device
        # Self-check, so "is the pop in our signal?" has an answer. A sample
        # that steps further than any sum of these sines can move in one
        # sample is a discontinuity (a click we made); a sample past +-1 is
        # clipped; the deadline margin is how early each block was ready
        # before the device played it (it shrinking over a long run is the
        # program starving the audio thread, before any underrun shows).
        self.jumps = 0
        self.clips = 0
        self._jump_worst = 0.0
        self._margin_min = None
        self._last_out = 0.0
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

    def output_index(self):
        """The device this tone really goes to, the system default resolved.
        None if that cannot be told."""
        if not HAVE_AUDIO:
            return None
        idx = self._resolve_device()
        if idx is not None:
            return idx
        try:
            return int(sd.query_devices(kind="output")["index"])
        except Exception:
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

    # The tone plays from its OWN process (audio_pump.py), fed this far ahead.
    # Made in here, a callback that waited on Python's lock while the finder
    # ran topology, OpenCV or the vision missed its deadline: CoreAudio logged
    # "Audio IO Overload ... client timeout", heard as a pop every ~10-60 s,
    # growing with the run (2026-12-07: 255 in an hour), and the underrun
    # counter here never saw one. Now the same callback runs on a feeder
    # thread, LEAD_S ahead, and a hold-up shorter than that cannot reach the
    # speaker. Every move lands LEAD_S later, which the water, settling over
    # seconds, does not notice.
    LEAD_S = 0.5
    PUMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio_pump.py")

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
        err = self._start_pump(None if idx is None else name)
        if err is None:
            print(f"[SineDriver] Started: {self.freq:.1f} Hz -> '{name}' "
                  f"@ {self.samplerate} Hz, block {self.blocksize} "
                  f"({self.blocksize / self.samplerate * 1000:.0f} ms), in its own process "
                  f"{self.LEAD_S:g} s ahead, so the finder's work cannot make it pop")
            return
        print(f"[SineDriver] own audio process unavailable ({err}); playing from this process")
        self._stream = sd.OutputStream(
            samplerate=self.samplerate, channels=1, dtype="float32",
            callback=self._callback, blocksize=self.blocksize, device=idx)
        self._stream.start()
        print(f"[SineDriver] Started: {self.freq:.1f} Hz -> '{name}' "
              f"@ {self.samplerate} Hz, block {self.blocksize} "
              f"({self.blocksize / self.samplerate * 1000:.0f} ms)")

    def _start_pump(self, name):
        """Start audio_pump.py on `name` (None = system default) and the
        feeder that keeps it LEAD_S ahead. Returns None, or why not."""
        import subprocess
        if not os.path.exists(self.PUMP):
            return f"{self.PUMP} missing"
        cmd = [sys.executable, self.PUMP, "--rate", str(self.samplerate), "--block", str(self.blocksize)]
        if name:
            cmd += ["--device", name]
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        except Exception as e:
            return str(e)
        line = b""
        t_end = time.time() + 15.0
        while time.time() < t_end:            # it imports numpy + sounddevice first
            line = p.stdout.readline()
            if line.strip() == b"ready" or not line:
                break
        if line.strip() != b"ready":
            try:
                p.kill()
            except Exception:
                pass
            return "it did not start"
        self._pump, self._pump_played, self._pump_sent = p, 0, 0
        self._pump_starved = self._pump_status = 0
        self._pump_on = True

        def listen():
            for raw in p.stdout:
                parts = raw.split()
                if len(parts) == 3:
                    try:
                        self._pump_played, starved, status = (int(x) for x in parts)
                    except ValueError:
                        continue
                    if starved > self._pump_starved:
                        self.glitches += starved - self._pump_starved
                        now = time.time()
                        if now - self._last_glitch_msg > 5.0:
                            self._last_glitch_msg = now
                            print(f"[SineDriver] the audio process ran dry ({self.glitches} total): "
                                  f"the finder fell more than {self.LEAD_S:g} s behind")
                    self._pump_starved, self._pump_status = starved, status

        def feed():
            buf = np.zeros((self.blocksize, 1), dtype=np.float32)
            ahead = int(self.LEAD_S * self.samplerate)
            primed = False
            while self._pump_on:
                lead = self._pump_sent - self._pump_played
                if primed:                      # how close the finder came to starving it
                    m = lead / self.samplerate
                    if self._margin_min is None or m < self._margin_min:
                        self._margin_min = m
                if lead >= ahead:
                    primed = True
                    time.sleep(0.01)
                    continue
                self._callback(buf, self.blocksize, None, None)
                data = memoryview(buf[:, 0].tobytes())
                try:
                    while data:                 # a pipe may take part of it
                        n = p.stdin.write(data)
                        data = data[n or 0:]
                except Exception:
                    break
                self._pump_sent += self.blocksize

        threading.Thread(target=listen, name="audio-pump-listen", daemon=True).start()
        threading.Thread(target=feed, name="audio-pump-feed", daemon=True).start()
        return None

    def stop(self):
        p = getattr(self, "_pump", None)
        if p is not None:
            self._pump_on = False
            try:
                p.stdin.close()
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
            self._pump = None
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def set_amp(self, amp, slew=None):
        """Aim the carrier at `amp`. The output walks there at `slew`
        amplitude units per second (default `MAX_SLEW`) rather than
        jumping; pass `float("inf")` when the STEP ITSELF is the point,
        as the pulse probe's transient is."""
        with self._lock:
            self.amp = float(np.clip(amp, 0.0, 1.0))
            self._slew = self.MAX_SLEW if slew is None else float(slew)

    def set_freq(self, freq):
        with self._lock:
            self.freq = float(freq)

    def set_partials(self, partials):
        """Hold a chord in the water. `partials` is [(freq, amp), ...]; the
        first is the main carrier (so the finder's own view of `freq`/`amp`
        stays meaningful), the rest sound alongside it.

        Amplitudes are the ones the finder calibrated for each mode. The
        CARRIER keeps its amplitude (the learner put it at the knee of its
        pattern, and a note added on top must not push it off); the rest
        are scaled together into whatever headroom is left under MAX_SUM
        — proportionally, so the balance between them is preserved."""
        items = [(float(f), max(0.0, float(a))) for f, a in partials
                 if f and f > 0]
        with self._lock:
            if not items:
                for st in self._partials.values():
                    st[0] = 0.0            # fade out, do not cut
                self.amp = 0.0
                return
            self.freq, self.amp = items[0][0], min(self.MAX_SUM, items[0][1])
            rest = sum(a for _, a in items[1:])
            room = max(0.0, self.MAX_SUM - self.amp)
            scale = min(1.0, room / rest) if rest > 0 else 0.0
            wanted = {f: a * scale for f, a in items[1:]}
            for f, st in self._partials.items():
                st[0] = wanted.pop(f, 0.0)   # departing modes fade to zero
            for f, a in wanted.items():
                self._partials[f] = [a, 0.0, 0.0]   # new ones fade in from zero
            # Reclaim anything already silent. The callback does this too, but
            # it is the only thing that does — and with no audio device there IS
            # no callback, so without this the dict grows without bound every
            # time the chord changes.
            for f in [f for f, st in self._partials.items()
                      if st[0] <= 1e-6 and st[2] <= 1e-6]:
                self._partials.pop(f, None)

    def set_wave(self, table):
        """Give the CARRIER a shape: `table` is one cycle (peak 1, no DC),
        looped at the carrier's frequency in place of the sine; None goes
        back to the sine. Amplitude and frequency stay the learner's -- only
        the shape of each cycle changes, crossfaded over WAVE_FADE. Calling
        it again with the same array is free, so it can be held per frame."""
        with self._lock:
            cur = self._wave_want[0] if self._wave_want else None
            if table is cur:
                return
            if table is None:
                self._wave_want = None
                return
            t = np.asarray(table, dtype=np.float64)
            slope = float(np.abs(np.diff(np.append(t, t[0]))).max()
                          * len(t) / (2 * np.pi))
            self._wave_want = (t, max(1.0, slope))

    def set_note(self, freq, amp):
        """One extra tone beside the carrier, for the dial: `freq` at `amp`
        (already inside the headroom -- the dial computes that from
        MAX_SUM), replacing any other extra tone; `freq` None removes it.
        The carrier's own frequency and amplitude are not touched, which
        is the whole point: the standing wave stays where the learner put
        it and the note is the only thing that changes."""
        with self._lock:
            if freq is None or freq <= 0 or amp <= 1e-6:
                for st in self._partials.values():
                    st[0] = 0.0            # fade out, do not cut
                return
            f = float(freq)
            a = max(0.0, min(float(amp), max(0.0, self.MAX_SUM - self.amp)))
            for g, st in self._partials.items():
                if abs(g - f) > 1e-6:
                    st[0] = 0.0
            if f in self._partials:
                self._partials[f][0] = a
            else:
                self._partials[f] = [a, 0.0, 0.0]
            for g in [g for g, st in self._partials.items()
                      if st[0] <= 1e-6 and st[2] <= 1e-6]:
                self._partials.pop(g, None)

    @property
    def partial_freqs(self):
        """What is actually being driven — a partial on its way out is still in
        the dict for a few milliseconds, but it is not part of the chord."""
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
            # How far the output may move THIS block. Anything closer than
            # that lands now; anything further walks, block after block,
            # until it arrives.
            step = self._slew * frames / self.samplerate
            amp_c = self._amp_cur
            amp_n = amp_c + float(np.clip(amp_t - amp_c, -step, step))
            self._amp_cur = amp_n
            extra = [(f, v[0], v[1], v[2]) for f, v in self._partials.items()]
            phase0 = self._phase
            wave_on, wave_want, wm_c = self._wave_on, self._wave_want, self._wave_m
            music, music_on, lim_c = self.music, self.music_on, self._music_lim

        n = np.arange(1, frames + 1)
        # Amplitude glides linearly across the block, which keeps the
        # per-sample step far below the waveform's own slope.
        ramp = np.linspace(0.0, 1.0, frames, endpoint=True)
        ph = phase0 + (2.0 * np.pi * freq / self.samplerate) * n
        car = np.sin(ph)
        # Carrier shape: fade toward the wanted table; a different table is
        # reached through the sine (out, swap, in), never by a jump.
        wf = frames / (self.WAVE_FADE * self.samplerate)
        swap = wave_want is not wave_on
        wm_n = max(0.0, wm_c - wf) if swap else \
            min(1.0, wm_c + wf) if wave_on is not None else max(0.0, wm_c - wf)
        if wave_on is not None and max(wm_c, wm_n) > 0.0:
            tab = wave_on[0]
            x = (ph % (2.0 * np.pi)) * (len(tab) / (2.0 * np.pi))
            i0 = x.astype(np.int64) % len(tab)
            shaped = tab[i0] + (x - np.floor(x)) * (tab[(i0 + 1) % len(tab)] - tab[i0])
            mix = wm_c + (wm_n - wm_c) * ramp
            car = car + mix * (shaped - car)
        env = amp_c + (amp_n - amp_c) * ramp      # what is committed, sample by sample
        sig = env * car
        car_slope = wave_on[1] if wave_on is not None and max(wm_c, wm_n) > 0 else 1.0
        new_phase = float(ph[-1] % (2.0 * np.pi))     # float64 keeps precision
        updates, done = [], []
        for f, a_t, p0, a_c in extra:
            a_n = a_c + float(np.clip(a_t - a_c, -step, step))
            pph = p0 + (2.0 * np.pi * f / self.samplerate) * n
            p_env = a_c + (a_n - a_c) * ramp
            sig = sig + p_env * np.sin(pph)
            env = env + p_env
            if a_t <= 1e-6 and a_n <= 1e-6:
                done.append(f)               # faded out; safe to forget
            else:
                updates.append((f, float(pph[-1] % (2.0 * np.pi)), a_n))
        lim_n, music_peak = 0.0, 0.0
        if music is not None:
            # Fades with the carrier, and cannot push the sum past MAX_SUM on any
            # sample: the room is worked out from the same envelope being played.
            lim_n = 1.0 if music_on and amp_t > 1e-6 else 0.0
            room = np.maximum(self.MAX_SUM - env, 0.0)
            tone, bound = music.render_water(frames)
            limit = np.minimum(room, music.water_limit)
            added = tone * (lim_c + (lim_n - lim_c) * ramp) \
                * np.minimum(1.0, limit / np.maximum(bound, 1e-9))
            sig = sig + added
            music_peak = float(np.abs(added).max())

        with self._lock:
            self._phase = new_phase
            self._music_lim = lim_n
            self._wave_m = wm_n
            if swap and wm_n <= 0.0:
                self._wave_on = self._wave_want
            for f, pend, a_t in updates:
                st = self._partials.get(f)
                if st is not None:
                    st[1], st[2] = pend, a_t
            for f in done:
                self._partials.pop(f, None)
        out = np.clip(sig, -1.0, 1.0)
        # ── self-check (a few vector ops per block) ──
        if np.abs(sig).max() > 1.0:
            self.clips += 1
        step_max = (2.0 * np.pi / self.samplerate) * (
            max(amp_c, amp_n) * freq * car_slope + sum(max(a_c, a_t) * f for f, a_t, _p, a_c in extra)) \
            + abs(amp_n - amp_c) / frames + 1e-4
        worst = max(abs(float(out[0]) - self._last_out), float(np.abs(np.diff(out)).max()))
        self.music_peak = music_peak
        self.out_peak = float(np.abs(out).max())
        # The limit above is the sines' own; music can legally step faster.
        if worst > 1.05 * step_max and lim_c <= 0.0 and lim_n <= 0.0:
            self.jumps += 1
            self._jump_worst = max(self._jump_worst, worst / step_max)
        self._last_out = float(out[-1])
        try:
            m = float(time_info.outputBufferDacTime - time_info.currentTime)
            if m > 0 and (self._margin_min is None or m < self._margin_min):
                self._margin_min = m
        except Exception:
            pass
        outdata[:, 0] = out.astype(np.float32)

    def health(self):
        """The self-check since the last call: underruns, discontinuities
        (and how far past the possible the worst one was), clipped blocks,
        and the tightest deadline margin in ms. Resets the margin."""
        m, self._margin_min = self._margin_min, None
        return {"underruns": self.glitches, "jumps": self.jumps, "jump_worst": self._jump_worst,
                "clips": self.clips, "margin_ms": None if m is None else m * 1000.0,
                "block_ms": self.blocksize / self.samplerate * 1000.0}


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

class BarcodeHistory:
    """Append the actual filtered GUDHI bars, never a synthesized pattern.

    Pixel locations are the finder's intensity-matched estimates (not exact
    persistence-pair cells). Birth/death are luminance filtration values,
    not physical depths. Each row is self-describing for later replay.
    """
    def __init__(self, path):
        self.path = os.path.expanduser(path)
        self.session = f"{time.time_ns()}-{os.getpid()}"
        self.failed = False

    def append(self, pers, capture, shape, sigma, min_persist):
        if self.failed or capture is None:
            return
        row = {
            "schema": "cymagic.barcodes.v1", "session": self.session,
            "capture": capture, "processed_time": time.time(),
            "image_shape": list(shape), "sigma": sigma,
            "min_persistence": min_persist,
            "filtration": "sublevel_luminance_0_1",
            "position_method": "nearest_unused_intensity_match",
            "columns": ["dimension", "birth", "death", "birth_row", "birth_col",
                        "death_row", "death_col"],
            # Filtration values to 5 decimals (a camera grey step is 0.004)
            # and pixels as integers: full-precision floats doubled the row,
            # ~2 GB an hour at the rig's ~400 H1 bars and ~12 updates/s.
            "bars": [[int(b[0]), round(float(b[1]), 5), round(float(b[2]), 5),
                      int(b[3]), int(b[4]), int(b[5]), int(b[6])]
                     for b in np.asarray(pers)],
        }
        try:
            line = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            # Close on each processed observation, so Stop/crash loses no
            # Python-buffered history. No files are opened on the audio thread.
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except (OSError, ValueError, TypeError) as e:
            self.failed = True
            print(f"  [BARCODES] saving disabled: {e}")


def _strong_features(pers, floor=0.02):
    """How many topological features stand clear of the noise: on the rig, about
    15 on the silent dish and 38-70 driven. Unlike the score, it does not need the
    water to fluctuate."""
    if pers is None or len(pers) == 0 or pers.shape[1] < 3:
        return 0
    return int(((pers[:, 2] - pers[:, 1]) > floor).sum())


class RateMeter:
    """How often something really happened, over the last couple of seconds."""

    def __init__(self, span=2.0):
        self.span = float(span)
        self._times = collections.deque()

    def mark(self, now):
        self._times.append(now)

    def rate(self, now):
        t = self._times
        while t and now - t[0] > self.span:
            t.popleft()
        return (len(t) - 1) / max(now - t[0], 1e-6) if len(t) >= 2 else 0.0


class TDAWorker(threading.Thread):
    def __init__(self, sigma=4.0, min_persist=0.001, barcode_path=None):
        super().__init__(daemon=True, name="tda")
        self.sigma = sigma
        self.min_persist = min_persist
        self.history = BarcodeHistory(barcode_path) if barcode_path else None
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

    def put(self, arr, capture=None):
        # Carry settings with the input: a background answer can arrive after
        # a retune, when the main loop's current settings describe another frame.
        item = (arr, dict(capture) if capture is not None else None)
        try: self._in.put_nowait(item)
        except queue.Full:
            try: self._in.get_nowait()
            except queue.Empty: pass
            try: self._in.put_nowait(item)
            except queue.Full: pass

    def get(self):
        try: self._last = self._out.get_nowait()
        except queue.Empty: pass
        return self._last

    def stop(self): self._run.clear()

    def run(self):
        while self._run.is_set():
            try: arr, capture = self._in.get(timeout=0.05)
            except queue.Empty: continue
            try:
                pers, smooth = compute_cubical_ph(arr, self.sigma, self.min_persist)
                stats = pers_stats(pers)
                # When the frame was taken, so the result's age can be shown.
                stats["captured_t"] = capture.get("time") if capture else None
                # Delaunay regularity from H0 peak locations
                stats["delaunay"] = compute_delaunay_regularity(
                    stats["h0"], arr.shape)
                if self.history is not None:
                    self.history.append(pers, capture, arr.shape,
                                        self.sigma, self.min_persist)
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
    Tracks feature strength and topology stability over a sliding window.

    Geometry score = mean persistence * richness / (1 + Betti-count CV).
    It accepts static and irregular patterns. Image motion / flow are judged
    separately by the learner; this score alone does not establish resonance.
    Legacy is the default; geometry is opt-in (see geometry_score).
    """

    def __init__(self, window=30, score_mode="legacy"):
        if score_mode not in ("geometry", "legacy"):
            raise ValueError(f"Unknown score mode: {score_mode}")
        self.score_mode = score_mode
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
        # Slow drift of the peaks: where the H0 nodes are now versus where
        # they were DRIFT_SECS ago, in units of the spacing between nodes.
        # Frame-to-frame jitter is churn and a good Faraday pattern churns;
        # what the eye calls "the shape starts moving" is the cells
        # travelling over a second or two. A standing wave's peaks stay put
        # (drift ~0); an overdriven one's wander (drift -> 1 = a full cell).
        self._h0_trail = collections.deque()   # (t, positions)
        self.drift_history = collections.deque(maxlen=window)
        # Travel: how much MORE the peaks have moved over a long lag than
        # over a short one. Detection jitter around fixed positions does not
        # grow with lag; cells that are actually travelling do. The
        # difference is motion the eye sees, and it needs no threshold
        # calibrated to this rig.
        self.travel_history = collections.deque(maxlen=window)

    DRIFT_SECS = 1.5
    TRAVEL_SHORT = 1.0
    TRAVEL_LONG = 4.0

    def _compute_node_drift(self, h0):
        """NaN when there is nothing to track: fewer than three peaks is not
        a still pattern, it is no pattern, and reading it as drift 0 made
        rings look perfectly still next to a real standing wave."""
        now = time.time()
        if len(h0) < 3:
            self._h0_trail.clear()
            return float("nan")
        pos = np.column_stack([h0[:, 3], h0[:, 4]])
        self._h0_trail.append((now, pos))
        while len(self._h0_trail) > 1 and now - self._h0_trail[0][0] > self.TRAVEL_LONG * 1.25:
            self._h0_trail.popleft()

        def _at_lag(lag):
            # the youngest frame at least `lag` old
            best = None
            for t, p in self._h0_trail:
                if now - t >= lag:
                    best = p
            return best if best is not None and len(best) >= 3 else None

        from scipy.spatial import cKDTree
        # spacing: median nearest-neighbour distance among the current nodes
        dd, _ = cKDTree(pos).query(pos, k=2)
        spacing = float(np.median(dd[:, 1])) if dd.shape[1] > 1 else 0.0
        if spacing <= 1e-6:
            self._last_travel = float("nan")
            return float("nan")

        def _disp(old):
            moved, _ = cKDTree(old).query(pos, k=1)
            return float(np.median(moved) / spacing)

        old_s = _at_lag(self.TRAVEL_SHORT); old_l = _at_lag(self.TRAVEL_LONG)
        if old_s is not None and old_l is not None:
            self._last_travel = max(0.0, _disp(old_l) - _disp(old_s))
        else:
            self._last_travel = float("nan")

        old = _at_lag(self.DRIFT_SECS)
        if old is None:
            return float("nan")
        return float(np.clip(_disp(old), 0.0, 1.0))

    def reset(self):
        self.bottleneck_history.clear()
        self.persistence_history.clear()
        self.betti0_history.clear()
        self.betti1_history.clear()
        self.regularity_history.clear()
        self.jitter_history.clear()
        self.lifespan_history.clear()
        self.drift_history.clear()
        self.travel_history.clear()
        self._h0_trail.clear()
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
        self._last_travel = float("nan")
        self.drift_history.append(self._compute_node_drift(h0))
        self.travel_history.append(self._last_travel)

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
    def mean_travel(self):
        """How much further the peaks have moved over TRAVEL_LONG than over
        TRAVEL_SHORT, in cell spacings: ~0 for a standing pattern however
        much the detector jitters, growing when the cells travel. NaN when
        there has been no pattern to track."""
        v = [d for d in self.travel_history if d == d]
        if not v:
            return float("nan")
        return float(np.mean(v))

    @property
    def mean_drift(self):
        """How far the peaks have wandered over the last DRIFT_SECS, in cell
        spacings (~0.4 for a standing wave on this rig, ~1 = the shape is
        moving). NaN when there has been no pattern to track."""
        v = [d for d in self.drift_history if d == d]
        if not v:
            return float("nan")
        return float(np.mean(v))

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
    def geometry_score(self):
        """Persistent image structure without requiring breathing or a lattice.

        Persistence measures intensity contrast, not physical wave height or
        fractal dimension. Unwanted motion is penalized by Learn's separate
        stillness measurement. Silent structure is NOT removed by Learn's
        baseline: on the real dish (10-23) the lamp texture made silent water
        outscore formed patterns at 93 and 120 Hz, and the score fell as the
        drive rose. Not the default until it is measured against the silent
        dish.
        """
        richness = min(1.0, self.total_features / 12.0)
        return self.mean_persistence * richness / (1.0 + self.betti_cv)

    @property
    def legacy_score(self):
        """Previous objective, retained to compare both on the same frames."""
        oscillation = min(1.0, self.persistence_cv / 0.15)
        return self.geometry_score * oscillation * self.mean_regularity

    @property
    def score(self):
        return self.legacy_score if self.score_mode == "legacy" else self.geometry_score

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
        # Optional MusicalGrid. When set, the explorer only ever proposes
        # frequencies that would be musically usable; when None it sweeps the
        # band evenly, as it always did.
        self.grid = None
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
        # With a musical grid attached, the acquisition function chooses among
        # the frequencies that would be USEFUL to have measured, rather than
        # among 96 evenly spaced ones most of which could never be played.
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
# the RigProfile (sharpening the model), holds it a moment so the music plays,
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
        """Finder settled — record the measurement and enter the musical dwell."""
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
        n = len(amps)
        # The path fades into the past (old = dim, recent = bright), the
        # last few answers are drawn as a warm trail and the newest as a
        # big red dot, so what is happening NOW reads over the history.
        for i in range(1, n):
            age = (n - 1 - i) / max(n - 1, 1)
            ax.plot(amps[i - 1:i + 1], scores[i - 1:i + 1], "-",
                    color="#4C9BE8", lw=1.0, alpha=max(0.06, 0.55 * (1.0 - age)))
        ax.scatter(amps[:-6] if n > 6 else [], scores[:-6] if n > 6 else [],
                   s=10, color="#4C9BE8", alpha=0.35, zorder=3)
        tail = list(range(max(0, n - 6), n - 1))
        if tail:
            ax.scatter([amps[i] for i in tail], [scores[i] for i in tail],
                       s=[14 + 6 * j for j in range(len(tail))],
                       color="#F0B84A", alpha=0.9, zorder=4, label="last answers")
        ax.scatter([amps[-1]], [scores[-1]], s=70, color="#E84C4C", zorder=5,
                   edgecolors="white", linewidths=0.8, label="now")
        if best_amp is not None:
            ax.axvline(best_amp, color="#50C878", ls="--", lw=1, alpha=0.8,
                       label=f"Best: {best_amp:.3f}")
        if not found:
            ax.axvline(current_amp, color="#E84C4C", ls=":", lw=1, alpha=0.8,
                       label=f"Current: {current_amp:.3f}")

    title = "NOT FOUND — increase amp range" if not_found else \
            ("RESONANCE FOUND" if found else
             "No confirmed best" if best_amp is None else "Searching...")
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

def read_lock_candidates(path, n=6, amp_floor=0.03, score_floor=0.30,
                         min_spread=1.06, detail=False):
    """Strongest distinct frequencies from a locks.csv, best-scoring first.

    The bit tuner needs somewhere to start, and the honest starting set is the
    frequencies this rig has actually been observed to lock. Rows are binned to
    1 Hz and the best score per bin wins -- the same rule RigProfile.add uses,
    so the two never disagree about what "the lock at 42 Hz" means.

    Candidates are spread apart in frequency on the way out: two modes a
    semitone apart beat against each other in the water, and A/B-ing them
    measures the beat rather than the two patterns.
    """
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    bins = {}
    mixed = 0
    try:
        import csv as _csv
        with open(path) as fh:
            for parts in _csv.reader(fh):
                if not parts or parts[0].lower().startswith(("freq", "timestamp")):
                    continue
                # Two schemas live in these files. record_lock only writes a
                # header when the file is NEW, so a schema change appends
                # 6-column rows under a 3-column header and every reader using
                # DictReader silently drops them. Detect per ROW instead: a
                # leading ISO timestamp means the new format, a leading number
                # means the old one.
                try:
                    float(parts[0])
                    cols = parts            # freq,amp,score
                except ValueError:
                    cols = parts[1:]        # timestamp,freq,amp,score,h1,note
                    mixed += 1
                try:
                    f, a, s = float(cols[0]), float(cols[1]), float(cols[2])
                except (IndexError, ValueError):
                    continue
                if a < amp_floor or s < score_floor or f <= 0:
                    continue
                b = int(round(f))
                if b not in bins or s > bins[b][2]:
                    bins[b] = (f, a, s)
    except FileNotFoundError:
        return []
    except Exception as e:
        print(f"[!] could not read {path}: {e}")
        return []
    if mixed and len(bins) > mixed:
        print(f"[!] {os.path.basename(path)} mixes two schemas "
              f"({mixed} timestamped rows under a bare 'freq,amp,score' "
              f"header). Read anyway, but note the scores in the two eras were "
              f"normalised differently and are not directly comparable.")
    picked = []
    for f, a, _s in sorted(bins.values(), key=lambda r: -r[2]):
        if all(max(f, g[0]) / min(f, g[0]) >= min_spread for g in picked):
            picked.append((f, a))
        if len(picked) >= n:
            break
    picked.sort()
    # Chords need the amplitude each mode was calibrated at; the bit tuner only
    # needs the frequency, because it relocks amplitude at every stop.
    return picked if detail else [f for f, _a in picked]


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


def dish_crop(gray_full, gcx, gcy, gr, res=GEO_RES):
    """The dish square exactly as the visual pass sees it: crop, resize,
    circle-mask with inside-mean fill. Returns uint8 res x res, or None.

    Shares compute_visual_ph's convention on purpose — a recorded frame must
    be the same pixels the topology was computed from, or a model trained on
    the recording is learning a different image than the finder scored."""
    H, W = gray_full.shape[:2]
    x0 = int(max(gcx - gr, 0)); x1 = int(min(gcx + gr, W))
    y0 = int(max(gcy - gr, 0)); y1 = int(min(gcy + gr, H))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    g = cv2.resize(gray_full[y0:y1, x0:x1], (res, res),
                   interpolation=cv2.INTER_AREA)
    c = res / 2.0
    m = make_mask(res, res, int(c), int(c), int(c))
    if m.any():
        g = g.copy()
        g[~m] = int(g[m].mean())
    return g


class FrameRecorder:
    """Append-only dump of the dish crop plus the finder's own per-frame
    numbers. Every ordinary run becomes a dataset.

    Nothing here needs labelling. The amplitude ramp already sweeps the dish
    from flat, through the standing wave, into chaos on every single search —
    so the recording contains all three regimes, ordered along a known axis,
    with the amplitude that produced each frame written next to it.

    Layout, in the output directory:
      frames.u8   raw uint8, res*res bytes per frame, no header (memmap it)
      frames.csv  one row per frame, same order

    Raw rather than a video file because compression smooths exactly the
    fine texture that separates a formed pattern from a churning one.
    At 96x96/30fps this is ~9 KB per frame, ~1 GB per hour."""

    def __init__(self, outdir, res=GEO_RES):
        os.makedirs(outdir, exist_ok=True)
        self.dir = outdir
        self.res = int(res)
        self.raw = open(os.path.join(outdir, "frames.u8"), "ab")
        csv_path = os.path.join(outdir, "frames.csv")
        fresh = (not os.path.exists(csv_path)
                 or os.path.getsize(csv_path) == 0)
        self.csv = open(csv_path, "a")
        if fresh:
            self.csv.write("idx,t,freq,amp,phase,h1,score,locked\n")
        # Resume an existing dump rather than clobbering it, so several runs
        # accumulate into one dataset.
        self.n = int(os.path.getsize(os.path.join(outdir, "frames.u8"))
                     // (self.res * self.res))

    def write(self, crop, t, freq, amp, phase, h1, score, locked):
        if crop is None or crop.shape != (self.res, self.res):
            return
        self.raw.write(np.ascontiguousarray(crop, dtype=np.uint8).tobytes())
        self.csv.write(f"{self.n},{t:.4f},{freq:.2f},{amp:.5f},{phase},"
                       f"{h1:.0f},{score:.5f},{int(bool(locked))}\n")
        self.n += 1
        if self.n % 300 == 0:          # ~10 s of frames
            self.raw.flush(); self.csv.flush()

    def close(self):
        try:
            self.raw.flush(); self.csv.flush()
            self.raw.close(); self.csv.close()
            print(f"  [record] {self.n} frames -> {self.dir}")
        except Exception:
            pass


_GEO_UID = itertools.count(1)


def match_and_smooth(tracked, incoming, match_radius=GEO_MATCH_RADIUS):
    """Port of index.html matchAndSmooth — EMA position smoothing + fade.
    Each node gets a `uid` for its lifetime, so the topology network can
    tell a cell that stayed from one that died and was reborn.

    Runs on every frame for every cell, so the distances are one array sum per
    cell: as a Python double loop this was half of each frame on a busy pattern
    (30 ms of it), and it held the rig to 6-13 fps."""
    used = set()
    xs = np.fromiter((n["nx"] for n in incoming), dtype=float, count=len(incoming))
    ys = np.fromiter((n["ny"] for n in incoming), dtype=float, count=len(incoming))
    free = np.ones(len(incoming), dtype=bool)
    for t in tracked:
        best_i = -1
        if free.any():
            d = np.sqrt((t["nx"] - xs) ** 2 + (t["ny"] - ys) ** 2)
            d[~free] = np.inf
            i = int(np.argmin(d))          # the first nearest, as the loop chose
            if d[i] < match_radius:
                best_i = i
        if best_i >= 0:
            n = incoming[best_i]
            used.add(best_i)
            free[best_i] = False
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
        t["uid"] = next(_GEO_UID)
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
#  Hypergraph MIDI voicer — turns the live topology into notes
# ──────────────────────────────────────────────────────────────────────────────
#
# The geoCanvas already tracks each H0 peak (hypergraph vertex) and each H1 loop
# (hole) frame-to-frame: a node is *born* when the pattern first grows it, eased
# while it lives, and *faded* out when it vanishes. That lifecycle is exactly a
# MIDI note. Each new node → note-on (pitch from where it sits in the dish,
# velocity from persistence); when its tracker dies → note-off. The result is a
# sustained, evolving chord that IS the standing wave's topology — the crystal
# lattice you see in the panel, voiced.
#
# Output goes to a *virtual* MIDI port, so any synth/DAW can play it:
#   macOS   — appears to GarageBand/Logic/Ableton automatically; or route it to
#             a soft-synth like SimpleSynth / fluidsynth to hear it standalone.
#   Windows — install loopMIDI, then --midi-port "loopMIDI Port".
#   Linux   — appears as an ALSA seq port; connect it in qjackctl/aconnect.
#
# It can also play on the built-in EarSynth, alongside MIDI or instead of it.

class EarSynth:
    """The built-in instrument, with the exact frequency of every note.

    Its normal home is the water: `open("Water")` hands it to the SineDriver,
    which mixes it into the drive's own callback, because the music shaping the
    dish is what this rig is for. It can also play on a separate output, to
    monitor without touching the dish. Two streams on the drive's output would
    not share a limiter and were measured overshooting full scale (peak 1.13),
    so naming that output means the mixer too.
    """

    WATER = "Water"

    HARMONICS = ((1, 0.70), (2, 0.20), (3, 0.10))   # a soft organ; weights sum to 1
    ATTACK_S = 0.012     # quick enough to read as a note, slow enough not to click
    RELEASE_S = 0.35
    PANIC_S = 0.03       # Panic and voice stealing: fast, but still a fade
    MAX_VOICES = 24
    TUNED_MAX = 3.0      # how far past the carrier the dial may take a note
    VIRTUAL_NAMES = ("multi-output", "aggregate", "loopback", "blackhole", "soundflower")

    class _Voice:
        __slots__ = ("key", "hz", "phase", "level", "target", "rate", "gain")

    def __init__(self, driver=None, volume=0.5, samplerate=44100, blocksize=4096):
        self.driver = driver                # the SineDriver: the coil's output
        self.into_water = False             # mixing into it, not its own stream
        # The music's amplitude by hand, in the carrier's own units: one note
        # at full velocity peaks here, and a chord shares it.
        self.volume = float(volume)
        # Each note's own amplitude in the water, as the dial measured it on this
        # carrier: {Hz rounded to the dial's 0.1: amp}. None = by hand, every note
        # at `volume`. A note with no entry stays out of the water.
        self.levels = None
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.device_name = None
        self.glitches = 0
        self._last_glitch_msg = 0.0
        self._voices = []
        self._lock = threading.Lock()
        self._stream = None

    @staticmethod
    def note_hz(note_float):
        return 440.0 * 2.0 ** ((float(note_float) - 69.0) / 12.0)

    def _rate(self, level, seconds):
        return max(level, 1e-3) / (seconds * self.samplerate)

    def voice_on(self, key, note_float, velocity):
        v = self._Voice()
        v.key, v.hz, v.phase, v.level = key, self.note_hz(note_float), 0.0, 0.0
        v.gain = 0.0
        v.target = (float(np.clip(velocity, 1, 127)) / 127.0) ** 1.5
        v.rate = self._rate(v.target, self.ATTACK_S)
        with self._lock:
            for o in self._voices:          # a key sounds one note at a time
                if o.key == key and o.target > 0:
                    o.target, o.rate = 0.0, self._rate(o.level, self.RELEASE_S)
            held = [o for o in self._voices if o.target > 0]
            for o in held[:max(0, len(held) + 1 - self.MAX_VOICES)]:
                o.target, o.rate = 0.0, self._rate(o.level, self.PANIC_S)
            self._voices.append(v)

    def voice_off(self, key):
        with self._lock:
            for o in self._voices:
                if o.key == key and o.target > 0:
                    o.target, o.rate = 0.0, self._rate(o.level, self.RELEASE_S)

    def all_off(self):
        with self._lock:
            for o in self._voices:
                o.target, o.rate = 0.0, self._rate(o.level, self.PANIC_S)

    @property
    def sounding(self):
        """What is actually being rendered right now: [(key, hz, level)]."""
        with self._lock:
            return [(o.key, o.hz, o.level) for o in self._voices if o.level > 1e-5]

    def next_untuned(self):
        """The loudest note sounding that has no level for this carrier: Hz, or
        None. The dial works through them one at a time, as the music asks."""
        with self._lock:
            held = sorted((o for o in self._voices if o.target > 0),
                          key=lambda o: -o.target)
            known = self.levels or {}
            return next((o.hz for o in held if round(o.hz, 1) not in known), None)

    @property
    def tuned_sounding(self):
        with self._lock:
            known = self.levels or {}
            return sum(1 for o in self._voices
                       if o.target > 0 and round(o.hz, 1) in known)

    @property
    def water_limit(self):
        """By hand, `volume` is the music's own ceiling; tuned, the room is."""
        return self.volume if self.levels is None else 1.0

    def _advance(self, frames, harmonics=HARMONICS):
        """Move every voice on by a block: yields (voice, wave, envelope). Takes
        the lock twice, as in SineDriver: the main thread is busy, and blocking
        here is an underrun."""
        with self._lock:
            voices = [(o, o.target, o.rate) for o in self._voices]
        n = np.arange(1, frames + 1)
        sr = self.samplerate
        for o, target, rate in voices:
            ph = o.phase + (2.0 * np.pi * o.hz / sr) * n
            wave = sum(w * np.sin(k * ph) for k, w in harmonics
                       if k * o.hz < 0.45 * sr)
            env = (np.minimum(o.level + rate * n, target) if target >= o.level
                   else np.maximum(o.level - rate * n, target))
            yield o, wave, env
            o.phase = float(ph[-1] % (2.0 * np.pi))
            o.level = float(env[-1])
        if voices:
            with self._lock:
                self._voices = [o for o in self._voices
                                if o.level > 1e-5 or o.target > 0]

    def render_water(self, frames):
        """The block for the coil, each note at its own amplitude, and a bound on
        its peak per sample so the driver can fit it under the ceiling. Notes
        share by sqrt(n): independent motions add in quadrature (see the dial's
        amount), so n notes each tuned to an amount make about that amount
        together, not n times it. Pure sines: that is what the dial measured a
        level with, and harmonics would drive other modes it never saw."""
        with self._lock:
            levels = self.levels
            count = sum(1 for o in self._voices if o.target > 0 and (
                levels is None or round(o.hz, 1) in levels))
            volume = self.volume
        share = 1.0 / np.sqrt(max(count, 1))
        ramp = np.linspace(0.0, 1.0, frames, endpoint=True)
        tone, bound = np.zeros(frames), np.zeros(frames)
        for o, wave, env in self._advance(frames, harmonics=((1, 1.0),)):
            own = volume if levels is None else levels.get(round(o.hz, 1), 0.0)
            gain = o.gain + (own * share - o.gain) * ramp   # a new count must not step
            o.gain = float(gain[-1])
            tone += env * gain * wave
            bound += env * gain
        return tone, bound

    def render(self, frames, volume=None):
        """The next `frames` samples for ears, never past `volume` (default the
        synth's own): past one voice's worth, voices share it, with no distortion."""
        volume = self.volume if volume is None else volume
        mix = np.zeros(frames)
        total = np.zeros(frames)
        for o, wave, env in self._advance(frames):
            mix += env * wave
            total += env
        return volume * mix / np.maximum(total, 1.0)

    def _callback(self, outdata, frames, time_info, status):
        if status:
            # A missed deadline is heard as broken-up sound, so say so.
            self.glitches += 1
            now = time.time()
            if now - self._last_glitch_msg > 5.0:
                self._last_glitch_msg = now
                print(f"[EarSynth] audio underrun ({self.glitches} total) -- {status}.")
        outdata[:] = self.render(frames).astype(np.float32)[:, None]

    @staticmethod
    def outputs():
        """Every output device: [(index, name, samplerate, channels)]."""
        if not HAVE_AUDIO:
            return []
        try:
            return [(i, d["name"], int(d["default_samplerate"]),
                     int(d["max_output_channels"]))
                    for i, d in enumerate(sd.query_devices())
                    if d["max_output_channels"] > 0]
        except Exception:
            return []

    def _drive(self):
        try:
            return self.driver.output_index()
        except Exception:
            return None

    def choices(self):
        """Separate outputs it could monitor on: all but the coil's."""
        drive = self._drive()
        return [name for i, name, _sr, _ch in self.outputs() if i != drive]

    def drive_name(self):
        """The name of the output the coil is on, if that can be told."""
        drive = self._drive()
        return next((name for i, name, _sr, _ch in self.outputs() if i == drive), None)

    def water_label(self):
        """Show the physical destination of the shared carrier/music mixer."""
        return f"{self.drive_name() or 'Drive output'} (carrier + music)"

    @property
    def virtual_output(self):
        """On a software device? Those can pass the music on to any real output,
        the coil's included, and that cannot be seen from here."""
        name = (self.device_name or "").lower()
        return any(w in name for w in self.VIRTUAL_NAMES)

    def set_water(self, on):
        """Let the music through to the coil, or fade it. Voices keep rendering
        either way, so they stay in step and released ones get dropped."""
        if self.driver is not None:
            self.driver.music_on = bool(on)

    def _open_water(self):
        if self.driver is None:
            return "no drive to mix into"
        self.stop()
        self.samplerate = int(self.driver.samplerate)
        self.driver.music = self
        self.into_water = True
        self.device_name = self.WATER
        print(f"[EarSynth] Mixing into the water's drive at amp {self.volume:.2f}.")
        return None

    def open(self, device):
        """Play on `device`: "Water", or a name fragment. Returns None, or why not."""
        if not device or device == self.WATER or device == self.water_label():
            return None if self.into_water else self._open_water()
        want = str(device).lower()
        match = next((o for o in self.outputs() if want in o[1].lower()), None)
        if match is None:
            return f"no output device matching {device!r}"
        drive = self._drive()
        index, name, rate, channels = match
        if index == drive:
            return None if self.into_water else self._open_water()
        if drive is None:
            return "cannot tell which output drives the coil, so it will not risk one"
        if self._stream is not None and name == self.device_name:
            return None
        self.stop()
        self.samplerate = rate
        try:
            self._stream = sd.OutputStream(
                samplerate=rate, channels=min(2, channels), dtype="float32",
                callback=self._callback, blocksize=self.blocksize, device=index,
                latency="high")
            self._stream.start()
        except Exception as e:
            self._stream = None
            return f"could not open '{name}' ({e})"
        self.device_name = name
        print(f"[EarSynth] Playing on '{name}' @ {rate} Hz, not into the water.")
        if self.virtual_output:
            print(f"[EarSynth] WARNING: '{name}' is a software device. If it includes "
                  f"'{self.drive_name()}', the music also reaches the water, unmixed.")
        return None

    def stop(self):
        """Leave whichever output it is on."""
        if self.into_water:
            self.into_water = False
            self.set_water(False)
            self.driver.music = None
        stream, self._stream = self._stream, None
        self.device_name = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass


class HypergraphVoicer:
    """Maps the tracked hypergraph nodes to sustained MIDI notes.

    H0 peaks are the melodic/chordal layer; H1 loops a lower drone layer. Each
    node carries its own note for its whole lifetime, so the chord morphs as the
    topology does instead of retriggering every frame.
    """

    SCALES = {
        "minor_pentatonic": [0, 3, 5, 7, 10],
        "major_pentatonic": [0, 2, 4, 7, 9],
        "major":            [0, 2, 4, 5, 7, 9, 11],
        "minor":            [0, 2, 3, 5, 7, 8, 10],
        "dorian":           [0, 2, 3, 5, 7, 9, 10],
        "lydian":           [0, 2, 4, 6, 7, 9, 11],
        "whole_tone":       [0, 2, 4, 6, 8, 10],
        "chromatic":        list(range(12)),
    }

    def __init__(self, enabled=True, port_name="cymAGIc Hypergraph",
                 scale="minor_pentatonic", root=48, octaves=3,
                 channel=0, max_voices=10, min_age=2, births_per_frame=3):
        self.enabled = bool(enabled) and HAVE_MIDI
        self.scale = self.SCALES.get(scale, self.SCALES["minor_pentatonic"])
        self.root = int(root)                 # H0 layer base note (MIDI)
        self.h1_root = int(root) - 17          # H1 drone sits well below
        self.octaves = max(1, int(octaves))
        self.channel = int(channel) & 0x0F        # H0 layer
        self.h1_channel = (int(channel) + 1) & 0x0F  # H1 layer
        self.max_voices = int(max_voices)         # cap per layer
        self.min_age = int(min_age)               # frames a node must survive
        self.births_per_frame = int(births_per_frame)
        self.out = None
        self.port_name = port_name    # what we actually ended up connected to
        self._active = {}         # midi_id -> (note, channel)
        self._next_id = 1

        # ── MPE + just intonation ──
        # When `just` is on, every voice gets its OWN member channel (2…16) with
        # its own pitch bend, so a chord's exact just-intonation ratios sound
        # AND a synth in MPE mode (one voice per channel) plays the full chord
        # instead of collapsing it to one note. Master channel 1 (index 0) is
        # left free. bend_range must match the synth (Animoog Z default = 48).
        self.just = False
        self.bend_range = 48.0
        self._free_ch = list(range(1, 16))     # member channels (indices 1..15)
        self._voice_ch = {}                    # voice key -> channel
        self._voice_note = {}                  # voice key -> base MIDI note

        # Note log: every note event this port sends is written to a CSV so the
        # generated music can be analysed offline. log_ctx carries the current
        # mode/params so each row is self-describing.
        self.log_file = None
        self._log_path = None
        self._log_t0 = None
        self.log_ctx = ""
        # Send on/off, separate from whether a port is open: the music keeps
        # deciding notes with Send off, they just do not leave on this port.
        self.send = True
        # The built-in instrument, when it is switched on. Keyed notes go to it
        # as well as (or instead of) the port.
        self.synth = None

        if not self.enabled:
            if enabled and not HAVE_MIDI:
                print("[Voicer] MIDI requested but mido/python-rtmidi missing "
                      "— staying silent.")
            return
        self._open(port_name)

    VIRTUAL = "cymAGIc Hypergraph (virtual)"

    @property
    def can_sound(self):
        """Is there anywhere for a keyed voice to go?"""
        return (self.enabled and self.out is not None) or self.synth is not None

    @staticmethod
    def available_ports():
        """Real MIDI destinations on this machine, plus the virtual option."""
        outs = []
        if HAVE_MIDI:
            try:
                outs = [n for n in mido.get_output_names()
                        if "cymAGIc" not in n]      # never our own port
            except Exception:
                outs = []
        return [HypergraphVoicer.VIRTUAL] + outs

    def _open(self, name):
        # HARDWARE FIRST. A virtual port only helps software that can subscribe
        # to it; a hardware interface (a USB-MIDI box feeding a DIN synth) can
        # never see one, which forced a bridge app into the chain just to carry
        # notes across. So if `name` matches a real output port, open THAT and
        # talk to the instrument directly.
        if name != self.VIRTUAL and HAVE_MIDI:
            try:
                real = next((n for n in mido.get_output_names()
                             if name.lower() in n.lower()), None)
            except Exception:
                real = None
            if real is not None:
                try:
                    self.out = mido.open_output(real)
                    self.port_name = real
                    print(f"[Voicer] Sending directly to MIDI port '{real}'.")
                    return
                except Exception as e:
                    print(f"[Voicer] Could not open '{real}' ({e}); "
                          f"falling back to a virtual port.")
        # Otherwise publish a virtual port for DAWs/synths to subscribe to.
        name = "cymAGIc Hypergraph" if name == self.VIRTUAL else name
        try:
            self.out = mido.open_output(name, virtual=True)
            # Always report the virtual case by its menu identity, so the UI
            # and the voicer agree on what is selected.
            self.port_name = self.VIRTUAL
            print(f"[Voicer] Virtual MIDI port '{name}' open — connect your "
                  f"synth/DAW to it to hear the hypergraph.")
        except Exception as e_virt:
            outs = mido.get_output_names()
            if outs:
                try:
                    self.out = mido.open_output(outs[0])
                    self.port_name = outs[0]
                    print(f"[Voicer] Virtual port unavailable ({e_virt}); "
                          f"sending to '{outs[0]}'.")
                except Exception as e_real:
                    print(f"[Voicer] Could not open any MIDI output ({e_real}) "
                          f"— MIDI disabled.")
                    self.enabled = False
            else:
                print(f"[Voicer] No MIDI outputs and no virtual-port support "
                      f"({e_virt}) — MIDI disabled. On Windows install loopMIDI "
                      f"and pass --midi-port \"loopMIDI Port\".")
                self.enabled = False

    def set_port(self, name):
        """Switch destination while running. Silences and closes the old port
        first — notes held on a port we are about to drop would hang forever on
        a hardware synth, which has no way to be told otherwise."""
        if not HAVE_MIDI:
            return
        # Resolve before comparing, so a substring ("AudioBox") counts as the
        # port it already names ("AudioBox USB 96") instead of reopening it.
        if name != self.VIRTUAL:
            try:
                name = next((n for n in mido.get_output_names()
                             if name.lower() in n.lower()), name)
            except Exception:
                pass
        if name == self.port_name:
            return
        if self.out is not None:
            try:
                self.all_off_now()
            except Exception:
                pass
            try:
                self.out.close()
            except Exception:
                pass
            self.out = None
        self.enabled = True
        self._open(name)

    def _note_for(self, sy, root):
        """Pitch from vertical position: top of the dish = high, quantized to
        the chosen scale across `octaves`."""
        frac = 1.0 - min(max(sy, 0.0), 1.0)   # invert: y grows downward
        steps = self.octaves * len(self.scale)
        idx = int(round(frac * (steps - 1)))
        octv, deg = divmod(idx, len(self.scale))
        return int(np.clip(root + 12 * octv + self.scale[deg], 0, 127))

    @staticmethod
    def _vel(norm_p):
        return int(np.clip(40 + norm_p * 87, 1, 127))

    def _layer(self, nodes, channel, root):
        if self.out is None:
            return
        current = set()
        births = 0
        active_here = sum(1 for _, ch in self._active.values() if ch == channel)
        for n in nodes:
            mid = n.get("_midi_id")
            if mid is None:
                # Gate births: node must have survived a few frames (not a
                # one-frame flicker) and be strong enough to be drawn, and we
                # cap how many voices sound at once / start per frame.
                if n.get("age", 0) < self.min_age:
                    continue
                if births >= self.births_per_frame or active_here >= self.max_voices:
                    continue
                note = self._note_for(n.get("sy", 0.5), root)
                vel = self._vel(n.get("normP", 0.5))
                self._send(mido.Message("note_on", note=note,
                                        velocity=vel, channel=channel))
                mid = self._next_id
                self._next_id += 1
                n["_midi_id"] = mid
                n["_midi_note"] = note
                self._active[mid] = (note, channel)
                births += 1
                active_here += 1
            current.add(mid)
        # Any voice on this layer whose node is gone → release it.
        for mid, (note, ch) in list(self._active.items()):
            if ch == channel and mid not in current:
                self._send(mido.Message("note_off", note=note,
                                        velocity=0, channel=ch))
                del self._active[mid]

    def update_nodes(self, tracked_h0, tracked_h1):
        """Raw mode: one sustained note per tracked node (no music theory)."""
        if not self.enabled or self.out is None:
            return
        self._layer(tracked_h0, self.channel, self.root)
        self._layer(tracked_h1, self.h1_channel, self.h1_root)

    def _send(self, msg):
        if self.send and self.out is not None:
            try:
                self.out.send(msg)
            except Exception:
                pass
        if msg.type in ("note_on", "note_off"):
            self._log_note(msg.type, msg.note, msg.velocity, msg.channel)

    def _log_note(self, kind, note, velocity, channel):
        """Log note events for offline analysis, port or no port."""
        if self.log_file is None and self._log_path is not None:
            self._open_log()
        if self.log_file is None:
            return
        ev = "off" if (kind == "note_off" or velocity == 0) else "on"
        now = time.time()
        if self._log_t0 is None:
            self._log_t0 = now
        name = f"{_NOTE_NAMES[note % 12]}{note // 12 - 1}"
        try:
            self.log_file.write(
                f"{now - self._log_t0:.3f},{ev},{note},{name},"
                f"{velocity},{channel},{self.log_ctx}\n")
        except Exception:
            pass

    def _voice_msg(self, kind, note=None, velocity=0, channel=0, pitch=None):
        """One message for a keyed voice. Without mido there is nothing to send
        but the note is still logged, so a run with no MIDI stays comparable."""
        if HAVE_MIDI:
            if kind == "pitchwheel":
                self._send(mido.Message(kind, pitch=pitch, channel=channel))
            else:
                self._send(mido.Message(kind, note=note, velocity=velocity,
                                        channel=channel))
        elif kind != "pitchwheel":
            self._log_note(kind, note, velocity, channel)

    def start_log(self, path):
        """Name the note log. It opens on the first note: opening truncates,
        and a run that plays nothing must not wipe the last session's log."""
        self._log_path = path

    def _open_log(self):
        path, self._log_path = self._log_path, None
        try:
            self.log_file = open(path, "w")
            self.log_file.write(
                "elapsed_s,event,note,name,velocity,channel,context\n")
            print(f"[Voicer] Logging notes to {path}")
        except Exception as e:
            print(f"[Voicer] could not open note log ({e})")
            self.log_file = None

    def test_chord(self):
        """Play a short C-major chord on demand — proves the synth is hearing
        this port, independent of the camera/pattern. Routes through voice_on so
        it spreads across MPE channels when just/MPE is on (a valid test for an
        MPE synth). Non-blocking: a timer releases the notes."""
        if not self.can_sound:
            return
        notes = [60, 64, 67, 72]      # C major, clearly audible register
        keys = [("test", i) for i in range(len(notes))]
        for k, n in zip(keys, notes):
            self.voice_on(k, float(n), 100)

        def _release():
            for k in keys:
                self.voice_off(k)
        threading.Timer(0.8, _release).start()

    # ── Keyed voices with optional MPE + just intonation ──
    # Any layer (loop conductor, poly voices) drives sound through voice_on/off
    # keyed by a stable id. With `just` on, each key gets its OWN member channel
    # (2…16) carrying its own pitch bend, so (a) a synth in MPE mode plays the
    # whole chord instead of one note per channel, and (b) fractional note
    # values sound the exact just-intonation ratios.

    def _alloc_channel(self, key):
        if key in self._voice_ch:
            return self._voice_ch[key]
        ch = self._free_ch.pop() if self._free_ch else (1 + (abs(hash(key)) % 15))
        self._voice_ch[key] = ch
        return ch

    def voice_on(self, key, note_float, velocity):
        """Sound `note_float` (fractional MIDI) for voice `key`. In just/MPE mode
        it lands on the key's own channel with pitch bend for the cents. The
        synth gets `note_float` before any of that rounding."""
        vel = int(np.clip(velocity, 1, 127))
        if self.synth is not None:
            self.synth.voice_on(key, note_float, vel)
        if self.just:
            ch = self._alloc_channel(key)
            base = int(np.clip(round(note_float), 0, 127))
            cents = note_float - base
            bend = int(np.clip(cents / max(self.bend_range, 0.01) * 8191, -8191, 8191))
            if key in self._voice_note:
                self._voice_msg("note_off", self._voice_note[key], 0, ch)
            self._voice_msg("pitchwheel", channel=ch, pitch=bend)
            self._voice_msg("note_on", base, vel, ch)
            self._voice_note[key] = base
        else:
            ch = self.channel
            base = int(np.clip(round(note_float), 0, 127))
            if key in self._voice_note:
                self._voice_msg("note_off", self._voice_note[key], 0,
                                self._voice_ch.get(key, ch))
            self._voice_msg("note_on", base, vel, ch)
            self._voice_note[key] = base
            self._voice_ch[key] = ch

    def voice_off(self, key):
        if self.synth is not None:
            self.synth.voice_off(key)
        ch = self._voice_ch.get(key, self.channel)
        if key in self._voice_note:
            self._voice_msg("note_off", self._voice_note[key], 0, ch)
            del self._voice_note[key]
        c = self._voice_ch.pop(key, None)
        if c is not None and 1 <= c <= 15 and c not in self._free_ch:
            self._free_ch.append(c)

    def voices_all_off(self):
        for key in list(self._voice_note.keys()):
            self.voice_off(key)
        self._free_ch = list(range(1, 16))
        if self.synth is not None:
            self.synth.all_off()

    def midi_all_off(self):
        """Silence the port only: Send MIDI going off must not cut the synth,
        which is still playing the same voices. They stay on the books, so a
        later voice_off works; the port simply no longer hears it."""
        if self.out is None:
            return
        msgs = [mido.Message("note_off", note=note, velocity=0, channel=ch)
                for note, ch in self._active.values()]
        self._active.clear()
        msgs += [mido.Message("note_off", note=note, velocity=0,
                              channel=self._voice_ch.get(key, self.channel))
                 for key, note in self._voice_note.items()]
        msgs += [mido.Message("control_change", control=123, value=0, channel=ch)
                 for ch in range(16)]
        for msg in msgs:
            try:
                self.out.send(msg)
            except Exception:
                pass

    def all_off_now(self):
        """Release every voice and send all-notes-off, but keep the port open
        (used by the Panic button / mode switches). Silence reaches the port
        whatever Send says: Panic is for a stuck note, and Send may be why."""
        was, self.send = self.send, True
        if self.out is not None:
            for mid, (note, ch) in list(self._active.items()):
                self._send(mido.Message("note_off", note=note, velocity=0, channel=ch))
        self._active.clear()
        self.voices_all_off()
        if self.out is not None:
            for ch in list(range(16)):
                self._send(mido.Message("control_change", control=123, value=0, channel=ch))
        self.send = was

    def close(self):
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        if self.out is None:
            return
        self.all_off_now()
        try:
            self.out.close()
        except Exception:
            pass
        self.out = None


# ──────────────────────────────────────────────────────────────────────────────
#  Music theory — the space of *coherent* moves
# ──────────────────────────────────────────────────────────────────────────────
#
# Ported from the cymAGIc Swift app (HarmonyGrammar + HypergraphComposer). The
# cymatics never chooses raw notes — it selects among grammatical moves, so the
# output is always musical while the WATER decides which grammatical thing
# happens (so the water composes). A key, its diatonic chords, each chord's
# functional tension, and smooth voice-leading between them.

class HarmonyGrammar:
    """A key + its diatonic chords, functional tensions, and voice-leading."""

    # degrees = scale semitone offsets; tension = functional pull of the triad
    # on each degree (0 = rest/tonic … 1 = maximum tension/leading).
    MODES = {
        #                I     ii    iii   IV    V     vi    vii°
        "major":  ([0, 2, 4, 5, 7, 9, 11],
                   [0.00, 0.50, 0.35, 0.45, 0.85, 0.20, 1.00]),
        "minor":  ([0, 2, 3, 5, 7, 8, 10],
                   [0.00, 0.65, 0.30, 0.50, 0.75, 0.25, 0.55]),
        "dorian": ([0, 2, 3, 5, 7, 9, 10],
                   [0.00, 0.45, 0.40, 0.60, 0.55, 0.35, 0.70]),
    }

    def __init__(self, tonic=45, mode="minor"):
        self.tonic = int(tonic)
        self.degrees, self.tensions = self.MODES.get(mode, self.MODES["minor"])

    def chord_tones(self, degree, extensions):
        """Diatonic chord on `degree`, stacking thirds. extensions: +1 = 7th,
        +2 = 9th."""
        n = len(self.degrees)
        offsets = [0, 2, 4]
        if extensions >= 1:
            offsets.append(6)
        if extensions >= 2:
            offsets.append(8)
        tones = []
        for off in offsets:
            idx = degree + off
            octave = idx // n
            tones.append(self.tonic + octave * 12 + self.degrees[idx % n])
        return tones

    def tension(self, degree):
        return self.tensions[degree % len(self.degrees)]

    def voice_lead(self, previous, target_tones, center):
        """Place each target pitch-class in the octave that moves least from the
        previous chord — the rule that makes chords connect instead of jump."""
        result = []
        for tone in target_tones:
            pc = ((tone % 12) + 12) % 12
            best, best_cost = center, float("inf")
            for octave in range(-1, 10):
                cand = octave * 12 + pc
                if cand < 24 or cand > 96:
                    continue
                to_prev = min((abs(p - cand) for p in previous),
                              default=abs(cand - center))
                cost = to_prev + abs(cand - center) * 0.15
                if cost < best_cost:
                    best_cost, best = cost, cand
            result.append(best)
        return result


class HypergraphComposer:
    """Reads the cymatic hypergraph and lets the water choose a chord *within*
    the grammar. Theory guarantees coherence; the dish decides what happens.

      • mesh regularity (crystalline order) → harmonic tension target
        (a crystal lattice rests on the tonic; chaos wants the dominant)
      • angular centroid of the mesh          → the root among that tension band
      • triangle count                        → chord density (triad→7th→9th)
      • a drop in regularity (Faraday break)  → an early chord change

    Each chord is voiced with least motion from the last, so it develops.
    Self-clocked at `step_ms`, so notes flow on the water's own timing.
    """

    ROMAN = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]

    def __init__(self, voicer, channel=0, mode="minor", tonic=45,
                 register_center=60, step_ms=1200.0, responsiveness=0.6):
        self.voicer = voicer
        self.channel = int(channel) & 0x0F
        self.mode = mode
        self.tonic = int(tonic)
        self.register_center = int(register_center)
        self.step_ms = float(step_ms)
        self.responsiveness = float(responsiveness)

        self.held = {}                 # slot -> note
        self._last_step = 0.0
        self._prev_reg = 0.0
        self._reg_ema = 0.0
        self.current_notes = []
        self.roman = "—"
        self.tension_target = 0.0

    @property
    def enabled(self):
        return self.voicer.enabled and self.voicer.out is not None

    def update(self, regularity, n_triangles, points, n1, energy):
        if not self.enabled:
            return
        now = time.time() * 1000.0
        self._reg_ema = self._reg_ema * 0.8 + float(regularity) * 0.2
        transition = (self._prev_reg - self._reg_ema) > 0.08   # crystal broke up
        self._prev_reg = self._reg_ema

        elapsed = now - self._last_step
        if not (elapsed >= self.step_ms or
                (transition and elapsed >= self.step_ms * 0.4)):
            return
        self._last_step = now

        # Disorder → tension target. Crystalline rests; chaos tenses.
        disorder = 1.0 - self._reg_ema
        target = min(1.0, max(0.0,
                    0.5 + (disorder - 0.5) * (1.0 + self.responsiveness * 2.0)))
        self.tension_target = target

        g = HarmonyGrammar(tonic=self.tonic, mode=self.mode)
        n = len(g.degrees)

        # Degrees whose function matches the target tension; the mesh's angular
        # centroid picks among the closest three, so the water chooses the root.
        ranked = sorted(range(n), key=lambda d: abs(g.tension(d) - target))
        topk = ranked[:3]
        ang = self._mesh_angle(points)
        degree = topk[min(int(ang * len(topk)), len(topk) - 1)]
        self.roman = self.ROMAN[degree] if degree < len(self.ROMAN) else str(degree)

        ext = 2 if n_triangles >= 14 else (1 if n_triangles >= 7 else 0)
        tones = g.chord_tones(degree, ext)
        voicing = g.voice_lead(list(self.held.values()), tones,
                               self.register_center)
        self._emit(voicing, energy)
        self.current_notes = voicing

    @staticmethod
    def _mesh_angle(points):
        """Direction of the mesh's center-of-mass from the dish centre, 0…1.
        points are normalized [0,1]; centre them on (0.5, 0.5) so the angle
        spans the whole dish (which side the pattern's energy leans)."""
        if points is None or len(points) == 0:
            return 0.5
        pts = np.asarray(points, dtype=float)
        sx = float(np.mean(pts[:, 0])) - 0.5
        sy = float(np.mean(pts[:, 1])) - 0.5
        a = np.arctan2(sy, sx) / (2 * np.pi)
        return float(a - np.floor(a))

    def _emit(self, voicing, energy):
        vel = int(min(max(float(energy) * 60 + 45, 1), 127))
        for slot, note in enumerate(voicing):
            nn = int(min(max(note, 0), 127))
            if self.held.get(slot) != nn:
                if slot in self.held:
                    self._send("note_off", self.held[slot], 0)
                self._send("note_on", nn, vel)
                self.held[slot] = nn
        for slot in [s for s in self.held if s >= len(voicing)]:
            self._send("note_off", self.held[slot], 0)
            del self.held[slot]

    def _send(self, kind, note, vel):
        self.voicer._send(mido.Message(kind, note=int(note),
                                       velocity=int(vel), channel=self.channel))

    def all_off(self):
        if self.voicer.out is None:
            return
        for slot, note in list(self.held.items()):
            self._send("note_off", note, 0)
        self.held.clear()
        self.current_notes = []


# ──────────────────────────────────────────────────────────────────────────────
#  Cymagic geometric composition — the pattern's shape IS the chord
# ──────────────────────────────────────────────────────────────────────────────
#
# Music is geometry on a circle. Inscribe a shape in the 12-note circle and the
# shape IS the chord; its symmetry is its tension. A tritone is a line across the
# circle; an equilateral triangle is an augmented chord that "wants to scalene"
# to resolve; a square is a diminished chord. Rotate the star and the chromatic
# circle becomes the circle of fifths.
#
# The dish is also a circle, and the cymatic pattern is literally geometry
# inscribed in it — the mesh vertices sit at angles around the centre, an n-fold
# pattern is an n-gon. So we project the vertex angles onto the pitch circle: the
# shape the water draws becomes the chord, symmetry becomes tension, and the
# pattern deforming becomes the resolution.

class PitchCircle:
    """Angle↔pitch-class on the 12-note circle, shape symmetry, and the
    nearest-consonant resolver. Two orderings:

      chromatic — angle→semitone         (dish neighbours are half-steps)
      fifths    — angle→fifth, "rotate   (dish neighbours a 5th apart —
                  the star" (i·7 mod 12)   consonant, tonal)
    """

    # Consonant landing chords as pitch-class offsets from a root. A symmetric
    # (tense) shape resolves to whichever of these is the least circular move.
    CONSONANT = {
        "maj":  [0, 4, 7],
        "min":  [0, 3, 7],
        "dom7": [0, 4, 7, 10],
        "sus4": [0, 5, 7],
        "maj7": [0, 4, 7, 11],
    }

    def __init__(self, ordering="fifths", tonic_pc=9):
        self.ordering = ordering
        self.tonic_pc = tonic_pc % 12

    def index_to_pc(self, i):
        i %= 12
        return (i * 7) % 12 if self.ordering == "fifths" else i

    def pc_to_index(self, pc):
        """Inverse of index_to_pc: which dish-angle bin a pitch class lives in.
        (7 is its own inverse mod 12, so fifths just applies ×7 again.)"""
        pc %= 12
        return (pc * 7) % 12 if self.ordering == "fifths" else pc

    def pc_to_dish_angle(self, pc):
        """Dish angle (radians) a pitch class maps to — where on the dish its
        note is coming from."""
        return self.pc_to_index(pc) / 12.0 * 2 * np.pi

    @staticmethod
    def circ_dist(a, b):
        """Shortest distance between two pitch classes around the octave (0..6).
        'You can only go halfway into the octave.'"""
        d = abs((a - b) % 12)
        return min(d, 12 - d)

    def angle_histogram(self, angles, weights):
        """12-bin weighted histogram of vertex angles → pitch-class weights."""
        hist = np.zeros(12)
        for a, w in zip(angles, weights):
            i = int(round((a % (2 * np.pi)) / (2 * np.pi) * 12)) % 12
            hist[self.index_to_pc(i)] += w
        return hist

    @staticmethod
    def dominant_fold(hist):
        """Dominant rotational order n (1..6) via the DFT of the pc histogram —
        the angular symmetry order. A 3-fold pattern peaks at n=3 (triangle)."""
        if hist.sum() <= 0:
            return 0
        spec = np.abs(np.fft.rfft(hist))
        if len(spec) <= 1:
            return 0
        return int(np.argmax(spec[1:7]) + 1)

    def shape_from_hist(self, hist, k):
        """Top-k pitch classes by weight = the inscribed shape S."""
        if hist.sum() <= 0:
            return []
        order = list(np.argsort(hist)[::-1])
        return sorted(int(p) for p in order[:k] if hist[p] > 0)

    @staticmethod
    def evenness(shape):
        """Gap-evenness E of a pitch-class set, 0..1. Perfectly even sets
        (tritone {0,6}, aug {0,4,8}, dim {0,3,6,9}) → E≈1 = maximal tension /
        'liminal'. Scalene/isosceles → E<1 = already resolving."""
        k = len(shape)
        if k < 2:
            return 0.0
        s = sorted(shape)
        gaps = [(s[(i + 1) % k] - s[i]) % 12 for i in range(k)]
        gaps = [g if g > 0 else 12 for g in gaps]  # a doubled pc → full turn
        mean = sum(gaps) / k
        if mean <= 0:
            return 0.0
        std = (sum((g - mean) ** 2 for g in gaps) / k) ** 0.5
        return float(max(0.0, 1.0 - std / mean))

    def nearest_consonant(self, shape):
        """The consonant chord (root+quality from the tonic key) reachable with
        the least total circular voice motion from `shape`."""
        best_pcs, best_cost = None, float("inf")
        for root_off in range(12):
            root = (self.tonic_pc + root_off) % 12
            for offs in self.CONSONANT.values():
                pcs = [(root + o) % 12 for o in offs]
                # match each shape tone to its nearest target tone
                cost = sum(min(self.circ_dist(sp, t) for t in pcs) for sp in shape)
                cost += 1.5 * abs(len(pcs) - len(shape))  # prefer similar size
                if cost < best_cost:
                    best_cost, best_pcs = cost, pcs
        return best_pcs or list(shape)

    def resolve(self, shape, amount):
        """Blend `shape` toward its nearest consonant chord by `amount` (0..1):
        each tone steps up to `round(amount·dist)` semitones along the shortest
        arc. amount 0 = play the raw shape, 1 = the consonant landing chord."""
        if amount <= 0.001 or len(shape) < 2:
            return list(shape)
        target = self.nearest_consonant(shape)
        out = []
        for sp in shape:
            t = min(target, key=lambda tt: self.circ_dist(sp, tt))
            d = (t - sp) % 12
            if d > 6:
                d -= 12                       # signed shortest arc
            step = int(round(amount * d))
            out.append((sp + step) % 12)
        return out


class GeometricComposer:
    """The Cymagic geometric composer: reads the pattern's inscribed shape and
    voices it, letting the shape's symmetry drive tension and its deformation
    drive resolution. Same self-clocked skeleton as HypergraphComposer, reusing
    the voicer's MIDI port.
    """

    def __init__(self, voicer, channel=0, ordering="fifths", tonic=45,
                 register_center=60, step_ms=1200.0, symmetry_thresh=0.75,
                 responsiveness=0.6, comma=False):
        self.voicer = voicer
        self.channel = int(channel) & 0x0F
        self.circle = PitchCircle(ordering=ordering, tonic_pc=int(tonic) % 12)
        self.tonic = int(tonic)
        self.register_center = int(register_center)
        self.step_ms = float(step_ms)
        self.symmetry_thresh = float(symmetry_thresh)
        self.responsiveness = float(responsiveness)
        self.comma = bool(comma)

        self.held = {}                 # slot -> note
        self._last_step = 0.0
        self._reg_ema = 0.0
        self._prev_reg = 0.0
        self._even_dwell = 0.0         # seconds the shape has stayed symmetric
        self._last_time = time.time()
        self.current_notes = []
        self.fold = 0
        self.evenness = 0.0
        self.label = "—"
        # Where the current notes sit on the dish (for the hypergraph overlay):
        # normalized [0,1] positions + pitch-class info.
        self.music_marks = []
        self.played_pcs = set()
        self.root_pc = int(tonic) % 12

    @property
    def enabled(self):
        return self.voicer.enabled and self.voicer.out is not None

    _MARK_R = 0.46      # rim radius (normalized) the note markers sit at

    def _build_marks(self, played_pcs, root_pc):
        """Map each sounding pitch class back to its dish angle → a marker
        position, so the panel can show where each note comes from."""
        pcs = sorted(set(int(p) % 12 for p in played_pcs))
        marks = []
        for pc in pcs:
            a = self.circle.pc_to_dish_angle(pc)
            marks.append({"nx": 0.5 + self._MARK_R * np.cos(a),
                          "ny": 0.5 + self._MARK_R * np.sin(a),
                          "pc": pc, "name": _NOTE_NAMES[pc],
                          "root": pc == root_pc % 12})
        self.music_marks = marks
        self.played_pcs = set(pcs)
        self.root_pc = int(root_pc) % 12

    def update(self, vertices, regularity, n_triangles, energy):
        """vertices: list of (nx, ny, weight) with coords normalized to [0,1]."""
        if not self.enabled:
            return
        now = time.time()
        now_ms = now * 1000.0
        self._reg_ema = self._reg_ema * 0.8 + float(regularity) * 0.2
        transition = (self._prev_reg - self._reg_ema) > 0.08   # crystal broke up
        self._prev_reg = self._reg_ema

        elapsed = now_ms - self._last_step
        if not (elapsed >= self.step_ms or
                (transition and elapsed >= self.step_ms * 0.4)):
            return
        dt = now - self._last_time
        self._last_time = now
        self._last_step = now_ms

        # ── Read the shape the water draws on the pitch circle ──
        angles, weights, cx, cy = [], [], 0.0, 0.0
        for (nx, ny, w) in vertices:
            dx, dy = nx - 0.5, ny - 0.5
            if dx * dx + dy * dy < 1e-6:
                continue
            angles.append(np.arctan2(dy, dx))
            weights.append(max(w, 1e-3))
            cx += dx * w; cy += dy * w

        if not angles:
            # No pattern — rest on the tonic so there's always something sounding.
            self.fold, self.evenness, self.label = 0, 0.0, "rest"
            self._emit([self.tonic], energy)
            self.current_notes = list(self.held.values())
            self._build_marks([self.circle.tonic_pc], self.circle.tonic_pc)
            return

        hist = self.circle.angle_histogram(angles, weights)
        self.fold = self.circle.dominant_fold(hist)
        # Chord density: the fold (n-gon) seeds it, nudged by mesh richness.
        k = self.fold if self.fold >= 2 else 3
        if n_triangles >= 14:
            k += 1
        k = int(min(5, max(2, k)))
        shape = self.circle.shape_from_hist(hist, k)
        if len(shape) < 2:
            shape = [self.circle.tonic_pc, (self.circle.tonic_pc + 7) % 12]

        # ── Symmetry = tension. Even shape → resolve toward a triad ──
        E = self.circle.evenness(shape)
        # The shape's own geometry dominates (the video's point: these shapes are
        # tense by their form alone); mesh regularity just lightly corroborates.
        E = 0.8 * E + 0.2 * self._reg_ema
        self.evenness = E
        if E >= self.symmetry_thresh:
            self._even_dwell += dt
        else:
            self._even_dwell = 0.0

        # A symmetric shape "wants to" resolve, and does so more the longer it
        # persists (dwell) — aug wants to scalene, tritone wants to bend.
        pull = 0.0
        if E >= self.symmetry_thresh:
            over = (E - self.symmetry_thresh) / max(1e-6, 1 - self.symmetry_thresh)
            dwell_f = min(1.0, self._even_dwell / max(0.1, self.step_ms / 1000.0 * 2))
            pull = min(1.0, (0.35 + 0.65 * dwell_f) * over
                       * (0.5 + self.responsiveness))
        played = self.circle.resolve(shape, pull)

        resolving = pull > 0.05
        self.label = (f"{_shape_name(shape)}"
                      + (f"->{_shape_name(played)}" if resolving else ""))

        # Root/register from the shape's angular centroid.
        ang = (np.arctan2(cy, cx) / (2 * np.pi)) % 1.0
        base = self.register_center - 6 + int(ang * 12)
        voicing = self._voice_lead(played, base)
        self._emit(voicing, energy)
        self.current_notes = voicing
        # Root = played tone nearest the centroid angle (the water's chosen root).
        root_pc = min(played, key=lambda pc: self.circle.circ_dist(
            pc, self.circle.index_to_pc(int(round(ang * 12))))) if played else 0
        self._build_marks(played, root_pc)

    def _voice_lead(self, pcs, center):
        """Place each pitch class in the octave nearest the previous voices,
        using circular pc distance as the tie-breaker for the register centre."""
        prev = list(self.held.values())
        out = []
        for pc in pcs:
            pc %= 12
            best, best_cost = center, float("inf")
            for octave in range(-1, 10):
                cand = octave * 12 + pc
                if cand < 24 or cand > 96:
                    continue
                to_prev = min((abs(p - cand) for p in prev),
                              default=abs(cand - center))
                cost = to_prev + abs(cand - center) * 0.15
                if cost < best_cost:
                    best_cost, best = cost, cand
            out.append(best)
        return out

    def _emit(self, voicing, energy):
        vel = int(min(max(float(energy) * 60 + 45, 1), 127))
        for slot, note in enumerate(voicing):
            nn = int(min(max(note, 0), 127))
            if self.held.get(slot) != nn:
                if slot in self.held:
                    self._send("note_off", self.held[slot], 0)
                self._send("note_on", nn, vel)
                if self.comma:
                    self._apply_comma(nn)
                self.held[slot] = nn
        for slot in [s for s in self.held if s >= len(voicing)]:
            self._send("note_off", self.held[slot], 0)
            del self.held[slot]

    def _apply_comma(self, note):
        """Optional micro-detune along the fifths spiral (Pythagorean comma):
        ~+2 cents per fifth from the tonic, as a small channel pitch bend."""
        fifths = ((note - self.tonic) * 7) % 12    # steps around the spiral
        cents = ((fifths + 6) % 12 - 6) * 1.955     # signed, ~±12 cents
        bend = int(max(-8192, min(8191, cents / 200.0 * 8192)))
        self.voicer._send(mido.Message("pitchwheel", pitch=bend,
                                       channel=self.channel))

    def _send(self, kind, note, vel):
        self.voicer._send(mido.Message(kind, note=int(note),
                                       velocity=int(vel), channel=self.channel))

    def all_off(self):
        if self.voicer.out is None:
            return
        for slot, note in list(self.held.items()):
            self._send("note_off", note, 0)
        self.held.clear()
        self.current_notes = []


# Recognisable names for the inscribed shapes, for the status readout.
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G",
               "G#", "A", "A#", "B"]

_SHAPE_NAMES = {
    (0, 6): "tritone",
    (0, 4, 8): "aug", (0, 3, 6): "dim", (0, 4, 7): "maj", (0, 3, 7): "min",
    (0, 3, 6, 9): "dim7", (0, 4, 7, 10): "dom7", (0, 4, 7, 11): "maj7",
    (0, 2, 4, 6, 8): "whole",
}


def _shape_name(pcs):
    """Name a pitch-class set by its interval pattern (rotation-invariant)."""
    s = sorted(set(p % 12 for p in pcs))
    if len(s) < 2:
        return "unison"
    for rot in range(len(s)):
        base = s[rot]
        pat = tuple(sorted((p - base) % 12 for p in s))
        if pat in _SHAPE_NAMES:
            return _SHAPE_NAMES[pat]
    return f"{len(s)}-tone"


# 5-limit just-intonation cents for each semitone interval — used when `just`
# is on so a chord's intervals ring pure (beatless) instead of tempered.
_JUST_CENTS = [0.0, 111.73, 203.91, 315.64, 386.31, 498.04,
               590.22, 701.96, 813.69, 884.36, 996.09, 1088.27]


def _just_note_float(note, root):
    """Retune `note` to just intonation relative to `root`: the octave stays,
    the interval-in-octave snaps to its pure ratio. Returns fractional MIDI."""
    interval = int(note) - int(root)
    octave, ic = divmod(interval, 12)
    return root + 12 * octave + _JUST_CENTS[ic] / 100.0


# ──────────────────────────────────────────────────────────────────────────────
#  Loop conductor — the β₁ cells (the circles) drive the music
# ──────────────────────────────────────────────────────────────────────────────
#
# Port of the Swift LoopVoicer. Each enclosed loop of the pattern — the little
# circles blinking in and out of the Voronoi graph — holds a sustained note:
# pitch from where it sits (angle → scale degree, radius → octave, inner cells
# high / rim low), velocity from its persistence, sustained while the loop lives
# and released when it dies. A still, rich foam therefore sounds as a full held
# chord, and the pattern morphing is heard as the chord re-voicing itself as
# loops are born and merge. The loops conduct.
#
# tracked_h1 already matches loops frame-to-frame with a fade life, so a loop
# flickering out for a few frames sustains its note instead of stuttering.

class LoopConductor:
    def __init__(self, voicer, root=48, scale="minor", radius_octaves=3,
                 max_voices=12, min_age=1):
        self.voicer = voicer
        self.root = int(root)
        self.scale = HypergraphVoicer.SCALES.get(scale, HypergraphVoicer.SCALES["minor"])
        self.scale_name = scale
        self.radius_octaves = float(radius_octaves)
        self.max_voices = int(max_voices)
        self.min_age = int(min_age)
        self._active = {}       # key -> note
        self._next = 1
        # Same flicker-into-sustain grace as HarmonicVoicer: loops drop in and
        # out of the strongest-N set constantly, and releasing on the first
        # missing frame turns that into a stream of retriggers.
        self._missing = {}
        self.grace_ms = 300.0
        self.sounding = 0

    @property
    def enabled(self):
        return self.voicer.can_sound

    def set_scale(self, name):
        self.scale = HypergraphVoicer.SCALES.get(name, self.scale)
        self.scale_name = name

    def _note_for(self, t):
        """angle → scale degree, radius → octave. Cells around a ring
        arpeggiate through the scale; inner cells sit octaves above rim cells."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        theta = np.arctan2(dy, dx) % (2 * np.pi)
        r = min(1.0, 2.0 * np.hypot(dx, dy))       # 0 centre … 1 rim
        s = len(self.scale)
        degree = min(int(theta / (2 * np.pi) * s), s - 1)
        octave = int(round((1 - r) * self.radius_octaves))
        index = octave * s + degree
        pc = self.scale[index % s]
        note = self.root + 12 * (index // s) + pc
        return int(np.clip(note, 0, 127))

    @staticmethod
    def _vel(t):
        p = t.get("persistence", t.get("normP", 0.4))
        return int(np.clip(p * 280 + 35, 1, 127))

    def update(self, tracked_h1, dt=0.033):
        if not self.enabled:
            return
        alive = [t for t in tracked_h1 if t.get("life", 0) > 0]
        # Strongest loops win the available voices.
        alive.sort(key=lambda t: -t.get("persistence", t.get("normP", 0.0)))
        top = alive[:self.max_voices]

        current = set()
        for t in top:
            if t.get("age", 0) < self.min_age:
                continue
            note = self._note_for(t)
            key = t.get("_cond_key")
            if key is None:
                key = ("loop", self._next)
                self._next += 1
                t["_cond_key"] = key
            if key not in self._active:                 # new loop → new note
                self._voice_on(key, note, self._vel(t))
                self._active[key] = note
            elif self._active[key] != note:             # loop drifted → re-voice
                self.voicer.voice_off(key)
                self._voice_on(key, note, self._vel(t))
                self._active[key] = note
            current.add(key)

        # Loops that died or fell out of the top → release, after the grace.
        for key in list(self._active):
            if key in current:
                self._missing.pop(key, None)
                continue
            gone = self._missing.get(key, 0.0) + dt * 1000.0
            self._missing[key] = gone
            if gone >= self.grace_ms:
                self.voicer.voice_off(key)
                del self._active[key]
                self._missing.pop(key, None)
        self.sounding = len(self._active)

    def _voice_on(self, key, note, vel):
        nf = _just_note_float(note, self.root) if self.voicer.just else float(note)
        self.voicer.voice_on(key, nf, vel)

    def all_off(self):
        for key in list(self._active):
            self.voicer.voice_off(key)
        self._active.clear()
        self.sounding = 0


# ──────────────────────────────────────────────────────────────────────────────
#  Neural harmonic voicer — developing music from a standing (still) pattern
# ──────────────────────────────────────────────────────────────────────────────
#
# Every other mode maps position -> note with a PURE FUNCTION (angle picks the
# scale degree, radius the octave). That is why a good resonance sounds boring:
# a standing wave is by definition not moving, so a pure function of it returns
# the same notes forever. Stable pattern -> frozen music.
#
# The fix is two independent pieces:
#
#   1. STATE. A memoryless map cannot vary under constant input; a recurrent one
#      can. ReservoirNet is an untrained echo-state network whose internal state
#      keeps drifting even when the dish is perfectly still, so the music keeps
#      developing. Random weights, no training, no labels — the water steers a
#      dynamical system rather than indexing a table.
#
#   2. HARMONY BY CONSTRUCTION. The network never picks MIDI notes. It picks a
#      harmonic FIELD (a consonant chord) and the voices are drawn from that
#      field, so "in tune with each other" is structural rather than hoped for.
#      The reservoir and the water only choose WHICH chord.
#
# Plus an explicit anti-repetition memory: pitch classes played recently are
# penalised, which is the direct cure for "the same notes over and over".

class MusicalGrid:
    """The frequencies worth searching, if what you want is an instrument.

    A linear 1 Hz sweep spends most of its time on frequencies that are of no
    musical use even if the dish resonates there, and whether anything it finds
    lands on a usable interval is luck. This grid is the other way round: it
    proposes only frequencies that are in just-intonation relationships with a
    tonic, so every resonance the finder locks is, by construction, in tune
    with every other one.

    The tonic is anchored to the dish's OWN strongest measured mode by default,
    not to a concert pitch. The point is not to make the dish play A=440; it is
    to make the modes it already has line up into a scale — and on this rig
    28.0 and 42.0 Hz were already a 3:2, so the lattice is close to one the
    water is happy to sit on.

    This narrows the search, and that is a real trade: a strong resonance
    sitting between two grid points will be missed. Keep the linear sweep for
    surveying an unfamiliar dish; use this once you know roughly where its
    modes are and you want them tuned.
    """

    # Just ratios within the octave. Small whole numbers, because those are the
    # ones that sound consonant AND the ones a physical resonator is most
    # likely to actually have.
    RATIOS = [(1, 1), (16, 15), (9, 8), (6, 5), (5, 4), (4, 3),
              (7, 5), (3, 2), (8, 5), (5, 3), (7, 4), (15, 8)]

    def __init__(self, tonic=40.0, ratios=None):
        self.tonic = float(tonic)
        self.ratios = list(ratios or self.RATIOS)

    @classmethod
    def from_scale(cls, scale, fallback=40.0):
        """Anchor to the dish's strongest measured mode, so the lattice is
        built on a frequency the water is already known to like."""
        tonic = scale.tonic[0] if (scale and scale.ready and scale.tonic) \
            else fallback
        return cls(tonic)

    def targets(self, lo, hi):
        """Every grid frequency in [lo, hi], across as many octaves as fit."""
        out = set()
        for num, den in self.ratios:
            f = self.tonic * num / den
            while f > lo:
                f /= 2.0
            while f <= hi:
                if f >= lo:
                    out.add(round(f, 2))
                f *= 2.0
        return sorted(out)

    def snap(self, freq, lo, hi):
        """Nearest grid frequency — for steering a search that proposed an
        arbitrary one."""
        t = self.targets(lo, hi)
        return min(t, key=lambda g: abs(g - freq)) if t else float(freq)

    def next_after(self, freq, lo, hi):
        """The next grid point above `freq`, wrapping at the top."""
        t = self.targets(lo, hi)
        if not t:
            return float(lo)
        for g in t:
            if g > freq + 1e-6:
                return g
        return t[0]

    def label(self, freq):
        """Which interval this frequency is, relative to the tonic."""
        if freq <= 0 or self.tonic <= 0:
            return "?"
        r = freq / self.tonic
        octs = 0
        while r < 1.0 - 1e-9:
            r *= 2.0; octs -= 1
        while r >= 2.0 - 1e-9:
            r /= 2.0; octs += 1
        num, den = min(self.ratios,
                       key=lambda nd: abs(1200 * np.log2(r / (nd[0] / nd[1]))))
        cents = 1200 * np.log2(r / (num / den))
        return f"{num}:{den}{'' if not octs else f'{octs:+d}oct'} ({cents:+.0f}c)"


# ──────────────────────────────────────────────────────────────────────────────
#  Dish geometry — the dish's size, read off the pattern and the frequency
# ──────────────────────────────────────────────────────────────────────────────

FARADAY_SIGMA_RHO = 0.0728 / 1000.0   # clean water: surface tension / density, m^3/s^2
FARADAY_G = 9.81


def faraday_wavelength_mm(drive_hz, depth_mm=None, sigma_rho=FARADAY_SIGMA_RHO):
    """The Faraday wavelength (mm) for a drive at `drive_hz`. The surface
    answers at HALF the drive, and the capillary-gravity dispersion relation
        (g k + (sigma/rho) k^3) tanh(k h) = omega^2,   omega = 2 pi (f/2)
    turns that into a wavenumber. `depth_mm` None = deep water (tanh -> 1),
    within a few percent at 45 Hz and up for anything past ~3 mm. At the
    rig's frequencies 70-90% of the restoring force is surface tension, so
    the water carries its own ruler (60 Hz -> 8.6 mm, 90 Hz -> 6.4 mm)."""
    w2 = (math.pi * float(drive_hz)) ** 2
    h = float(depth_mm) / 1000.0 if depth_mm else None

    def resid(k):
        return (FARADAY_G * k + sigma_rho * k ** 3) * (math.tanh(k * h) if h else 1.0) - w2

    lo, hi = 1e-3, 1e6                     # bisection in log k: resid is monotone
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if resid(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.0 + 1e-12:
            break
    return 2000.0 * math.pi / math.sqrt(lo * hi)


class DishGeometry:
    """The dish's radius, inferred from the pattern and the frequency.

    Frequency gives the wavelength in millimetres (`faraday_wavelength_mm`);
    the pattern gives it in pixels; the mask gives the dish's radius in
    pixels. So

        R_mm = R_px * lambda_mm / lambda_px

    The pixel wavelength comes from the RADIAL POWER SPECTRUM of the masked
    crop, not from the cells: the spectrum's ring sits at the wave's own
    wavenumber whatever the pattern (stripes, squares, hexagons) and
    whichever way the lamp makes it bright or dark, so it measures exactly
    what the dispersion relation predicts. (Spacing between H0 cells was
    tried first and read 6-16% short on a clean lattice: the persistence
    code recovers a cell's position by matching its birth VALUE, and in a
    lattice every cell is nearly the same depth. It is kept as a
    diagnostic.) The one fudge left is `c`, 1 by default: a ruler (`calibrate`)
    sets it once if the optics put a harmonic ahead of the fundamental, or
    the mask is not on the inner wall. The test that needs no ruler at all:
    R must come out the same at every frequency, because lambda_px has to
    follow lambda(f). The spread across frequencies is that test.

    Beside it, the packing number -- inner cells x cell spacing^2 / (inner
    radius)^2 -- a rough view of what the persistence saw (in theory ~3.6 a
    hexagonal lattice, ~3.1 squares, ~2.4 the honeycomb of gaps between
    hexagons; the position bias above pulls it low, so read it as a trend,
    never as the measurement).

    Observed on every TDA update, summarised once per ANSWER (the dish's
    cadence, not a clock), one CSV row per answer, appended across sessions
    so dishes can be compared. Only formed, note-free, resolved answers go
    into the estimate."""

    INNER = 0.85          # measure inside this fraction of the mask (the rim has meniscus artefacts)
    STRONG = 0.25         # a cell counts if its persistence is >= this fraction of the 90th percentile in the mask
    MIN_CELLS = 6
    MIN_LAMBDA_PX = 4.0   # a wavelength shorter than this is at the pixels' limit
    # The water spans this share of the mask's width (the mask sits on the
    # rim); faraday.py assumes the same, so the size handed to it matches.
    WATER = 0.9
    SIZES = np.exp(np.linspace(np.log(8.0), np.log(200.0), 900))   # candidate water radii, mm
    CLEAR = 1.0           # an answer's wave + bands must stand this far above the slope (log units, summed)
    STIRRED = 0.15        # and the picture must differ from the silent dish by this much (mean log ratio)
    FIELDS = ("session", "time", "freq", "amp", "formed", "holding", "note_hz", "updates",
              "cells", "cells_inner", "spacing_px", "wavelength_px", "wavelength_sd_px",
              "mask_r_px", "lambda_mm", "r_over_lambda", "packing", "resolved", "used", "c", "r_mm")

    def __init__(self, csv_path=None, cal=None, save_cal=None, sigma_px=4.0, depth_mm=None):
        self.csv_path = csv_path
        self.c = float(cal) if cal else 1.0
        self.calibrated = bool(cal)
        self._save_cal = save_cal
        self.sigma_px = float(sigma_px)
        self.depth_mm = depth_mm
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self._buf = []         # per update: (cells, cells_inner, spacing_px, spectrum, mask_r_px, view)
        self.curves = []       # used answers this session: (freq, size curve over SIZES)
        self._silent = {}      # the silent dish's log spectra, by view (crop size and mask)
        self.last = None
        self._win = {}         # cached radial windows, by (size, radius)
        self._fh = None
        if csv_path:
            try:
                new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
                self._fh = open(csv_path, "a")
                if new:
                    self._fh.write(",".join(self.FIELDS) + "\n")
                    self._fh.flush()
            except Exception as e:
                print(f"[GEOM] cannot write {csv_path} ({e}); readout only")
                self._fh = None

    def flush(self):
        """Forget the updates since the last answer (the frequency changed:
        they belong to the old one)."""
        self._buf = []

    def spectrum(self, img, cx, cy, r):
        """The crop inside the mask as a radially averaged power spectrum,
        tapered to zero at INNER x the radius (a hard edge would ring), with
        the spectrum's downhill slope taken out: (N, above-slope log power by
        q, q_max), or None."""
        ri = self.INNER * float(r)
        half = int(math.ceil(ri)) + 1
        x0, y0 = int(round(cx)) - half, int(round(cy)) - half
        if x0 < 0 or y0 < 0 or x0 + 2 * half > img.shape[1] or y0 + 2 * half > img.shape[0] or half < 8:
            return None
        crop = np.asarray(img[y0:y0 + 2 * half, x0:x0 + 2 * half], dtype=np.float64)
        n = 2 * half
        key = (n, round(ri, 1), round(cx - x0, 1), round(cy - y0, 1))
        w = self._win.get(key)
        if w is None:
            yy, xx = np.mgrid[0:n, 0:n]
            rr = np.hypot(xx - (cx - x0), yy - (cy - y0)) / ri
            w = np.where(rr < 1.0, 0.5 + 0.5 * np.cos(np.pi * rr), 0.0)
            self._win = {key: w}
        inside = w > 0
        # Take the lamp out first. A brightness gradient or the meniscus glow
        # is far stronger than the ripples and lives at the window's own
        # scale, so without this the spectrum's peak sat on q_min on almost
        # every answer (0.85 R, whatever the frequency, 10-12 to 10-23). A
        # blur at a third of the window keeps ~90% of a wave as long as the
        # window itself and removes everything slower.
        # Blurred over the dish only (normalised by the blurred mask): the
        # flat fill outside the mask meets the lamp in a step, and a plain
        # blur turned that step into a ring of its own.
        s = ri / 3.0
        p = int(math.ceil(3 * s))                          # the blur's reach around the crop
        Y0, X0 = max(0, y0 - p), max(0, x0 - p)
        Y1, X1 = min(img.shape[0], y0 + n + p), min(img.shape[1], x0 + n + p)
        big = np.asarray(img[Y0:Y1, X0:X1], dtype=np.float64)
        mkey = (big.shape, round(cx - X0, 1), round(cy - Y0, 1), round(float(r), 1), round(s, 2))
        mb = self._win.get(mkey)
        if mb is None:
            ys, xs = np.ogrid[:big.shape[0], :big.shape[1]]
            m = ((xs - (cx - X0)) ** 2 + (ys - (cy - Y0)) ** 2 <= float(r) ** 2).astype(np.float64)
            mb = (m, np.maximum(cv2.GaussianBlur(m, (0, 0), sigmaX=s, sigmaY=s,
                                                 borderType=cv2.BORDER_REFLECT), 1e-6))
            self._win[mkey] = mb
        m, mblur = mb
        slow = cv2.GaussianBlur(big * m, (0, 0), sigmaX=s, sigmaY=s,
                                borderType=cv2.BORDER_REFLECT) / mblur
        crop = crop - slow[y0 - Y0:y0 - Y0 + n, x0 - X0:x0 - X0 + n]
        z = (crop - np.average(crop, weights=w)) * w
        N = 1 << int(math.ceil(math.log2(2 * n)))          # zero-pad: finer steps in q
        P = np.abs(np.fft.rfft2(z, s=(N, N))) ** 2
        fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.rfftfreq(N)[None, :]
        q = np.hypot(fx, fy) * N                           # cycles per N pixels
        qi = np.rint(q).astype(int).ravel()
        radial = np.bincount(qi, P.ravel()) / np.maximum(np.bincount(qi), 1)
        q_min = max(3, int(2.0 * N / (2 * ri)))            # below ~2 cycles across the window is the window
        q_max = min(len(radial) - 2, int(N / self.MIN_LAMBDA_PX))
        if q_max <= q_min + 8:
            return None
        # Past the window's own fall-off: the spectrum first drops from the
        # lowest q (the window and the lamp's slow light). Nothing before
        # its first dip is a wave.
        q0 = q_min
        while q0 + 1 < q_max and radial[q0 + 1] < radial[q0]:
            q0 += 1
        return N, np.log(np.maximum(radial, 1e-300)), q0, q_min, q_max

    @staticmethod
    def above_slope(L, q0, q_min, q_max):
        """How far each q stands above the spectrum's own downhill slope (a
        smooth curve in log-log through the low points, so peaks do not
        lift it). Used when there is no silent dish to compare with. Until
        11-30 the readout took the tallest point and, if half that q had any
        power, half of it: on a downhill spectrum both land on the slow end,
        and on the 73 mm dish it read the lamp's glare (30-45 px) at every
        frequency instead of the pattern."""
        sel = np.arange(q_min, q_max)
        x, y = np.log(sel.astype(float)), L[sel]
        keep = np.ones(len(sel), bool)
        for _ in range(6):
            fit = np.polyfit(x[keep], y[keep], 2)
            res = y - np.polyval(fit, x)
            keep = res <= np.percentile(res[keep], 60)
        s = np.zeros(len(L))
        s[sel] = np.clip(y - np.polyval(fit, x), 0.0, None)
        s[:q0] = 0.0
        return s

    def curve(self, spec, r_px, lam_mm):
        """For every candidate water radius in SIZES, how far the Faraday
        wave (k) and its bright bands (2k) stand above the spectrum's slope
        at the q that size puts them. Reflected light makes the bands (half
        the wavelength) brighter than the wave itself, so a picture alone
        can be an octave out; the sizes at every frequency together settle
        it (`estimate`). (Not measured against the silent dish: its rim
        rings in the spectrum with deep dips, and dividing by those made
        peaks of their own.)"""
        N, L, q0, q_min, q_max = spec
        s = self.above_slope(L, q0, q_min, q_max)
        k = N * self.SIZES / (float(r_px) * float(lam_mm) * self.WATER)
        idx = np.arange(len(s))
        tot = np.zeros(len(self.SIZES))
        for n in (1, 2):
            qq = n * k
            v = np.max([np.interp(qq + d, idx, s) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)], axis=0)
            tot += np.where(qq < q_max - 1, v, 0.0)
        return tot

    def observe(self, h0, cx, cy, r, img=None, silent=False):
        """One TDA update. `h0` rows are [dim, birth, death, row, col, ...]
        in the TDA image's pixels; (cx, cy, r) is the mask in the same;
        `img` is the masked frame the TDA was given; `silent` = the drive is
        off and nothing else sounds (the dish's reference picture)."""
        if r <= 0:
            return
        cells = inner_n = 0
        spacing = None
        rows = np.asarray(h0, dtype=float) if h0 is not None and len(h0) else None
        if rows is not None and rows.ndim == 2 and rows.shape[1] >= 5:
            pts = rows[:, [4, 3]]                          # (x, y) = (col, row)
            pers = rows[:, 2] - rows[:, 1]
            d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            inside = d < r
            if int(inside.sum()) >= self.MIN_CELLS:
                p90 = float(np.percentile(pers[inside], 90))
                strong = inside & (pers >= self.STRONG * p90)
                inner = strong & (d < self.INNER * r)
                cells, inner_n = int(strong.sum()), int(inner.sum())
                if inner_n >= self.MIN_CELLS:
                    P, Q = pts[strong], pts[inner]
                    D = np.hypot(Q[:, None, 0] - P[None, :, 0], Q[:, None, 1] - P[None, :, 1])
                    D[D < 1e-9] = np.inf
                    spacing = float(np.median(D.min(axis=1)))
        spec = None
        if img is not None:
            try:
                spec = self.spectrum(img, cx, cy, r)
            except Exception:
                spec = None
        view = (spec[0] if spec else 0, int(round(cx)), int(round(cy)), int(round(r)))
        if silent and spec is not None:
            self._silent.setdefault(view, collections.deque(maxlen=40)).append(spec[1])
        if cells == 0 and spec is None:
            return
        self._buf.append((cells, inner_n, spacing, spec, float(r), view))

    def silent_spectrum(self, view):
        """The silent dish for this view (the low end over its looks, so
        water still ringing down after a stop does not count), or None."""
        got = self._silent.get(view)
        if not got or len(got) < 5:
            return None
        return np.percentile(np.stack(got), 30, axis=0)

    def answer(self, freq, amp=None, formed=False, holding=False, note_hz=None):
        """Summarise the updates since the last answer. Returns the row."""
        buf, self._buf = self._buf, []
        if not buf or not freq or freq <= 0:
            return None
        spac = [b[2] for b in buf if b[2] is not None]
        specs = [b[3] for b in buf if b[3] is not None]
        r_px = float(np.median([b[4] for b in buf]))
        lam_mm = faraday_wavelength_mm(freq, self.depth_mm)
        row = {"session": self.session, "time": round(time.time(), 1), "freq": round(float(freq), 2),
               "amp": round(float(amp), 4) if amp is not None else "", "formed": int(bool(formed)),
               "holding": int(bool(holding)), "note_hz": round(float(note_hz), 2) if note_hz else "",
               "updates": len(buf), "cells": float(np.median([b[0] for b in buf])),
               "cells_inner": float(np.median([b[1] for b in buf])),
               "spacing_px": round(float(np.median(spac)), 2) if spac else "",
               "wavelength_px": "", "wavelength_sd_px": "", "mask_r_px": round(r_px, 2),
               "lambda_mm": round(lam_mm, 3), "r_over_lambda": "", "packing": "", "resolved": 0,
               "used": 0, "c": round(self.c, 4), "r_mm": ""}
        if spac:
            row["packing"] = round(row["cells_inner"] * float(np.median(spac)) ** 2
                                   / (self.INNER * r_px) ** 2, 3)
        if specs:
            # This answer's spectra, averaged (the mask can move: keep the
            # commonest view).
            views = [b[5] for b in buf if b[3] is not None]
            view = max(set(views), key=views.count)
            same = [b[3] for b in buf if b[3] is not None and b[5] == view]
            spec = (same[0][0], np.mean([sp[1] for sp in same], axis=0)) + tuple(same[0][2:])
            cur = self.curve(spec, r_px, lam_mm)
            j = int(np.argmax(cur))
            best = float(cur[j])
            # How much the waves change the picture from the silent dish
            # (mean log ratio over the wave band): quiet water next to
            # nothing, a full pattern 1-2. Without a silent dish, 1.
            silent = self.silent_spectrum(view)
            if silent is not None:
                N_, L_, q0_, _, qm_ = spec
                stirred = float(np.mean(np.clip(L_[q0_:qm_] - silent[q0_:qm_], 0.0, None)))
            else:
                stirred = 1.0
            row["stirred"] = round(stirred, 3)
            r_mm1 = float(self.SIZES[j])                  # this answer alone, at c = 1
            l_px = r_px * lam_mm * self.WATER / r_mm1
            row.update(wavelength_px=round(l_px, 2), r_over_lambda=round(r_px / l_px, 3),
                       resolved=int(best >= self.CLEAR and stirred >= self.STIRRED
                                    and 0 < j < len(self.SIZES) - 1
                                    and l_px >= self.MIN_LAMBDA_PX and len(same) >= max(2, len(buf) // 2)),
                       r_mm=round(self.c * r_mm1, 2))
            # Not gated on "formed" any more: that is the definition, which
            # reads its scale from this size, so the two waited on each other.
            # Only while the dish is shaken: flat water's LED dots score as
            # high as a pattern in one picture (they just never line up
            # across frequencies the way a wave does).
            if row["resolved"] and not note_hz and (amp is None or amp > 0):
                row["used"] = 1
                # Each answer counts by how much the waves stir the picture,
                # so quiet water (shaken below onset: the LED dots, which
                # score like a pattern in one picture) barely votes.
                self.curves.append((float(freq), stirred * cur / best))
        self.last = row
        if self._fh is not None:
            try:
                self._fh.write(",".join(str(row[k]) for k in self.FIELDS) + "\n")
                self._fh.flush()
            except Exception:
                pass
        return row

    def estimate(self):
        """This session's water radius: the one size that puts the wave and
        its bands on the spectrum's peaks at every frequency seen (each
        frequency's answers averaged, then added, so one frequency's many
        answers do not outvote the rest). The lamp's own structure sits at
        the same pixels whatever the frequency and cannot line up across
        them; a picture read an octave out at one frequency is outvoted by
        the others. `spread` = how far each frequency's own best size near
        the winner disagrees (coefficient of variation): the dispersion test."""
        if not self.curves:
            return None
        by_f = {}
        for f, cur in self.curves:
            by_f.setdefault(round(f, 1), []).append(cur)
        per = {f: np.mean(v, axis=0) for f, v in by_f.items()}
        total = np.sum(list(per.values()), axis=0)
        r1 = float(self.SIZES[int(np.argmax(total))])
        near = np.abs(np.log(self.SIZES / r1)) < 0.22
        per_f = {f: float(self.SIZES[near][int(np.argmax(cur[near]))]) for f, cur in per.items()}
        vals = np.asarray(list(per_f.values()), dtype=float)
        return {"r_mm": self.c * r1, "n": len(self.curves),
                "freqs": sorted(per_f), "per_f": {f: self.c * v for f, v in sorted(per_f.items())},
                "spread": float(vals.std() / vals.mean()) if len(vals) > 1 else None,
                "support": float(total.max() / len(per)),
                "calibrated": self.calibrated}

    def calibrate(self, true_r_mm):
        """Fix c from the dish's real radius (a ruler). Needs this session's
        estimate; re-scales everything measured so far. Returns c or None."""
        est = self.estimate()
        if est is None or not true_r_mm or true_r_mm <= 0:
            return None
        self.c = self.c * float(true_r_mm) / est["r_mm"]
        self.calibrated = True
        if self._save_cal is not None:
            try:
                self._save_cal(self.c)
            except Exception:
                pass
        return self.c

    def line(self, row):
        """The per-answer log line."""
        f = row["freq"]
        cells = f"cells {row['cells']:.0f} (inner {row['cells_inner']:.0f})" + (
            f" packing {row['packing']:.2f}" if row["packing"] != "" else "")
        if row["wavelength_px"] == "":
            return f"  [GEOM] {f:.1f}Hz: no clear ring in the spectrum -- {cells}"
        why = ("" if row["used"] else
               "  (note sounding)" if row["note_hz"] != "" else
               "  (unresolved)" if not row["resolved"] else
               "  (not formed)")
        est = self.estimate()
        tail = ""
        if est is not None:
            tail = f"  | session R~{est['r_mm']:.1f}mm" + (
                f" +-{est['spread'] * 100:.0f}% over {len(est['freqs'])} freqs" if est["spread"] is not None
                else f" at {est['freqs'][0]:.0f}Hz") + f" (n={est['n']})"
        return (f"  [GEOM] {f:.1f}Hz wavelength {row['wavelength_px']:.1f}px = {row['lambda_mm']:.2f}mm  "
                f"R/lambda {row['r_over_lambda']:.1f}  -> R {row['r_mm']:.1f}mm"
                f"{'' if self.calibrated else ' uncal'}  {cells}{why}{tail}")

    def label(self):
        """The readout on the learner row: diameter, since a ruler goes across."""
        est = self.estimate()
        if est is None:
            return "dish \u00d8 \u2014 (hold a pattern)"
        d = 2.0 * est["r_mm"]
        s = f"dish \u00d8 {d:.0f}mm" + ("" if est["calibrated"] else " uncal")
        if est["spread"] is not None:
            s += f" \u00b1{est['spread'] * 100:.0f}% {len(est['freqs'])} freqs"
        else:
            s += f" at {est['freqs'][0]:.0f}Hz"
        return s + f" n={est['n']}"


class DishScale:
    """The dish's OWN scale, read off the resonances the finder measured.

    A cymatic dish is not a blank medium: it has modes, at frequencies set by
    its geometry and the water in it, and those frequencies stand in whatever
    ratios the physics says. On this rig 28.0 and 42.0 Hz came out a 3:2 apart
    to within a cent, and 39.9 and 60.0 Hz likewise — the object is already a
    tuned instrument, and nobody chose the tuning.

    So the scale is not imposed. It is discovered, and then played: driving a
    mode both forms its standing wave AND sounds its pitch, because 28–120 Hz
    is the bass register. Retuning the carrier is therefore a bass line and a
    change of the water's whole structure at the same time.

    Modes are kept with the amplitude the finder calibrated for each, which is
    what makes retuning possible at all — the amplitudes vary tenfold across
    the band, so jumping to a new mode at the old level would neither sound
    right nor form a pattern.
    """

    def __init__(self, amp_floor=0.03, score_floor=0.30):
        # A "lock" at essentially zero amplitude is the still-dish artifact the
        # absolute score floor exists to reject; it is not a standing wave.
        self.amp_floor = float(amp_floor)
        self.score_floor = float(score_floor)
        self.modes = []        # [(freq, amp, score)] strongest first
        self.tonic = None      # (freq, amp, score) — the reference mode

    def load_profile(self, path):
        try:
            with open(path) as fh:
                raw = json.load(fh).get("samples", {})
        except Exception as e:
            print(f"[DishScale] no profile to read ({e})")
            return self
        rows = []
        for v in raw.values():
            try:
                f, a, s = float(v[0]), float(v[1]), float(v[2])
            except Exception:
                continue
            if a >= self.amp_floor and s >= self.score_floor and f > 0:
                rows.append((f, a, s))
        return self.set_modes(rows)

    def load_dish_map(self, path, min_worth=0.25):
        """Add the modes the LEARNER found: every frequency in the dish map
        whose goal (best worth ever -- detail and stillness together) is
        real, at the amplitude that reached it. These are measured knees,
        so they outrank a profile lock at the same frequency."""
        try:
            with open(os.path.expanduser(path)) as fh:
                store = json.load(fh)
        except Exception:
            return self
        rows = []
        for key, e in store.items():
            g = e.get("goal") if isinstance(e, dict) else None
            try:
                f = float(key); a = float(g["amp"]); w = float(g["worth"])
            except Exception:
                continue
            if w >= min_worth and a >= self.amp_floor and f > 0:
                rows.append((f, a, w))
        if not rows:
            return self
        keep = [m for m in self.modes
                if all(abs(m[0] - r[0]) >= 0.5 for r in rows)]
        print(f"[DishScale] {len(rows)} modes from the dish map "
              f"({', '.join(f'{f:.0f}Hz@{a:.2f}' for f, a, _w in sorted(rows))})")
        return self.set_modes(keep + rows)

    def next_mode_above(self, freq):
        """The nearest known mode above `freq`, or None."""
        above = sorted(m for m in self.modes if m[0] > freq + 0.5)
        return above[0] if above else None

    def set_modes(self, rows):
        self.modes = sorted(rows, key=lambda r: -r[2])
        self.tonic = self.modes[0] if self.modes else None
        if self.modes:
            print(f"[DishScale] {len(self.modes)} playable modes, "
                  f"{min(m[0] for m in self.modes):.1f}–"
                  f"{max(m[0] for m in self.modes):.1f} Hz, "
                  f"tonic {self.tonic[0]:.1f} Hz")
        return self

    @property
    def ready(self):
        return len(self.modes) >= 2

    def pitch_class(self, freq):
        """Which of the 12 pitch classes this mode sounds, relative to the
        tonic mode. The dish is not in equal temperament, so this is the
        NEAREST class — the actual sounding pitch stays whatever physics made
        it, and only the bookkeeping is quantised."""
        if not self.tonic or freq <= 0:
            return 0
        semis = 12.0 * np.log2(freq / self.tonic[0])
        return int(round(semis)) % 12

    def cents_off(self, freq):
        """How far this mode sits from the equal-tempered grid, in cents. Kept
        for display: it is the measure of how xenharmonic the dish is, and it
        is information about the object, not an error to be corrected."""
        if not self.tonic or freq <= 0:
            return 0.0
        semis = 12.0 * np.log2(freq / self.tonic[0])
        return float((semis - round(semis)) * 100.0)

    def choose(self, pcs_pref, n=2, rng=None, avoid=(), spread_min=1.06):
        """Pick `n` modes to drive, weighted by how much the composer wants
        each pitch class and by how strong a standing wave each mode makes.

        `spread_min` keeps the chosen modes apart in frequency: two modes a
        semitone apart beat against each other in the water and smear both
        patterns instead of superposing into a legible one."""
        if not self.ready:
            return []
        rng = rng or np.random.default_rng()
        pcs = np.asarray(pcs_pref, dtype=float)
        if pcs.shape[0] != 12 or pcs.sum() <= 0:
            pcs = np.ones(12) / 12.0
        weights, pool = [], []
        for f, a, s in self.modes:
            w = float(pcs[self.pitch_class(f)]) * (0.35 + s)
            if f in avoid:
                w *= 0.25          # discourage, do not forbid
            if w > 1e-9:
                pool.append((f, a, s))
                weights.append(w)
        if not pool:
            return []
        picked = []
        weights = np.asarray(weights, dtype=float)
        for _ in range(max(1, int(n))):
            if weights.sum() <= 1e-12:
                break
            i = int(rng.choice(len(pool), p=weights / weights.sum()))
            f = pool[i][0]
            if all(max(f, g[0]) / min(f, g[0]) >= spread_min for g in picked):
                picked.append(pool[i])
            weights[i] = 0.0
        return picked


class DishConductor:
    """Composes by RETUNING THE WATER.

    Everything else in this program reads the dish and turns it into notes.
    This runs the other way: it chooses which resonant modes to drive, and the
    pattern that forms is the consequence. The chord is not played *about* the
    standing wave, it *is* the standing wave — and because the modes sit in the
    bass register, driving them sounds the chord as well as forming it.

    The pace is set by physics, not by the beat. Water needs seconds to give up
    one pattern and build the next, so a change here is a harmonic-rhythm
    event, never a note-rate one. `settle_s` is that dwell, and it is a floor:
    the conductor will happily hold a pattern longer, never shorter.
    """

    def __init__(self, driver, scale, settle_s=6.0, voices=2, seed=17):
        self.driver = driver
        self.scale = scale
        self.settle_s = float(settle_s)
        self.voices = int(voices)
        self.enabled = False
        self._rng = np.random.default_rng(seed)
        self._held = []           # [(freq, amp, score)] currently driven
        self._since = 1e9
        self.changes = 0

    @property
    def label(self):
        if not self._held:
            return "—"
        return " + ".join(f"{f:.0f}Hz" for f, _a, _s in self._held)

    @property
    def root_pc(self):
        """The pitch class the water is actually sounding, for the MIDI layers
        to build on. The lowest driven mode is the root, as in any bass."""
        if not self._held or not self.scale.ready:
            return None
        return self.scale.pitch_class(min(f for f, _a, _s in self._held))

    def update(self, pcs_pref, dt, want_change=False):
        """Advance. `want_change` lets the harmony clock ASK for a new pattern;
        it is granted only once the water has had its settling time."""
        if not self.enabled or not self.scale.ready:
            return False
        self._since += dt
        if self._held and not (want_change and self._since >= self.settle_s) \
                and self._since < self.settle_s * 2.5:
            return False
        picked = self.scale.choose(
            pcs_pref, n=self.voices, rng=self._rng,
            avoid=tuple(f for f, _a, _s in self._held))
        if not picked:
            return False
        self._held = picked
        self._since = 0.0
        self.changes += 1
        self.driver.set_partials([(f, a) for f, a, _s in picked])
        return True

    def release(self):
        """Hand the carrier back to the finder as a single tone."""
        if self._held:
            self.driver.set_partials([(self._held[0][0], self._held[0][1])])
        self._held = []


class HarmonyAsk:
    """What the music asks of the water while the LEARNER drives.

    The old conductor composes by taking the carrier: it sets frequencies and
    amplitudes itself, so it cannot run while the learner owns the drive. This
    is water-leads the other way round. The harmony decides two things and
    nothing else -- WHICH of the dish's modes to sound (the carrier the chord
    wants as its root, and the interval above it the chord wants most) and HOW
    MUCH the added note should perturb the standing wave (the chord's tension,
    read off the emotional arc and the chord's shape). The learner holds the
    carrier at its goal; the dial finds the level that makes the water answer
    by that much. Tuned by the beat, as a guitar is: the amount is asked, the
    level is found, and the interference is the thing being measured.

    The amount is a fraction of the pattern's contrast (the dial's unit):
    `amount_max` is the most the music may ask (the perturb entry -- the
    climax), the floor is what the motion reading can still tell from the
    hold's own scatter. Quantised to 1% so the ask does not creep every frame.
    """

    # How much a chord's SHAPE asks for, 0 = at rest .. 1 = pulling hard.
    SHAPE_TENSION = {"maj": 0.0, "min": 0.1, "6": 0.15, "sus2": 0.3, "sus4": 0.35,
                     "add9": 0.45, "maj7": 0.5, "min7": 0.55, "min9": 0.65, "dom7": 0.85}
    AMOUNT_MIN = 0.04           # below this the hold's own scatter hides the note

    def __init__(self, scale, amount_max=0.25, spread_min=1.06, reach=2.1, ease_s=10.0):
        self.scale = scale
        self.amount_max = float(amount_max)
        self.spread_min = float(spread_min)   # a note this close beats against the carrier and smears both
        self.reach = float(reach)             # the interval stays within about an octave
        self.ease_s = float(ease_s)           # the chord changes by the second; the water answers by the ten
        self.tension = None
        self.changes = 0

    def read_tension(self, harmonic, dt=0.0):
        """The chord's tension, 0..1: the arc (arousal up, valence down) and
        the shape of the chord the reservoir picked -- eased over about the
        water's answer time, so an ask does not flap with every chord."""
        arc = 0.5
        e = getattr(harmonic, "emotion", None)
        if e is not None and e.enabled:
            arc = float(np.clip(0.65 * e.arousal + 0.35 * (0.5 - 0.5 * e.valence), 0.0, 1.0))
        shape = 0.3
        cur = getattr(getattr(harmonic, "sel", None), "current", None)
        if cur:
            shape = self.SHAPE_TENSION.get(cur[1], 0.3)
        t = float(np.clip(0.6 * arc + 0.4 * shape, 0.0, 1.0))
        if self.tension is None or dt <= 0:
            self.tension = t
        else:
            self.tension += (t - self.tension) * min(1.0, dt / max(self.ease_s, 1e-3))
        return self.tension

    def amount(self, harmonic, dt=0.0):
        """How much the note should perturb the wave, from the tension."""
        t = self.read_tension(harmonic, dt)
        hi = max(self.AMOUNT_MIN + 0.01, self.amount_max)
        a = self.AMOUNT_MIN + (hi - self.AMOUNT_MIN) * t
        return round(a / 0.01) * 0.01

    def note_for(self, pcs_pref, carrier):
        """The dish mode to add beside `carrier`: the one whose pitch class
        the chord wants most, by how strong a wave it makes; above the
        carrier by preference (an interval, not a bass), never within a
        semitone of it. None if the dish has no such mode."""
        if not self.scale.ready:
            return None
        pcs = np.asarray(pcs_pref, dtype=float)
        if pcs.shape[0] != 12 or pcs.sum() <= 0:
            pcs = np.ones(12) / 12.0
        best, best_w = None, 0.0
        for f, a, s in self.scale.modes:
            ratio = max(f, carrier) / min(f, carrier)
            if ratio < self.spread_min or ratio > self.reach:
                continue
            w = float(pcs[self.scale.pitch_class(f)]) * (0.35 + s)
            if f < carrier:
                w *= 0.7
            if w > best_w:
                best, best_w = f, w
        return best

    def carrier_for(self, pcs_pref, current, rng=None):
        """The mode the chord wants as its root: the conductor's own weighted
        choice among the dish's modes, discouraging the one sounding now."""
        picked = self.scale.choose(pcs_pref, n=1, rng=rng, avoid=(current,))
        return picked[0][0] if picked else None


class MorphCodex:
    """A catalogue of the dish's MORPHOLOGICAL STATES and what each one sounds
    like — plus, for each, what tends to come NEXT.

    The reservoir supplies movement but has no memory: it cannot know that this
    particular six-lobed pattern has appeared forty times before and always
    sounded a certain way. The codex is that memory, and it is deliberately not
    a neural network — it is a census.

      * A state is the dish's FORM, coarsely quantised: how many peaks and
        loops, how regular, how folded, how much of the dish is moving. Coarse
        on purpose — the water never repeats exactly, and a descriptor fine
        enough to be unique would never match twice.

      * Each state accumulates the pitch classes played while the dish was in
        it, so returning to a form brings back its harmony.

      * Each state also counts which state FOLLOWED it. That transition census
        is what makes the codex predictive rather than merely associative: it
        can bias the harmony toward where the water is heading, a beat before
        it gets there. This is the "future output" half — without it the codex
        would only ever be a rear-view mirror.

    It persists to JSON, so a dish that has been run before starts knowing its
    own vocabulary instead of relearning it every session.
    """

    # Bin edges per descriptor axis. Coarse — see the note about matching.
    _BINS = {
        "n0":    [4, 10, 20, 36],
        "n1":    [2, 8, 18, 32],
        "reg":   [0.25, 0.45, 0.62, 0.78],
        "fold":  [1, 3, 5],
        "tri":   [6, 16, 30],
        "energy": [0.2, 0.45, 0.7],
    }

    def __init__(self, path=None, max_states=4000):
        self.path = path
        self.max_states = int(max_states)
        self.states = {}          # id -> dict(visits, pcs[12], next{id: n})
        self._prev_id = None
        self._dirty = 0
        self.enabled = True

    # ── descriptor ──
    @staticmethod
    def _bin(value, edges):
        i = 0
        for e in edges:
            if value >= e:
                i += 1
        return i

    def describe(self, features, n_nodes):
        """The dish's current form as a short, stable, quantised id."""
        b = self._BINS
        return "{}.{}.{}.{}.{}.{}".format(
            self._bin(n_nodes, b["n0"]),
            self._bin(features.get("n1", 0), b["n1"]),
            self._bin(features.get("regularity", 0.0), b["reg"]),
            self._bin(features.get("fold", 0), b["fold"]),
            self._bin(features.get("n_triangles", 0), b["tri"]),
            self._bin(features.get("energy", 0.0), b["energy"]))

    # ── census ──
    def observe(self, sid, pcs_played):
        """Record that `pcs_played` sounded while the dish was in state `sid`,
        and that `sid` followed whatever came before it."""
        if not self.enabled:
            return
        st = self.states.get(sid)
        if st is None:
            if len(self.states) >= self.max_states:
                return
            st = {"visits": 0, "pcs": np.zeros(12), "next": {}}
            self.states[sid] = st
        st["visits"] += 1
        # Exponential, not cumulative: a state that has been visited a thousand
        # times must still be able to learn something new, or the codex ossifies
        # and the dish can never change its mind about a form.
        st["pcs"] *= 0.97
        st["pcs"] += np.asarray(pcs_played, dtype=float)
        if self._prev_id is not None and self._prev_id != sid:
            prev = self.states.get(self._prev_id)
            if prev is not None:
                prev["next"][sid] = prev["next"].get(sid, 0.0) * 0.98 + 1.0
        self._prev_id = sid
        self._dirty += 1
        # Self-saving on a counter, like RigProfile — a long session that ends
        # in a crash should still leave the dish's vocabulary on disk. Every 40
        # chords rather than every chord, because the file grows with the census.
        if self._dirty >= 40:
            self.save()

    # ── query ──
    def prior(self, sid, min_visits=3):
        """What this form has sounded like before. None until it is familiar —
        a single visit is an anecdote, not a vocabulary."""
        st = self.states.get(sid)
        if st is None or st["visits"] < min_visits:
            return None
        tot = st["pcs"].sum()
        return (st["pcs"] / tot) if tot > 1e-9 else None

    def predict(self, sid, min_visits=3):
        """Where this form usually goes next, as a pitch-class prior over the
        successor. Returns (prior, successor_id, confidence 0..1)."""
        st = self.states.get(sid)
        if st is None or not st["next"] or st["visits"] < min_visits:
            return None, None, 0.0
        total = sum(st["next"].values())
        nxt_id = max(st["next"], key=st["next"].get)
        conf = float(st["next"][nxt_id] / max(total, 1e-9))
        return self.prior(nxt_id, min_visits), nxt_id, conf

    @property
    def n_states(self):
        return len(self.states)

    @property
    def n_transitions(self):
        return sum(len(s["next"]) for s in self.states.values())

    # ── persistence ──
    def load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                raw = json.load(f)
            for sid, st in raw.get("states", {}).items():
                self.states[sid] = {
                    "visits": int(st.get("visits", 0)),
                    "pcs": np.asarray(st.get("pcs", [0.0] * 12), dtype=float),
                    "next": {k: float(v) for k, v in st.get("next", {}).items()},
                }
            print(f"[Codex] {len(self.states)} morphological states loaded "
                  f"from {self.path}")
        except Exception as e:
            print(f"[Codex] could not read {self.path} ({e}); starting fresh")

    def save(self):
        if not self.path or not self.states:
            return
        try:
            with open(self.path, "w") as f:
                json.dump({"states": {
                    sid: {"visits": st["visits"],
                          "pcs": [round(float(v), 4) for v in st["pcs"]],
                          "next": {k: round(float(v), 3)
                                   for k, v in st["next"].items()}}
                    for sid, st in self.states.items()}}, f)
            self._dirty = 0
        except Exception as e:
            print(f"[Codex] could not write {self.path} ({e})")


def render_flow_panel(disp_bgr, reader, cx, cy, r, arrows=True):
    """flow_view.py's divergence view, placed on the dish in a dimmed copy of
    the camera panel: red where the averaged flow spreads (out), blue where it
    gathers (in) -- the surface rising and falling, slowed by the strobe.
    `arrows`: the averaged flow itself on top (flow_view's 'drift'), the
    motion that persists once the shimmer has cancelled.
    Returns RGB uint8 the size of `disp_bgr`."""
    g = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.45
    if reader is not None and reader.div is not None:
        m = reader.inner
        vals = reader.div[m]
        sc = float(np.percentile(np.abs(vals), 98)) if vals.size else 0.0
        n = np.clip(reader.div / (sc if sc > 0 else 1.0), -1, 1)
        col = np.zeros(n.shape + (3,), np.float32)
        col[..., 0] = np.clip(n, 0, 1)        # red: out
        col[..., 2] = np.clip(-n, 0, 1)       # blue: in
        col[~m] = 0
        side = max(int(round(2 * r)), 2)
        col = cv2.resize(col, (side, side), interpolation=cv2.INTER_LINEAR)
        x0, y0 = int(round(cx - r)), int(round(cy - r))
        H, W = base.shape[:2]
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + side, W), min(y0 + side, H)
        if xb > xa and yb > ya:
            base[ya:yb, xa:xb] += 255 * 0.85 * col[ya - y0:yb - y0, xa - x0:xb - x0]
    out = np.clip(base, 0, 255).astype(np.uint8)
    if arrows and reader is not None and reader.avg is not None:
        size, step = reader.size, max(reader.size // 14, 4)
        mags = np.hypot(reader.avg[..., 0], reader.avg[..., 1])[reader.mask]
        p95 = float(np.percentile(mags, 95)) if mags.size else 0.0
        if p95 > 0:
            s = 2 * r / size
            gain = step * s * 1.2 / p95
            for i in range(step // 2, size, step):
                for j in range(step // 2, size, step):
                    if not reader.mask[i, j]:
                        continue
                    vx, vy = reader.avg[i, j]           # y up
                    px, py = cx - r + (j + 0.5) * s, cy - r + (i + 0.5) * s
                    cv2.arrowedLine(out, (int(px), int(py)),
                                    (int(px + vx * gain), int(py - vy * gain)),
                                    (255, 220, 0), 1, cv2.LINE_AA, tipLength=0.3)
    return out


class DivergenceReading:
    """Two numbers from the Flow view's red/blue picture -- the divergence
    of the flow averaged over the last second -- for the bench. Shown on
    the learner panel and logged once per answer as [DIV]; the learner
    does not use them (yet).

      cells     how much of the picture changes AROUND the dish rather
                than only outward from the centre, 0..1. Rings breathe as
                whole circles (red and blue bands): low. A lattice of
                cells, each breathing on its own: high. Noise reads high
                too, so read it beside the strength.
      standing  are the red/blue spots where they were a second ago: the
                |divergence| map now against the one LAG_S earlier, as a
                correlation floored at 0. Sign-free, so the strobe flipping
                red and blue in place is not movement. Standing wave:
                high. Churn: low.
      strength  the mean |divergence| (1/s): how much breathing there is.

    Per answer: the means over the frames since the last answer."""

    LAG_S = 1.0        # the Flow view's averaging window: compare whole windows

    def __init__(self, size):
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        r = np.hypot(xx - c, yy - c) / (size / 2.0)
        self.size = size
        self.m = (r < 0.92) & (r > 0.12)      # FlowReader.inner, minus the noisy centre
        # Annuli one pixel wide: a coarser one holds both a red ring and the
        # gap beside it, and rings then read as variation around the dish.
        n_rings = size // 2
        self.n_rings = n_rings
        self.ring = np.minimum((r[self.m] * n_rings).astype(int), n_rings - 1)
        self.counts = np.maximum(np.bincount(self.ring, minlength=n_rings), 1).astype(float)
        self.hist = collections.deque()       # (time, |div| inside the mask)
        self.now = None                       # (cells, standing or None, strength)
        self._acc = []

    def update(self, div, t):
        if div is None or div.shape != (self.size, self.size):
            return
        a = np.abs(div[self.m]).astype(np.float64)
        var = float(a.var())
        if not np.isfinite(var) or var <= 0.0:
            return
        prof = np.bincount(self.ring, weights=a, minlength=self.n_rings) / self.counts
        cells = float(np.clip(((a - prof[self.ring]) ** 2).mean() / var, 0.0, 1.0))
        self.hist.append((t, a))
        # Keep the newest picture at least LAG_S old at the front.
        while len(self.hist) > 1 and t - self.hist[1][0] >= self.LAG_S:
            self.hist.popleft()
        standing = None
        t_then, a_then = self.hist[0]
        if t - t_then >= self.LAG_S and a_then.var() > 0.0:
            standing = float(max(0.0, np.corrcoef(a, a_then)[0, 1]))
        self.now = (cells, standing, float(a.mean()))
        self._acc.append(self.now)

    def answer(self):
        """(cells, standing or None, strength, frames) since the last call."""
        acc, self._acc = self._acc, []
        if not acc:
            return None
        st = [s for _c, s, _m in acc if s is not None]
        return (float(np.mean([c for c, _s, _m in acc])),
                float(np.mean(st)) if st else None,
                float(np.mean([m for _c, _s, m in acc])), len(acc))


class DishFlow:
    """Optical flow over the dish crop, pooled into patches, for the
    learner's flow check (NeuralNudger.FLOW_*). The same crop the motion
    reading uses.

    The flow is taken on the pattern's contrast STRENGTH, |image − its local
    mean|, not on the image. A standing wave filmed off-rate is caught at
    either half-cycle, and the two are near-negatives of each other: bright
    cells become dark gaps. On the raw image that reads as the lattice
    jumping half a cell -- and it can keep jumping the same way (the
    wagon-wheel illusion), so a perfect standing wave reads as travelling.
    The nodal lines do not move, only the sign flips, and the strength is
    the same at both half-cycles; a pattern that really travels carries its
    strength with it. Each frame is standardised, so exposure and
    white-balance hunting do not read as motion either.

    The flow of the image itself is kept too, as a speed. Its ratio to the
    strength's speed separates the two kinds of shimmer: a standing wave
    flickers (the image moves, its strength stays put), a pattern breaking
    up reshuffles (the strength moves as much as the image)."""

    def __init__(self, patches=12, edge=0.85):
        self.p = int(patches)
        self.edge = float(edge)      # inside the meniscus and the wall's glints
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev = None
        self._mask = None

    def step(self, crop):
        """One dish crop in (uint8 square). Returns (vec (P, P, 2), speed
        (P, P), image speed (P, P)) in crop pixels per frame -- the first two
        of the strength, the last of the image -- or None on the first frame."""
        def u8(a):
            mu, sd = float(a.mean()), max(float(a.std()), 1e-3)
            return np.clip((a - mu) * (40.0 / sd) + 128.0, 0, 255).astype(np.uint8)

        im = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.0)
        st = np.abs(im - cv2.GaussianBlur(im, (0, 0), 4.0))  # strength, sign-free
        cur = (u8(im), u8(st))
        prev, self.prev = self.prev, cur
        if prev is None or prev[0].shape != cur[0].shape:
            return None
        f = self.dis.calc(prev[1], cur[1], None)
        fi = self.dis.calc(prev[0], cur[0], None)
        n = cur[0].shape[0]
        if self._mask is None or self._mask.shape[0] != n:
            yy, xx = np.mgrid[0:n, 0:n]
            c = (n - 1) / 2.0
            self._mask = (np.hypot(xx - c, yy - c) < self.edge * n / 2.0).astype(np.float32)
        m = self._mask
        b = n // self.p
        k = b * self.p

        def pool(a):
            return a[:k, :k].reshape(self.p, b, self.p, b, *a.shape[2:]).sum(axis=(1, 3))

        w = pool(m)
        w = np.where(w > 0, w, np.inf)
        vec = pool(f * m[..., None]) / w[..., None]
        speed = pool(np.hypot(f[..., 0], f[..., 1]) * m) / w
        image_speed = pool(np.hypot(fi[..., 0], fi[..., 1]) * m) / w
        return vec, speed, image_speed


class ResonanceReservoir:
    """Untrained detector. Random weights, nothing learned, no labels, no data.

    Sibling of ReservoirNet, with two deliberate differences.

    1. The echo state property is KEPT. ReservoirNet had to break it (an
       internal clock, so a still dish still makes music). Here it must hold:
       the state has to be a faithful function of what the water is doing and
       nothing else, or the detector would report motion the dish never made.

    2. Nothing reads the state out. The answer is in the SHAPE of the state's
       trajectory, which is where the three regimes already differ:

           flat dish      state sits still            -> fixed point
           standing wave  state moves, and returns    -> closed orbit
           chaos          state moves, never returns  -> wanders

       So "is this a good pattern" becomes two measurements on the trajectory:
       how far it travels, and whether it comes back. Neither needs teaching.

    Because tanh bounds the state, the magnitudes are comparable run to run —
    there is no scale to calibrate and no threshold fitted to one dish.
    """

    def __init__(self, res=32, n_units=96, seed=11, window=90,
                 leak=0.35, theiler=6, scale_floor=3.0):
        rng = np.random.default_rng(seed)
        self.res = int(res)
        self.n = int(n_units)
        self.W_in = rng.normal(0, 0.5, (self.n, res * res))
        W = rng.normal(0, 1.0, (self.n, self.n))
        W *= (rng.random((self.n, self.n)) < 0.2)      # 20% sparse, as ReservoirNet
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        # Spectral radius < 1 = echo state property held (the opposite choice
        # from the music net, on purpose).
        self.W = W / max(eig, 1e-9) * 0.9
        self.leak = float(leak)
        self.x = np.zeros(self.n)
        self.hist = collections.deque(maxlen=int(window))
        # Contrast scale, slow EMA. NOT per-frame: standardising each frame on
        # its own std amplifies a still dish's sensor noise to full scale, so
        # flat water arrives looking as loud as a pattern. A running scale
        # divides out exposure drift while letting a genuinely low-contrast
        # frame stay low-contrast.
        self._scale = None
        self.scale_floor = float(scale_floor)
        self.theiler = int(theiler)   # ignore neighbours this recent: adjacent
                                      # frames are trivially close and would
                                      # read as recurrence on any input at all

    def step(self, crop):
        """One live frame in. Returns (activity, recurrence, quality)."""
        g = cv2.resize(crop, (self.res, self.res),
                       interpolation=cv2.INTER_AREA).astype(np.float64)
        # Per-frame standardise: the detector must not be reading the room
        # lights or the exposure drifting.
        u = (g - g.mean()) / 32.0
        pre = self.W @ self.x + self.W_in @ u.ravel()
        self.x = (1 - self.leak) * self.x + self.leak * np.tanh(pre)
        self.hist.append(self.x.copy())
        return self.measure()

    def measure(self):
        h = np.asarray(self.hist)
        if len(h) < self.theiler + 12:
            return 0.0, 0.0, 0.0
        # ── how far it travels: mean step, normalised by the bound on |x| ──
        steps = np.linalg.norm(np.diff(h, axis=0), axis=1)
        activity = float(np.clip(steps.mean() / np.sqrt(self.n), 0.0, 1.0))
        # ── does it come back: fraction of past states the current one
        #    revisits, at a threshold set by the trajectory's own size ──
        d = np.linalg.norm(h[:-self.theiler] - h[-1], axis=1)
        if d.size < 8:
            return activity, 0.0, 0.0
        # "Close" means within one frame's worth of travel. Measured on this
        # rig's three regimes, a standing wave's nearest returns sit at
        # 0.1-0.6 step-lengths while chaos never comes closer than 1.2 and a
        # noise ball never closer than 1.7 -- so 1.0 sits in open space, and
        # is a measured gap rather than a fitted constant. Scaling the
        # threshold to the step size rather than to the trajectory's spread is
        # what lets a fixed point read as maximal recurrence instead of as
        # chaos: a noise ball returns to itself constantly, a closed orbit
        # returns once a cycle, a wandering trajectory never returns.
        eps = 1.0 * float(steps.mean())
        recurrence = float((d < eps).mean())
        # Flat is killed by activity, chaos by recurrence. Only a moving
        # trajectory that returns survives both.
        return activity, recurrence, activity * recurrence


class ReservoirNet:
    """Untrained recurrent network driving the harmony.

    A classic echo-state network has the "echo state property": under a CONSTANT
    input its state converges to a fixed point. That is exactly wrong here — a
    still standing wave IS a constant input, and a settled reservoir gives one
    chord forever, which is the bug we are fixing. Raising the recurrent gain
    does not help: tanh saturates under a strong constant drive, so the state
    just pins harder (measured — the chord changes went *down* as gain went up).

    So the network is given its own internal clock: a bank of oscillators at
    mutually incommensurate (golden-ratio spaced) frequencies. Their sum is
    quasi-periodic — it provably never repeats — so the reservoir state keeps
    moving no matter how still the water is. `drift` sets that clock's rate:

        drift 0   -> very slow: harmony tracks the water, barely wanders
        drift 0.35-> gentle continuous development
        drift 1   -> restless, always moving somewhere new

    Weights are random and untrained — no data, no labels. The water steers a
    dynamical system rather than indexing a lookup table.
    """

    # Incommensurate rates (golden-ratio spaced) so their combination is
    # quasi-periodic: the pattern of the internal clock never exactly recurs.
    _OSC_HZ = np.array([0.037, 0.0599, 0.0969, 0.1568])

    def __init__(self, n_in=8, n_units=40, seed=7):
        rng = np.random.default_rng(seed)
        self.n_units = int(n_units)
        self.n_feat = int(n_in)
        # Inputs = cymatic features + the internal clock + NOTE FEEDBACK.
        # The last 12 channels carry the pitch classes currently sounding, so
        # the network hears its own output. That closes the loop: what it plays
        # becomes part of what it is responding to, which is the difference
        # between a system that reacts to water and one that also reacts to
        # itself.
        self.n_fb = 12
        self.W_in = rng.normal(0, 0.6,
                               (n_units, n_in + len(self._OSC_HZ) + self.n_fb))
        self._fb = np.zeros(self.n_fb)
        self.phases = rng.random(len(self._OSC_HZ)) * 2 * np.pi
        # Sparse recurrent matrix (20% connectivity) normalised to unit spectral
        # radius; the actual gain is applied per-step from `drift`.
        W = rng.normal(0, 1.0, (n_units, n_units))
        W *= (rng.random((n_units, n_units)) < 0.2)
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        self.W_unit = W / max(eig, 1e-9)
        # ── Plasticity ──
        # The recurrent matrix can rewrite itself as it runs: connections
        # between units that fire together strengthen (Hebb), everything decays
        # back toward the original random matrix, and the whole thing is
        # renormalised so the spectral radius cannot drift. Without ALL THREE
        # this diverges or dies — a self-modifying recurrent network has no
        # stable operating point of its own.
        # `_W_seed` is the untouched random matrix; plasticity 0 restores it
        # exactly, which is what keeps "untrained" available as a setting.
        self._W_seed = self.W_unit.copy()
        self._x_prev = np.zeros(n_units)
        self._renorm_countdown = 0
        self.plasticity = 0.0          # 0 = frozen weights (the original)
        self.weight_drift = 0.0        # how far W has moved, for the readout
        self.x = rng.normal(0, 0.1, n_units)
        # Fixed random readout -> 12 pitch classes + density + register drift.
        self.W_out = rng.normal(0, 1.0, (14, n_units))
        self._bias = rng.normal(0, 0.3, n_units)
        # Softmax temperature: the raw readout is large, so without softening
        # the distribution is winner-take-all and the state's drift never
        # reaches the chord choice.
        self.temp = 3.0

    def set_feedback(self, pcs_sounding):
        """Tell the network which pitch classes are sounding right now. This is
        read on the NEXT step, so the network always responds to the note just
        played rather than to one it is in the middle of choosing."""
        v = np.asarray(pcs_sounding, dtype=float)
        if v.shape[0] != self.n_fb:
            return
        s = v.sum()
        if s > 1e-9:
            v = v / s
        # Smoothed: an instantaneous jump would kick the state harder than the
        # water ever does, and the feedback would drown out the input.
        self._fb += (v - self._fb) * 0.35

    def _adapt(self, dt):
        """Hebbian rewrite of the recurrent matrix, with the two terms that
        keep it from running away: decay toward the seed, and renormalisation
        of the spectral radius."""
        p = float(np.clip(self.plasticity, 0.0, 1.0))
        if p <= 1e-6:
            if self.weight_drift > 0.0:      # plasticity turned off -> forget
                self.W_unit = self._W_seed.copy()
                self.weight_drift = 0.0
            return
        rate = min(dt * 30.0, 2.0)
        # Fire together, wire together — but only where a connection already
        # exists, so the sparse topology is preserved rather than filling in.
        hebb = np.outer(self.x, self._x_prev) * (self._W_seed != 0)
        # Decay toward the seed: the network can learn, but it cannot forget
        # what it is. This is what stops a long session collapsing into a
        # single self-reinforcing loop.
        #
        # The decay is deliberately NOT scaled by plasticity. Scaling both terms
        # made the equilibrium eta/(0.5*eta) = 2 whatever the setting, so every
        # value above about 0.2 ended up in the same place and the slider was a
        # switch (measured: drift 0.91 at 0.25 vs 1.06 at 1.0). With the decay
        # fixed, the fixed point is proportional to plasticity, so the control
        # means "how far from its original self is this allowed to get".
        self.W_unit += (0.02 * p * rate) * hebb \
            - (0.01 * rate) * (self.W_unit - self._W_seed)
        # Renormalise on a timer — an eigenvalue solve every frame is wasteful
        # and the radius cannot move far in 15 frames.
        self._renorm_countdown -= 1
        if self._renorm_countdown <= 0:
            self._renorm_countdown = 15
            try:
                eig = float(np.max(np.abs(np.linalg.eigvals(self.W_unit))))
                if np.isfinite(eig) and eig > 1e-9:
                    self.W_unit /= eig
            except Exception:
                self.W_unit = self._W_seed.copy()
        if not np.all(np.isfinite(self.W_unit)):
            self.W_unit = self._W_seed.copy()
        self.weight_drift = float(
            np.linalg.norm(self.W_unit - self._W_seed)
            / max(np.linalg.norm(self._W_seed), 1e-9))

    def step(self, u, drift=0.35, dt=0.033):
        """Advance the reservoir. `drift` sets the internal clock rate."""
        u = np.asarray(u, dtype=float)
        if u.shape[0] != self.n_feat:
            pad = np.zeros(self.n_feat)
            pad[:min(len(u), self.n_feat)] = u[:self.n_feat]
            u = pad
        d = float(np.clip(drift, 0.0, 1.0))
        # Advance the quasi-periodic internal clock. Rate scales with drift, so
        # even a dead-still dish keeps the state (and the harmony) moving.
        rate = 0.15 + 2.85 * d
        self.phases = (self.phases + 2 * np.pi * self._OSC_HZ * rate * dt) % (2 * np.pi)
        u_full = np.concatenate([u, np.sin(self.phases) * (0.5 + 1.5 * d),
                                 self._fb * 1.2])
        # Sub-unit radius: the clock supplies the movement, the reservoir mixes
        # and colours it, so we do not need (fragile) chaotic dynamics.
        radius = 0.92
        alpha = float(np.clip(0.35 * dt * 6.0, 0.005, 0.9))
        pre = (self.W_in @ u_full
               + radius * (self.W_unit @ self.x)
               + self._bias * 0.4)
        self._x_prev = self.x
        self.x = (1 - alpha) * self.x + alpha * np.tanh(pre)
        self._adapt(dt)
        out = self.W_out @ self.x
        pcs = out[:12] / self.temp
        pcs = np.exp(pcs - pcs.max())
        pcs /= max(pcs.sum(), 1e-9)
        density = float(1.0 / (1.0 + np.exp(-out[12])))     # 0..1
        register = float(np.tanh(out[13]))                   # -1..1
        return pcs, density, register


# ──────────────────────────────────────────────────────────────────────────────
#  Emotional arc — valence/arousal as the composer's narrative
# ──────────────────────────────────────────────────────────────────────────────
#
# Music psychology's circumplex model of affect puts emotion on two axes:
# VALENCE (negative <-> positive) and AROUSAL (calm <-> excited). The musical
# correlates are among the better-replicated findings in the field:
#
#   valence -> mode (minor/major), consonance, how resolved the harmony stays
#   arousal -> tempo, register, density, dynamics
#
# Two things drive that state here, blended by one control:
#
#   THE WATER   regularity is a valence signal (crystalline order feels
#               positive, chaos negative) and agitation is an arousal signal
#               (still/calm vs churning/excited). No arbitrary mapping needed —
#               it is the natural reading of sensors the rig already has.
#   THE ARC     a composed path through four sections so the piece has narrative
#               shape rather than only reacting: settle, build, peak, resolve.
#               Section ends carry cadences, which is what makes phrases sound
#               like sentences instead of stopping arbitrarily.
#
# This does NOT produce Beethoven. It produces the same ARCHITECTURE of tension
# and release — trajectories that build, arrive and resolve.

class EmotionArc:
    # name,        valence, arousal, cadence to close the section with
    SECTIONS = [
        ("exposition",   0.35, 0.40, "authentic"),   # state the idea, close it
        ("development", -0.30, 0.65, "half"),        # unsettle, leave hanging
        ("climax",      -0.55, 0.95, None),          # drive through, no rest
        ("resolution",   0.60, 0.30, "authentic"),   # come home
    ]

    def __init__(self, blend=0.5, section_secs=45.0, enabled=True):
        # 0 = the water alone sets the mood, 1 = follow the composed arc.
        self.blend = float(blend)
        self.section_secs = float(section_secs)
        self.enabled = bool(enabled)
        self.valence = 0.0      # -1 … +1
        self.arousal = 0.4      #  0 … 1
        self._t = 0.0
        self.section = 0
        self.cadence = None     # set when a section is closing
        self._cad_step = 0

    @property
    def section_name(self):
        return self.SECTIONS[self.section % len(self.SECTIONS)][0]

    def update(self, regularity, agitation, dt):
        """Advance the arc and fold in the water's own state."""
        if not self.enabled:
            return
        self._t += dt
        # Where are we in the section, and is it closing?
        frac = min(1.0, self._t / max(self.section_secs, 1.0))
        name, av, aa, cad = self.SECTIONS[self.section % len(self.SECTIONS)]
        nxt = self.SECTIONS[(self.section + 1) % len(self.SECTIONS)]
        # Ease toward the NEXT section's target over the last third, so the mood
        # flows into the change rather than stepping at the boundary.
        if frac > 0.66:
            k = (frac - 0.66) / 0.34
            av = av + (nxt[1] - av) * k
            aa = aa + (nxt[2] - aa) * k
        # A cadence is armed in the final stretch of a section that has one.
        self.cadence = cad if (cad and frac > 0.85) else None
        if frac >= 1.0:
            self._t = 0.0
            self.section = (self.section + 1) % len(self.SECTIONS)
            self._cad_step = 0

        # The water's own reading of mood.
        v_water = float(np.clip(regularity * 2.0 - 1.0, -1, 1))
        a_water = float(np.clip(agitation, 0, 1))
        b = float(np.clip(self.blend, 0, 1))
        tv = (1 - b) * v_water + b * av
        ta = (1 - b) * a_water + b * aa
        # Ease so the mood never jumps.
        ease = min(1.0, dt * 0.5)
        self.valence += (tv - self.valence) * ease
        self.arousal += (ta - self.arousal) * ease

    # ── the mapping: emotion -> musical parameters ──
    def mode_for(self, default="minor"):
        if self.valence > 0.25:
            return "major"
        if self.valence < -0.15:
            return "minor"
        return "dorian"

    def key_gravity(self, base):
        """Positive moods stay in key; negative ones wander (less resolved)."""
        return float(np.clip(base + 0.45 * self.valence, 0.0, 1.0))

    def tempo_mult(self):
        """High arousal shortens the clock. Geometric, so it is exactly 1.0 at
        mid arousal and the two extremes are reciprocal — the arc leans on the
        set BPM without dragging its average off it."""
        return float(1.6 ** (1.0 - 2.0 * float(np.clip(self.arousal, 0.0, 1.0))))

    def register_shift(self):
        """Arousal lifts the register; calm sinks it."""
        return int(round((self.arousal - 0.45) * 11))

    def voice_scale(self):
        """Density follows arousal — sparse and intimate, or full and grand."""
        return float(np.clip(0.45 + 0.75 * self.arousal, 0.3, 1.25))

    def velocity_mult(self):
        return float(np.clip(0.7 + 0.55 * self.arousal, 0.6, 1.3))


class HarmonicSelector:
    """Chooses a consonant chord that (a) matches what the reservoir wants,
    (b) avoids what was just played, (c) voice-leads smoothly from the last
    chord, and (d) optionally stays in key. Because every candidate is a
    consonant shape, whatever it picks is in tune by construction."""

    # Consonant chord shapes as semitone offsets from the root.
    SHAPES = {
        "maj":  [0, 4, 7],
        "min":  [0, 3, 7],
        "maj7": [0, 4, 7, 11],
        "min7": [0, 3, 7, 10],
        "dom7": [0, 4, 7, 10],
        "sus4": [0, 5, 7],
        "sus2": [0, 2, 7],
        "add9": [0, 4, 7, 14 % 12],
        "min9": [0, 3, 7, 14 % 12],
        "6":    [0, 4, 7, 9],
    }

    def __init__(self, tonic_pc=9, mode="minor", novelty=0.5, key_gravity=0.4,
                 voice_lead_weight=0.35, recency_decay=0.90):
        self.tonic_pc = int(tonic_pc) % 12
        self.mode = mode
        self.novelty = float(novelty)
        self.key_gravity = float(key_gravity)
        self.voice_lead_weight = float(voice_lead_weight)
        self.recency_decay = float(recency_decay)
        self.recency = np.zeros(12)     # decaying memory of what was played
        self.current = None             # (root_pc, shape_name, [pitch classes])

    def _diatonic(self):
        degrees, _t = HarmonyGrammar.MODES.get(self.mode,
                                               HarmonyGrammar.MODES["minor"])
        return {(self.tonic_pc + d) % 12 for d in degrees}

    def select(self, pcs_pref, prefer_root=None, prefer_bonus=4.0):
        """pcs_pref: 12-vector of desired pitch-class weights from the reservoir.

        prefer_root pushes the choice toward a particular root, which is how
        cadences are realised: the dominant to open a phrase's ending, then the
        tonic to close it. The bonus is large but not absolute, so the water
        still picks the chord's quality and voicing."""
        diatonic = self._diatonic()
        prev_pcs = self.current[2] if self.current else None
        best, best_score = None, -1e9
        for root in range(12):
            for name, offs in self.SHAPES.items():
                pcs = sorted({(root + o) % 12 for o in offs})
                # (a) how well it matches what the reservoir wants
                match = float(sum(pcs_pref[p] for p in pcs)) / len(pcs)
                # (b) penalise pitch classes played recently -> keeps it moving
                stale = float(sum(self.recency[p] for p in pcs)) / len(pcs)
                # (c) prefer chords near the previous one (smooth development)
                if prev_pcs:
                    move = float(np.mean([
                        min(PitchCircle.circ_dist(p, q) for q in prev_pcs)
                        for p in pcs]))
                else:
                    move = 0.0
                # (d) key gravity: 0 = free modulation, 1 = stay in key
                infield = sum(1 for p in pcs if p in diatonic) / len(pcs)
                # Weights are balanced so the reservoir actually decides: `match`
                # is normalised against a uniform distribution so its spread is
                # comparable to the (0..1) novelty and key terms.
                score = ((match * 12.0 - 1.0) * 1.2
                         - self.novelty * stale * 1.2
                         - self.voice_lead_weight * (move / 6.0)
                         + self.key_gravity * infield * 3.0)
                if prefer_root is not None and root == prefer_root % 12:
                    score += prefer_bonus
                if score > best_score:
                    best_score, best = score, (root, name, pcs)
        # Remember what we played so the next choice avoids repeating it.
        self.recency *= self.recency_decay
        for p in best[2]:
            self.recency[p] = min(1.0, self.recency[p] + 1.0)
        self.current = best
        return best

    @property
    def label(self):
        if not self.current:
            return "—"
        root, name, _pcs = self.current
        return f"{_NOTE_NAMES[root]}{name}"


# ──────────────────────────────────────────────────────────────────────────────
#  Motif layer — the phrase, not the note
# ──────────────────────────────────────────────────────────────────────────────
#
# The chord bed has no PHRASE: its atomic object is a single note, so there is no
# material with internal shape that can recur or be developed. This adds one.
#
# The idea is borrowed from All The Music (atm-cli), which brute-forces every
# permutation of a note set. Taken literally that is useless here — it solves
# availability, and this project's hard problem was always selection — but two
# things in it are worth having:
#
#   1. The melody becomes the UNIT of selection instead of the note.
#   2. Melody space is ADDRESSABLE. The index<->melody map is positional base-N,
#      so changing one digit changes exactly one note: motivic variation is
#      arithmetic.
#
# ATM's own weakness ("no built-in harmonic constraint") is fixed by drawing the
# alphabet from the LIVE CHORD, so every address in the space is consonant by
# construction — the same trick that keeps the chord selection in tune.
#
# We take the scheme, not the dependency: the encoding is base-N arithmetic, and
# 16.7M pre-generated MIDI files would be pure overhead.

class MotifSpace:
    """An addressable space of melodies over a given note alphabet.

    index <-> melody is positional base-N over `alphabet`, so neighbouring
    indices are melodies differing in a single note.
    """

    def __init__(self, alphabet, length=8):
        self.alphabet = list(alphabet) or [0]
        self.length = max(2, int(length))

    @property
    def n(self):
        return len(self.alphabet)

    @property
    def size(self):
        return self.n ** self.length

    def digits(self, index):
        """index -> the L digits (positions in the alphabet)."""
        n = self.n
        idx = int(index) % max(self.size, 1)
        return [(idx // (n ** i)) % n for i in range(self.length)]

    def index_of(self, digits):
        """The inverse: digits -> index."""
        n = self.n
        return sum((int(d) % n) * (n ** i) for i, d in enumerate(digits))

    def melody(self, index):
        """index -> the pitch classes of the melody."""
        return [self.alphabet[d] for d in self.digits(index)]

    def melody_from_digits(self, digits):
        """Render a contour through the CURRENT alphabet. Digits are the
        canonical form of a motif — an integer index means different things in
        different bases, so a chord change (which resizes the alphabet) would
        silently reshape the theme. Digits survive it: the contour is preserved
        and simply sounds through the new harmony, which is what a sequence is."""
        n = self.n
        return [self.alphabet[int(d) % n] for d in digits]

    def vary_digits(self, digits, k=1, rng=None):
        """Contour differing in exactly `k` positions."""
        rng = rng or np.random.default_rng()
        d = [int(x) % self.n for x in digits]
        k = int(np.clip(k, 0, min(self.length, len(d))))
        if k == 0 or self.n < 2:
            return list(d)
        for pos in rng.choice(len(d), size=k, replace=False):
            choices = [c for c in range(self.n) if c != d[pos]]
            d[pos] = int(rng.choice(choices))
        return d

    def vary(self, index, k=1, rng=None):
        """A melody differing in exactly `k` notes — the development primitive."""
        rng = rng or np.random.default_rng()
        d = self.digits(index)
        k = int(np.clip(k, 0, self.length))
        if k == 0 or self.n < 2:
            return int(index)
        for pos in rng.choice(self.length, size=k, replace=False):
            cur = d[pos]
            choices = [c for c in range(self.n) if c != cur]
            d[pos] = int(rng.choice(choices))
        return self.index_of(d)

    @staticmethod
    def distance(a, b, space):
        """How many notes two addresses differ in (0..L)."""
        da, db = space.digits(a), space.digits(b)
        return sum(1 for x, y in zip(da, db) if x != y)


class MotifPlayer:
    """Turns the standing wave into a repeating, developing phrase.

    The pattern SPELLS the motif: the strongest H0 nodes, ordered by angle, each
    contribute one digit of the address. The reservoir perturbs digits over time
    so a held pattern develops its theme instead of looping it verbatim. And an
    episodic store of (cymatic state -> address) means that when the dish returns
    to a pattern it has been in before, its theme comes back — varied, not copied.
    That is form emerging from the water's own behaviour.
    """

    def __init__(self, voicer, length=8, channel=3, vary=0.35, recall=0.25,
                 octave=1, root=45, repeats=2, div=2.0):
        self.voicer = voicer
        self.length = int(length)
        self.channel = int(channel) & 0x0F
        self.vary_amt = float(vary)
        self.recall_thresh = float(recall)
        self.octave = int(octave)       # semitone offset above the chord bed
        self.root = int(root)
        self.enabled = True

        # Play the theme, develop it, then re-address (which may recall an older
        # theme). That cycle is what gives phrases instead of a note stream.
        self.repeats = max(1, int(repeats))
        # Motif notes per chord. Low values are the point: at div=2 an 8-note
        # phrase spans four chords, so the melody arcs OVER the harmony instead
        # of running 16ths inside every chord (which was both too dense to play
        # cleanly and too busy to hear as a theme).
        self.div = max(0.25, float(div))
        self.cycles = 0
        # The motif's canonical form is its DIGITS (the contour), not an index:
        # an index means different things in different bases, so a chord change
        # would reshape the theme. Digits survive the harmony moving.
        self.contour = []
        self.step = 0                   # which note of the motif is sounding
        self._since_note = 1e9
        self._held = None               # currently sounding motif note
        self._rng = np.random.default_rng(11)
        self.episodes = collections.deque(maxlen=60)   # (features, index)
        self.recalled = False           # was this theme recalled from memory?
        self.melody = []

    def _address_from_pattern(self, nodes, space):
        """The node constellation spells the address: strongest nodes, ordered
        by angle, each mapped to a digit by its angular sector.

        Always returns a DIGIT LIST — the dish very often has no tracked nodes
        (startup, a faded pattern, a mode switch), and returning a bare index
        here made the contour an int, which then blew up on iteration."""
        if not nodes or space.n < 1:
            return [0] * space.length
        ang = []
        for t in nodes:
            dx, dy = t.get("sx", 0.5) - 0.5, t.get("sy", 0.5) - 0.5
            ang.append((np.arctan2(dy, dx) % (2 * np.pi), t))
        ang.sort(key=lambda p: p[0])
        digits = []
        for i in range(space.length):
            if not ang:
                digits.append(0); continue
            theta, t = ang[i % len(ang)]        # wrap if fewer nodes than L
            r = min(1.0, 2.0 * np.hypot(t.get("sx", .5) - .5, t.get("sy", .5) - .5))
            # angle picks the sector, radius nudges it — so both position axes
            # of the pattern take part in spelling the phrase.
            d = int((theta / (2 * np.pi) * space.n + r * space.n * 0.5)) % space.n
            digits.append(d)
        return digits

    def _recall(self, feats):
        """Nearest past cymatic state; returns its address if close enough."""
        if not self.episodes:
            return None
        f = np.asarray(feats, dtype=float)
        best, bestd = None, 1e9
        for (pf, idx) in self.episodes:
            d = float(np.linalg.norm(f - pf))
            if d < bestd:
                bestd, best = d, idx
        return best if bestd <= self.recall_thresh else None

    def new_phrase(self, nodes, feats, space):
        """Choose the contour for the next phrase: recall a past theme if the
        water has returned to a familiar state, else read it off the pattern."""
        recalled = self._recall(feats)
        if recalled is not None:
            # Familiar state: RESTATE its theme exactly. Variation is the job of
            # the development step between statements, which gives theme →
            # variation → theme rather than a walk that wanders off the idea.
            # (Varying here instead made every restatement a different
            # single-note mutation of the canonical theme, so successive
            # phrases hopped around it rather than developing.)
            self.contour = list(recalled)
            self.recalled = True
        else:
            # Genuinely new state: read the theme off the pattern and remember
            # it. Only unfamiliar states are stored, so the memory stays a set
            # of DISTINCT states each with one theme, rather than filling with
            # near-duplicates that recall would then pick between at random.
            self.contour = self._address_from_pattern(nodes, space)
            self.recalled = False
            self.episodes.append((np.asarray(feats, dtype=float),
                                  list(self.contour)))
        self.melody = space.melody_from_digits(self.contour)
        self.step = 0

    def update(self, nodes, feats, space, note_ms, reservoir_x, dt):
        """Sequence the motif, one note per `note_ms`."""
        if not self.enabled:
            return
        # No pattern, no melody. Without this the contour degenerates to a
        # single repeated note; the chord bed carries on regardless.
        if not nodes:
            self.all_off()
            return
        if not self.contour or space.n < 1:
            self.new_phrase(nodes, feats, space)
        # Re-render through the current chord every frame: the contour is fixed,
        # the harmony under it is not.
        self.melody = space.melody_from_digits(self.contour)
        self._since_note += dt * 1000.0
        if self._since_note < note_ms:
            return
        # Carry the overshoot rather than zeroing it: a frame is ~33 ms, so
        # zeroing loses up to a frame every beat and the melody runs measurably
        # flat of the BPM asked for. Clamped so a stall cannot bank a burst.
        self._since_note = min(self._since_note - note_ms, note_ms)

        # End of the phrase. Develop it for `repeats` cycles, then re-address —
        # which is where a familiar cymatic state can bring its theme back.
        if self.step >= space.length:
            self.cycles += 1
            if self.cycles >= self.repeats:
                self.cycles = 0
                self.new_phrase(nodes, feats, space)
            else:
                # The reservoir decides how far it mutates: a restless state
                # varies more digits, so the theme evolves with the network.
                drive = float(np.clip(np.abs(reservoir_x).mean() * 1.5, 0, 1))
                # Probabilistic rather than rounded: rounding gave the slider
                # only three outcomes (0, 1 or 2 notes), so most of its travel
                # did nothing. Taking the fractional part as a probability makes
                # the average equal the setting, so intermediate values mean
                # "vary a note some of the time".
                amt = self.vary_amt * drive * 2.0
                k = int(amt) + (1 if self._rng.random() < (amt - int(amt)) else 0)
                if k > 0:
                    self.contour = space.vary_digits(self.contour, k=k,
                                                     rng=self._rng)
                self.melody = space.melody_from_digits(self.contour)
                self.step = 0

        pc = self.melody[self.step % len(self.melody)]
        base = self.root + 12 * (self.octave + 1)
        note = int(np.clip(base + ((pc - base) % 12), 24, 100))
        self._emit(note)
        self.step += 1

    def _emit(self, note):
        key = ("motif", 0)
        if self._held == note:
            return
        if self._held is not None:
            self.voicer.voice_off(key)
        nf = _just_note_float(note, self.root) if self.voicer.just else float(note)
        self.voicer.voice_on(key, nf, 96)
        self._held = note

    @property
    def index(self):
        """Display only — the contour read as a number."""
        n = max(len(set(self.contour)) + 1, 2)
        return sum(int(d) * (n ** i) for i, d in enumerate(self.contour))

    def all_off(self):
        if self._held is not None:
            self.voicer.voice_off(("motif", 0))
            self._held = None
        self.melody = []
        self.contour = []
        self.step = 0


class HarmonicVoicer:
    """Assigns the current harmonic field to the live topology. Each tracked
    loop/node keeps its identity and sustain, but its pitch is a MEMBER of the
    chord the reservoir chose — position decides which member and which octave,
    so the pattern still shapes the music while the harmony develops on its own.
    """

    def __init__(self, voicer, root=45, mode="minor", octaves=3, max_voices=10,
                 drift=0.35, novelty=0.5, key_gravity=0.4, bpm=72.0,
                 min_age=1, tempo_sense=0.5,
                 motif=True, motif_len=8, motif_div=2.0, motif_vary=0.35,
                 motif_recall=0.25):
        self.voicer = voicer
        self.root = int(root)
        self.octaves = float(octaves)
        self.max_voices = int(max_voices)
        # ── One master tempo ──
        # BPM is the FELT PULSE: one beat = one motif note, the thing you would
        # tap your foot to. Everything else in the timing is derived from it, so
        # there is exactly one number to turn:
        #     beat_ms  = 60000 / bpm            one melody note
        #     step_ms  = beat_ms * motif.div    one chord ("notes per chord")
        #     hold_ms  = a fraction of the beat (see _derive_timing)
        # Previously step ms, hold ms, tempo and the emotional arc each scaled
        # the clock independently and multiplicatively, so a chord set to 15 s
        # actually landed anywhere between 2.4 s and 24 s.
        self.bpm_set = float(bpm)
        self.min_age = int(min_age)
        self.drift = float(drift)
        self.net = ReservoirNet()
        # The codex is the network's long memory: what each form of the dish has
        # sounded like, and what tends to follow it. `codex_amt` is how much
        # that census is allowed to steer the harmony against the reservoir's
        # own preference. Attached by run(); harmless when absent.
        self.codex = None
        self.codex_amt = 0.4
        self._morph_id = None
        self.codex_recall = 0.0       # read by the status line before the first update in lean mode
        self.sel = HarmonicSelector(tonic_pc=int(root) % 12, mode=mode,
                                    novelty=novelty, key_gravity=key_gravity)
        # Melodic layer over the chord bed. Its alphabet is the live chord, so
        # the phrase is consonant by construction.
        # Emotional narrative: a composed arc blended with the water's own mood.
        self.emotion = EmotionArc()
        # The arc modulates AROUND the user's key-gravity setting, so keep the
        # unmodulated value; deriving it from sel.key_gravity each frame would
        # compound the offset.
        self._key_gravity_base = float(key_gravity)
        self.motif = MotifPlayer(voicer, root=int(root), length=motif_len,
                                 div=motif_div, vary=motif_vary,
                                 recall=motif_recall)
        self.motif_on = bool(motif)
        self._space = None
        self._active = {}          # key -> note
        self._next = 1
        # A voice's pitch comes from its node's angle, so a node sitting on the
        # boundary between two chord tones flips every frame and retriggers
        # endlessly — measured at 37 note-ons/sec, which glitches conventional
        # synths. Each voice must hold a note for a while before it may change.
        # This is plumbing, not a musical choice, so it is derived from the beat
        # rather than exposed: long enough to swallow the flicker, always well
        # short of a beat so it never becomes a tempo control of its own.
        self.hold_frac = 0.35      # of one beat
        self.hold_floor_ms = 90.0  # never shorter than this, however fast
        self.hold_ceil_ms = 1500.0
        self._held_since = {}      # key -> ms of age for the current note
        # Voices follow the strongest N features, but persistence wobbles, so
        # nodes flap in and out of that set every frame. Without a grace period
        # each flap is a note-off/note-on pair — measured 658 of 670 note-ons at
        # the slowest tempo were this churn, not the chord clock. A voice whose
        # feature goes missing is held this long before it is released, which
        # turns flicker into sustain (the graceFrames idea from LoopVoicer).
        self._missing = {}         # key -> ms the feature has been absent
        # ── Water-clocked tempo ──
        # A fixed clock makes the piece plod regardless of what the dish does.
        # The water pushes and pulls AROUND the set BPM — it does not replace
        # it. The swing is symmetric in log-tempo and centred on mid agitation,
        # so the average tempo really is the BPM you dialled in. (It used to be
        # `1 + ts*2.5*(1-agitation)`, which could only ever speed things UP: at
        # the default +0.5 a locked resonance — which is by definition a still
        # dish — ran 2.25x fast, actively fighting every attempt to slow down.)
        #   tempo_sense > 0 : STILL dish runs fast, churn slows down. A settled
        #       standing wave is the good state, so it gets the momentum; and
        #       since churn already floods the stream with topological events,
        #       slowing there is compensatory rather than compounding.
        #   tempo_sense < 0 : the inverse (agitation drives, as the Swift
        #       PolyMapper did).
        #   tempo_sense = 0 : fixed clock, exactly the set BPM.
        self.tempo_depth = 2.2     # widest ratio either side of the set BPM
        # A topological break (the crystal letting go) also fires a chord change
        # early, which lands as a natural downbeat.
        self.tempo_sense = float(tempo_sense)
        self._agitation = 0.0      # smoothed 0..1
        self._prev_reg = None
        self.bpm = 0.0             # live (after water + arc), for display
        # Chord clock accumulates dt rather than reading the wall clock, so it
        # advances with the frames actually processed (frame-rate independent,
        # and testable offline without sleeping in real time).
        self._since_step = 1e9     # force a chord on the first update
        self._since_beat = 0.0     # the bed's pulse; voices move only on it
        self._register = 0.0
        self.sounding = 0
        # Live inference state, for the neural readout panel.
        self.last_pcs = np.full(12, 1 / 12.0)
        self.last_density = 0.5
        self.last_input = np.zeros(8)
        # Rolling history of the reservoir state. A still frame cannot show
        # evolution, and evolution is the entire point of this network — so the
        # panel also plots state-over-time, where the drift is actually visible.
        self.history = collections.deque(maxlen=400)
        self.chord_marks = collections.deque(maxlen=400)   # 1 where the chord changed

    @property
    def label(self):
        return self.sel.label

    def set_params(self, root=None, mode=None, octaves=None, max_voices=None,
                   drift=None, novelty=None, key_gravity=None, bpm=None,
                   tempo_sense=None, motif=None,
                   motif_div=None, motif_vary=None, emotion=None,
                   emotion_blend=None, emotion_secs=None,
                   plasticity=None, codex_amt=None):
        if emotion is not None:
            self.emotion.enabled = bool(emotion)
        if emotion_blend is not None:
            self.emotion.blend = float(emotion_blend)
        if emotion_secs is not None:
            self.emotion.section_secs = float(emotion_secs)
        if motif is not None:
            self.motif_on = bool(motif)
            if not self.motif_on:
                self.motif.all_off()
        if motif_div is not None:
            self.motif.div = max(0.25, float(motif_div))
        if motif_vary is not None:
            self.motif.vary_amt = float(motif_vary)
        if tempo_sense is not None:
            self.tempo_sense = float(tempo_sense)
        if root is not None:
            self.root = int(root); self.sel.tonic_pc = int(root) % 12
        if mode is not None:
            self.sel.mode = mode
        if octaves is not None:
            self.octaves = float(octaves)
        if max_voices is not None:
            self.max_voices = int(max_voices)
        if drift is not None:
            self.drift = float(drift)
        if novelty is not None:
            self.sel.novelty = float(novelty)
        if key_gravity is not None:
            self._key_gravity_base = float(key_gravity)
            self.sel.key_gravity = float(key_gravity)
        if bpm is not None:
            self.bpm_set = max(1.0, float(bpm))
        if plasticity is not None:
            self.net.plasticity = float(np.clip(plasticity, 0.0, 1.0))
        if codex_amt is not None:
            self.codex_amt = float(np.clip(codex_amt, 0.0, 1.0))

    def _derive_timing(self, speed):
        """Everything the clock needs, from the one master. `speed` is the
        combined water + arc swing around the set BPM (1.0 = exactly the set
        BPM). Returns (beat_ms, step_ms, hold_ms)."""
        beat_ms = max(40.0, 60000.0 / max(self.bpm_set, 1.0) / max(speed, 1e-3))
        step_ms = beat_ms * max(0.25, self.motif.div)   # "notes per chord"
        hold_ms = float(np.clip(beat_ms * self.hold_frac,
                                self.hold_floor_ms, self.hold_ceil_ms))
        # A hold longer than the beat would freeze pitches for whole notes at
        # a time, so the floor never outranks the beat itself.
        hold_ms = min(hold_ms, beat_ms * 0.9)
        return beat_ms, step_ms, hold_ms

    def update(self, tracked, features, dt):
        """tracked: the live loops/nodes. features: cymatic feature dict.
        Runs with or without a MIDI port: this is the music deciding, and the
        voicer decides where (if anywhere) those decisions go."""
        # ── The reservoir runs every frame, so its state keeps evolving even
        # when the dish is perfectly still. This is what breaks the repetition.
        u = np.array([
            features.get("regularity", 0.0),
            features.get("fold", 0) / 8.0,
            min(features.get("n1", 0) / 60.0, 1.5),
            min(features.get("jitter", 0.0) / 8.0, 1.5),
            features.get("energy", 0.3),
            features.get("cx", 0.5) - 0.5,
            features.get("cy", 0.5) - 0.5,
            min(features.get("n_triangles", 0) / 30.0, 1.5),
        ], dtype=float)
        pcs_pref, density, register = self.net.step(u, self.drift, dt)
        self._register += (register - self._register) * 0.05

        # ── The codex steers, it does not dictate ──
        # Two priors, blended into the reservoir's own preference: what this
        # form of the dish has sounded like BEFORE, and what usually comes
        # AFTER it. The second is weighted by how reliably that succession has
        # held, so a form that goes somewhere different every time contributes
        # nothing rather than noise.
        self.codex_recall = 0.0
        if self.codex is not None and self.codex.enabled and self.codex_amt > 0:
            self._morph_id = self.codex.describe(features, len(tracked))
            here = self.codex.prior(self._morph_id)
            ahead, _nxt, conf = self.codex.predict(self._morph_id)
            w = float(np.clip(self.codex_amt, 0.0, 1.0))
            if here is not None:
                pcs_pref = (1.0 - 0.55 * w) * pcs_pref + (0.55 * w) * here
                self.codex_recall = w
            if ahead is not None and conf > 0.35:
                # Lean toward the successor in proportion to confidence: the
                # harmony arrives slightly before the water does, which is what
                # makes it sound like it MEANT to go there.
                lean = 0.3 * w * conf
                pcs_pref = (1.0 - lean) * pcs_pref + lean * ahead
                self.codex_recall = max(self.codex_recall, conf)
            s = pcs_pref.sum()
            if s > 1e-9:
                pcs_pref = pcs_pref / s
        # Keep the last readout for the live neural panel.
        self.last_pcs = pcs_pref
        self.last_density = density
        self.last_input = u

        # ── Water-clocked tempo: how hard is the dish actually moving? ──
        reg_now = float(features.get("regularity", 0.0))
        agit = float(np.clip(features.get("jitter", 0.0) / 6.0, 0.0, 1.0))
        self._agitation += (agit - self._agitation) * min(1.0, dt * 2.0)
        ts = float(np.clip(self.tempo_sense, -1.0, 1.0))
        # Log-symmetric swing: `still` runs +1 (dead calm) to -1 (churning), so
        # a mid-agitation dish sits at exactly 1.0 and the two extremes are
        # reciprocal. depth**+1 is as fast as depth**-1 is slow.
        depth = self.tempo_depth ** abs(ts)
        still = 1.0 - 2.0 * self._agitation
        speed = depth ** (np.sign(ts) * still) if ts != 0 else 1.0
        # ── Emotional arc: advance it, then let it modulate the musical
        # parameters AROUND the user's slider settings (never replacing them). ──
        self.emotion.update(reg_now, self._agitation, dt)
        if self.emotion.enabled:
            self.sel.mode = self.emotion.mode_for(self.sel.mode)
            self.sel.key_gravity = self.emotion.key_gravity(self._key_gravity_base)
            speed = speed / self.emotion.tempo_mult()

        beat_ms, step_ms, hold_ms = self._derive_timing(speed)
        self.bpm = 60000.0 / max(beat_ms, 1.0)

        # A Faraday break — the crystal letting go — is a natural downbeat, so
        # let it change the chord early instead of waiting out the clock.
        broke = (self._prev_reg is not None and (self._prev_reg - reg_now) > 0.10)
        self._prev_reg = reg_now

        # ── The chord changes on its own clock, not every frame.
        self._since_step += dt * 1000.0
        changed = False
        on_clock = self._since_step >= step_ms
        if on_clock or self.sel.current is None \
                or (broke and self._since_step >= step_ms * 0.35):
            # Same overshoot carry as the melody clock — but only when the
            # chord actually landed on the beat. A Faraday break fires early
            # and is a new downbeat, so that case restarts the bar from zero.
            self._since_step = (min(self._since_step - step_ms, step_ms)
                                if on_clock else 0.0)
            prev = self.sel.current
            # Cadence: a closing section asks for the dominant, then the tonic —
            # the punctuation that makes a phrase end like a sentence.
            prefer = None
            if self.emotion.enabled and self.emotion.cadence:
                if self.emotion._cad_step == 0:
                    prefer = (self.root + 7) % 12          # V
                    self.emotion._cad_step = 1
                elif self.emotion.cadence == "authentic":
                    prefer = self.root % 12                # -> I
                    self.emotion._cad_step = 2
            self.sel.select(pcs_pref, prefer_root=prefer)
            changed = (prev is None or prev[:2] != self.sel.current[:2])
            # File this chord under the dish's current form. Done on the chord
            # clock rather than every frame, so one visit means one chord and a
            # slow tempo does not inflate the census.
            if self.codex is not None and self._morph_id is not None \
                    and self.sel.current is not None:
                played = np.zeros(12)
                for pc in self.sel.current[2]:
                    played[int(pc) % 12] += 1.0
                self.codex.observe(self._morph_id, played)
        self.history.append(self.net.x.astype(np.float32).copy())
        self.chord_marks.append(1 if changed else 0)

        field = self.sel.current[2] if self.sel.current else [self.root % 12]

        # ── The bed moves ON THE BEAT ──
        # It used to be a continuous process that merely happened to be rate
        # limited, so it kept sounding notes between beats no matter how slow
        # the tempo: at 3 BPM — a 20-second beat — it still fired 2 notes per
        # second, which is what "still too fast at 3 BPM" actually was. Freezing
        # it between beats is what makes BPM the master of everything audible.
        self._since_beat += dt * 1000.0
        beat_now = self._since_beat >= beat_ms
        if beat_now:
            self._since_beat = min(self._since_beat - beat_ms, beat_ms)
        if not self._active:
            beat_now = True      # first sound must not wait out a whole beat

        # ── Voices: same lifecycle as the loop conductor, but pitched from the
        # harmonic field instead of a fixed scale slot.
        alive = [t for t in tracked
                 if t.get("life", 0) > 0 and t.get("age", 0) >= self.min_age]
        alive.sort(key=lambda t: -t.get("persistence", t.get("normP", 0.0)))
        vscale = self.emotion.voice_scale() if self.emotion.enabled else 1.0
        n_top = max(2, int(self.max_voices * (0.4 + 0.6 * density) * vscale))
        top = alive[:n_top]
        # Hysteresis: a voice already sounding keeps its place while its feature
        # is anywhere in the WIDER band. Persistence wobbles across the top-N
        # boundary constantly, so without this the same feature is dropped and
        # re-voiced over and over — measured 616 re-births in 5 minutes at 3 BPM,
        # every one of them a note-on. Getting in is competitive; staying in is
        # not.
        keep = {t.get("_harm_key") for t in alive[:int(n_top * 1.6) + 1]}

        if not beat_now:
            # Frozen between beats: hold what is sounding, age the timers only.
            self.sounding = len(self._active)
            for key in self._active:
                self._held_since[key] = self._held_since.get(key, 0.0) + dt * 1000.0
            self._missing = {k: v for k, v in self._missing.items()
                             if k in self._active}
            return self._melody_layer(top, u, field, beat_ms, dt)

        current = set()
        placed = []          # notes already placed this frame (clash avoidance)
        for t in top:
            key = t.get("_harm_key")
            if key is None:
                key = ("harm", self._next); self._next += 1
                t["_harm_key"] = key
            note = self._note_for(t, field, placed)
            cur = self._active.get(key)
            placed.append(note)
            if cur != note:
                if key in self._active:
                    self.voicer.voice_off(key)
                nf = _just_note_float(note, self.root) if self.voicer.just \
                    else float(note)
                vmul = self.emotion.velocity_mult() if self.emotion.enabled else 1.0
                vel = int(np.clip((t.get("persistence",
                                         t.get("normP", 0.4)) * 240 + 40) * vmul,
                                  1, 127))
                self.voicer.voice_on(key, nf, vel)
                self._active[key] = note
                self._held_since[key] = 0.0
            else:
                self._held_since[key] = self._held_since.get(key, 0.0) + dt * 1000.0
            current.add(key)

        # Release, on the beat, only what has fallen out of the WIDE band. A
        # voice inside `keep` but outside `top` simply keeps sounding its
        # current note — that is the hysteresis doing its job.
        for key in list(self._active):
            if key in current or key in keep:
                self._missing.pop(key, None)
                continue
            gone = self._missing.get(key, 0.0) + beat_ms
            self._missing[key] = gone
            if gone >= max(250.0, hold_ms):
                self.voicer.voice_off(key)
                del self._active[key]
                self._held_since.pop(key, None)
                self._missing.pop(key, None)
        self.sounding = len(self._active)

        # ── Close the loop: the network hears what it just played ──
        # Read from the notes actually sounding, not from the chord it chose,
        # so what feeds back is what the dish and the voice allocation really
        # produced — including the notes it could not fit.
        fb = np.zeros(12)
        for note in self._active.values():
            fb[int(note) % 12] += 1.0
        if self.motif._held is not None:
            fb[int(self.motif._held) % 12] += 1.5   # the melody leads the ear
        self.net.set_feedback(fb)

        self._melody_layer(top, u, field, beat_ms, dt)

    def _melody_layer(self, top, u, field, beat_ms, dt):
        """The melodic line over the chord bed. Its alphabet is the current
        chord, so the phrase is in tune by construction; the address is kept
        across chord changes, so the motif's CONTOUR survives and is heard as a
        sequence rather than a new idea.

        Runs every frame, not just on beats: the motif keeps its own note clock
        and must be able to land between the bed's pulses."""
        if self.motif_on:
            if self._space is None or self._space.alphabet != list(field) \
                    or self._space.length != self.motif.length:
                self._space = MotifSpace(field, self.motif.length)
            # One beat, one melody note — that is what the BPM master means.
            note_ms = max(60.0, beat_ms)
            self.motif.root = self.root
            self.motif.update(top, u, self._space, note_ms, self.net.x, dt)
        elif self.motif._held is not None:
            self.motif.all_off()

    def _note_for(self, t, field, placed=()):
        """Angle picks WHICH chord member; radius picks the octave. The chord
        members change over time, so the same position sings a new note as the
        harmony develops."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        theta = np.arctan2(dy, dx) % (2 * np.pi)
        r = min(1.0, 2.0 * np.hypot(dx, dy))
        idx = min(int(theta / (2 * np.pi) * len(field)), len(field) - 1)
        pc = field[idx]
        octv = int(round((1 - r) * self.octaves))
        # Register drift shifts WHERE we place the note, not the note itself:
        # it must be folded into the base before the pitch class is resolved, or
        # it would shift the note off the chord and break the harmony.
        emo = self.emotion.register_shift() if self.emotion.enabled else 0
        base = self.root + 12 * octv + int(round(self._register * 6)) + emo
        note = base + ((pc - base) % 12)          # exactly this pitch class
        # Spread voicing: some consonant chords contain a semitone (a maj7's 7th
        # sits one below the root). Voiced adjacently that reads as a harsh minor
        # 2nd, so push it an octave clear — same chord, open voicing.
        for _ in range(3):
            if any(abs(note - p) == 1 for p in placed):
                note += 12
            else:
                break
        if note > 96:
            note -= 24
        return int(np.clip(note, 24, 96))

    def all_off(self):
        for key in list(self._active):
            self.voicer.voice_off(key)
        self._active.clear()
        self.motif.all_off()
        self.sounding = 0


# ──────────────────────────────────────────────────────────────────────────────
#  Oscillator field — the hypergraph AS a coupled-oscillator neural network
# ──────────────────────────────────────────────────────────────────────────────
#
# Each tracked node is an oscillator. Along the Delaunay edges the oscillators
# pull each other's FREQUENCY toward simple ratios — that pull IS the message
# passing, and simple-ratio locking IS consonance, so the network "computing"
# (nodes synchronising) and the music "resolving" (a chord settling) are the same
# event (a Kuramoto / oscillatory neural network). That chord is the audible
# music. The water itself is driven by a SINGLE steady carrier (the resonance
# frequency the finder holds) — a chord of tones would just muddy the standing
# wave. The network's only physical act is to modulate that one carrier's
# AMPLITUDE (a homeostat, the seat for a learned controller): push up when the
# standing wave is weak, ease off when it turns chaotic — information layered on
# the carrier, the loop closed through amplitude, not by replacing the drive.

class OscillatorField:
    # Consonant frequency ratios the coupling snaps neighbours toward. Unison
    # (1.0) is deliberately excluded: with it in, strong coupling collapses every
    # oscillator onto one pitch (maximal sync, musically dead). Without it,
    # neighbours settle into thirds/fourths/fifths/octaves — a real chord.
    JUST_RATIOS = np.array([1/2, 3/5, 2/3, 3/4, 4/5,
                            5/4, 4/3, 3/2, 5/3, 2.0])

    def __init__(self, voicer, drive_lo=28.0, drive_hi=120.0,
                 coupling=0.25, music_transpose=24, max_osc=14, min_age=2):
        self.voicer = voicer
        self.drive_lo = float(drive_lo)     # only used to seed music pitch range
        self.drive_hi = float(drive_hi)
        self.coupling = float(coupling)     # frequency-pull strength (message rate)
        self.music_transpose = int(music_transpose)
        self.max_osc = int(max_osc)
        self.min_age = int(min_age)
        # The physical drive stays a SINGLE steady carrier (the resonance freq).
        # The network only modulates that carrier's AMPLITUDE around resonance —
        # push up when the standing wave is weak, back off when it turns chaotic.
        self.amp_mod = 1.0                  # carrier amplitude multiplier
        self.held = {}                      # osc id -> midi note (audible)
        self._next = 1
        self.consonance = 0.0               # 0..1 how locked to simple ratios

    @property
    def enabled(self):
        return self.voicer.can_sound

    def _natural_freq(self, t):
        """Seed frequency from node position: inner nodes high, rim low (log)."""
        dx, dy = t["sx"] - 0.5, t["sy"] - 0.5
        r = min(1.0, 2.0 * np.hypot(dx, dy))
        return self.drive_lo * (self.drive_hi / self.drive_lo) ** (1.0 - r)

    def update(self, tracked_h0, features, dt):
        """features: dict with 'n1','jitter','regularity','energy'. dt seconds."""
        if not self.enabled:
            return
        alive = [t for t in tracked_h0
                 if t.get("life", 0) > 0 and t.get("age", 0) >= self.min_age]
        alive.sort(key=lambda t: -t.get("normP", t.get("persistence", 0.0)))
        nodes = alive[:self.max_osc]

        # Assign an oscillator to each node (persist its freq across frames).
        for t in nodes:
            if "_osc_id" not in t or "_osc_freq" not in t:
                t["_osc_id"] = self._next
                self._next += 1
                t["_osc_freq"] = self._natural_freq(t)

        # Delaunay adjacency among the current oscillators = the coupling graph.
        adj = self._adjacency(nodes)

        # ── Message passing: pull each frequency toward simple ratios of its
        # neighbours. Consonant locking = synchronisation = the computation. ──
        freqs = np.array([t["_osc_freq"] for t in nodes])
        new_freqs = freqs.copy()
        locked = []
        for i, t in enumerate(nodes):
            nbrs = adj.get(i, [])
            if not nbrs:
                continue
            pulls = []
            for j in nbrs:
                target = self._nearest_consonant(freqs[i], freqs[j])
                pulls.append(target - freqs[i])
                locked.append(abs(freqs[i] - target) / max(freqs[i], 1e-6))
            new_freqs[i] += self.coupling * dt * float(np.mean(pulls))
        new_freqs = np.clip(new_freqs, self.drive_lo, self.drive_hi)
        for i, t in enumerate(nodes):
            t["_osc_freq"] = float(new_freqs[i])
        # Consonance = how close neighbours already sit to a simple ratio (1=locked)
        self.consonance = float(1.0 - min(1.0, np.mean(locked))) if locked else 0.0

        # ── Network modulates the SINGLE carrier's amplitude (homeostat; seat
        # for a learned controller). The drive frequency never changes — only how
        # hard the one resonance tone is pushed. Weak standing wave → push up;
        # chaotic → ease off so it can settle. ──
        n1 = features.get("n1", 0)
        jitter = features.get("jitter", 0.0)
        weak = n1 < 8
        chaotic = jitter > 5.0
        target = 1.25 if weak else (0.7 if chaotic else 1.0)
        self.amp_mod += (target - self.amp_mod) * min(1.0, dt * 1.5)

        # ── The music is the coupled oscillators (the message-passing chord),
        # transposed into the audible register. The carrier is heard by the water,
        # this by you. ──
        current = set()
        for t in nodes:
            oid = t["_osc_id"]
            midi_f = 69.0 + 12.0 * np.log2(max(t["_osc_freq"], 1e-6) / 440.0) \
                + self.music_transpose
            note = int(np.clip(round(midi_f), 0, 127))
            vel = int(np.clip(t.get("normP", 0.5) * 90 + 30, 1, 127))
            if self.held.get(oid) != note:
                self.voicer.voice_on(("osc", oid), midi_f, vel)
                self.held[oid] = note
            current.add(oid)
        for oid in [o for o in self.held if o not in current]:
            self.voicer.voice_off(("osc", oid))
            del self.held[oid]

    def _nearest_consonant(self, fi, fj):
        """Nearest frequency to fi that is a simple ratio of neighbour fj."""
        cands = self.JUST_RATIOS * fj
        return float(cands[int(np.argmin(np.abs(cands - fi)))])

    @staticmethod
    def _adjacency(nodes):
        adj = {}
        if not HAVE_SCIPY_DELAUNAY or len(nodes) < 4:
            # fall back to a ring so coupling still happens
            n = len(nodes)
            for i in range(n):
                adj[i] = [(i - 1) % n, (i + 1) % n] if n > 1 else []
            return adj
        pts = np.array([[t["sx"], t["sy"]] for t in nodes])
        try:
            tri = _SciDelaunay(pts)
        except Exception:
            return {i: [] for i in range(len(nodes))}
        for (a, b, c) in tri.simplices:
            for u, v in ((a, b), (b, c), (a, c)):
                adj.setdefault(int(u), set()).add(int(v))
                adj.setdefault(int(v), set()).add(int(u))
        return {k: list(v) for k, v in adj.items()}

    def all_off(self):
        for oid in list(self.held):
            self.voicer.voice_off(("osc", oid))
        self.held.clear()
        self.amp_mod = 1.0


def render_surface_panel(view, w, h):
    """The water's surface as surface.py measured it: the height map (red
    up, blue down) and, beside it, what it reads in words: the shapes the
    water is making, each with its size and angle, and how sure it is."""
    BG = (10, 10, 18)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f9, f11 = _hg_font(9), _hg_font(11)
    dim, fg = (120, 120, 150), (205, 205, 225)
    L = view.latest
    side = max(40, min(h - 24, w // 2 - 10))
    eta = L.get("map") if L else None
    if eta is not None:
        v = float(np.nanmax(np.abs(eta))) or 1.0
        z = np.nan_to_num(eta / v, nan=0.0)
        rgb = np.stack([np.where(z > 0, 1.0, 1.0 + z), 1.0 - np.abs(z), np.where(z < 0, 1.0, 1.0 - z)], axis=-1)
        rgb = (np.clip(rgb, 0, 1) * 235).astype(np.uint8)
        rgb[np.isnan(eta)] = BG
        img.paste(Image.fromarray(rgb).resize((side, side), Image.NEAREST), (8, 18))
        draw.text((8, 4), f"the water's surface, measured (red up, blue down; ±{v * 1000:.0f} um)",
                  fill=dim, font=f9)
    else:
        draw.text((8, 4), "the water's surface, measured", fill=dim, font=f9)
    x0, y = side + 20, 22
    for line in textwrap.wrap(view.status(), width=max(20, (w - x0) // 6)):
        draw.text((x0, y), line, fill=fg, font=f9)
        y += 13
    if L and L.get("steady"):
        y += 6
        draw.text((x0, y), "held over the last readings:", fill=dim, font=f9)
        y += 13
        for m, nn, size in L["steady"][:6]:
            what = "rings" if m == 0 else f"{2 * m} lobes"
            draw.text((x0, y), f"({m},{nn})  {what}, {size * 1000:.0f} um", fill=fg, font=f9)
            y += 13
    return img


def render_vision_panel(view, w, h):
    """The vision (live_fit.py): the camera's view of the water beside the
    redraw of the water from the equation it fitted (the lamp's light moved
    by that water's slope), and what it reads: locked or looking, how well
    the redraw matches against flat water's, and the shapes it holds."""
    BG = (10, 10, 18)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f9 = _hg_font(9)
    dim, fg, ok, bad = (120, 120, 150), (205, 205, 225), (120, 220, 150), (235, 170, 90)
    L = view.latest
    side = max(40, min(h - 16, (w - 150) // 2))
    if L and L.get("camera") is not None:
        for i, (key, label) in enumerate((("camera", "camera"), ("redraw", "redraw"))):
            pic = Image.fromarray(L[key]).convert("RGB").resize((side, side), Image.BILINEAR)
            img.paste(pic, (4 + i * (side + 4), 14))
            draw.text((4 + i * (side + 4), 2), label, fill=dim, font=f9)
    else:
        draw.text((4, 2), "vision: camera | redraw", fill=dim, font=f9)
    x0, y = 2 * side + 14, 2
    width = max(12, (w - x0 - 4) // 6)
    lines = []
    if L and L.get("lines") and not L.get("mixed"):
        head = L["lines"][0]
        lines.append(("LOCKED" if L.get("locked") else "looking", ok if L.get("locked") else bad))
        # the daisy read says how many level points fall on the camera's
        # daisies; the redraw fit says how well its redraw matches
        lines.append((L.get("score") or f"match {L['match']:.2f}  flat {L['flat']:.2f}", fg))
        for m, nn, A, ang, k, share in (L.get("held") or [])[:4]:
            if share >= 0.05:
                lines.append((f"({m},{nn}) {A * 1000:.0f}um {ang:.0f}° {share:.0%}", fg))
        if L.get("equation"):
            for part in textwrap.wrap(L["equation"], width=width)[:6]:
                lines.append((part, dim))
        del head
    else:
        for part in textwrap.wrap(str(view.status()), width=width):
            lines.append((part, fg))
    for text, colour in lines:
        if y > h - 12:
            break
        draw.text((x0, y), text, fill=colour, font=f9)
        y += 12
    return img


def render_neural_panel(harmonic, w, h):
    """The network drawn as a network: input layer (cymatic features) -> the
    recurrent reservoir -> output layer (12 pitch classes), nodes and edges.

    Node fill = live activation. Edge colour = weight sign, opacity = |weight|.
    Every weight is random and frozen, so the edges never change — what animates
    is the node activations and the recurrent state travelling through them.
    Chosen chord tones light up green in the output layer."""
    BG = (10, 10, 18)
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img, "RGBA")
    f9, f11 = _hg_font(9), _hg_font(11)
    if harmonic is None:
        draw.text((10, h // 2 - 6), "neural readout — switch Mode to 'harmony'",
                  fill=(90, 90, 120), font=f11)
        return img

    net = harmonic.net
    n = net.n_units
    narrow = w < 700                       # column layout vs full-width strip
    # The bottom of the panel is a scrolling history of the reservoir state.
    # The diagram alone is nearly static (the weights are frozen, so only tiny
    # node-brightness changes) — the history is where the drift is legible.
    hist_h = max(46, int(h * 0.30))
    diag_h = h - hist_h - 12
    top, bot = (16 if narrow else 20), diag_h - 4
    span = max(20, bot - top)
    r_in, r_res, r_on, r_off = (5, 3, 6, 4) if narrow else (7, 5, 8, 6)

    def col_at(items, x):
        """Evenly space `items` nodes vertically at column x."""
        if items == 1:
            return [(x, (top + bot) / 2)]
        step = span / (items - 1)
        return [(x, top + i * step) for i in range(items)]

    # Columns: input | reservoir (2 stacks, it is one recurrent pool) | output
    half = (n + 1) // 2
    if narrow:
        x_in, x_r1, x_r2, x_out = w * 0.11, w * 0.38, w * 0.60, w * 0.87
    else:
        x_in, x_r1, x_r2, x_out = w * 0.06, w * 0.34, w * 0.56, w * 0.90
    p_in = col_at(8, x_in)
    p_r1 = col_at(half, x_r1)
    p_r2 = col_at(n - half, x_r2)
    p_res = p_r1 + p_r2
    p_out = col_at(12, x_out)

    def edges(src, dst, W, colp, coln, keep=0.12, wmax=None):
        """Draw the strongest `keep` fraction of connections."""
        A = np.abs(W)
        if A.size == 0:
            return
        thr = np.quantile(A, 1 - keep)
        vmax = wmax or (float(A.max()) or 1.0)
        for j in range(W.shape[0]):
            for i in range(W.shape[1]):
                v = W[j, i]
                if abs(v) < thr:
                    continue
                a = int(np.clip(abs(v) / vmax, 0, 1) * 110) + 15
                c = (colp if v >= 0 else coln) + (a,)
                draw.line([src[i], dst[j]], fill=c, width=1)

    # input -> reservoir (only the feature columns of W_in)
    edges(p_in, p_res, net.W_in[:, :8], (90, 170, 240), (70, 90, 150), keep=0.15)
    # recurrent pool -> itself
    edges(p_res, p_res, net.W_unit, (200, 170, 90), (120, 100, 60), keep=0.05)
    # reservoir -> the 12 pitch-class outputs
    edges(p_res, p_out, net.W_out[:12, :], (180, 120, 220), (110, 90, 160),
          keep=0.15)

    # ── nodes ──
    u = harmonic.last_input
    labels = ["reg", "fold", "H1", "jit", "erg", "cx", "cy", "tri"]
    for i, (x, y) in enumerate(p_in):
        v = float(np.clip(abs(u[i]) if i < len(u) else 0, 0, 1.2)) / 1.2
        fill = (int(30 + 90 * v), int(60 + 150 * v), int(50 + 90 * v))
        draw.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], fill=fill,
                     outline=(120, 220, 150), width=1)
        tw = draw.textlength(labels[i], font=f9)
        draw.text((x - r_in - 3 - tw, y - 5), labels[i],
                  fill=(110, 160, 130), font=f9)

    for i, (x, y) in enumerate(p_res):
        v = float(np.clip(abs(net.x[i]), 0, 1))
        fill = (int(35 + 130 * v), int(30 + 100 * v), int(60 + 160 * v))
        draw.ellipse([x - r_res, y - r_res, x + r_res, y + r_res], fill=fill,
                     outline=(150, 130, 220), width=1)

    pcs = harmonic.last_pcs
    chord = set(harmonic.sel.current[2]) if harmonic.sel.current else set()
    pmax = float(pcs.max()) or 1.0
    for i, (x, y) in enumerate(p_out):
        v = float(pcs[i]) / pmax
        on = i in chord
        fill = ((int(40 + 62 * v), int(90 + 97 * v), int(45 + 61 * v)) if on
                else (int(28 + 30 * v), int(34 + 36 * v), int(46 + 40 * v)))
        r = r_on if on else r_off
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill,
                     outline=(120, 230, 140) if on else (70, 80, 100), width=2 if on else 1)
        draw.text((x + r + 3, y - 5), _NOTE_NAMES[i],
                  fill=(170, 230, 180) if on else (85, 95, 110), font=f9)

    # ── history: reservoir state over time (this is the part that moves) ──
    hx, hy, hw = 4, h - hist_h - 2, w - 8
    hist = list(harmonic.history)
    if len(hist) > 3:
        A = np.array(hist, dtype=np.float32).T          # (units, time)
        A = np.clip(A, -1.0, 1.0)
        pos = np.clip(A, 0, 1)
        neg = np.clip(-A, 0, 1)
        # positive -> warm (matches the reservoir nodes), negative -> violet
        rgb = np.zeros(A.shape + (3,), dtype=np.float32)
        rgb[..., 0] = 30 + 225 * pos + 60 * neg
        rgb[..., 1] = 26 + 187 * pos + 30 * neg
        rgb[..., 2] = 45 + 79 * pos + 190 * neg
        strip = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
        strip = strip.resize((hw, hist_h - 12), Image.NEAREST)
        img.paste(strip, (hx, hy + 12))
        # tick where the chord actually changed
        marks = list(harmonic.chord_marks)
        for i, mk in enumerate(marks):
            if mk:
                x = hx + int(i / max(len(marks) - 1, 1) * (hw - 1))
                draw.line([(x, hy + 12), (x, hy + hist_h - 1)],
                          fill=(120, 230, 140, 130), width=1)
    draw.text((hx, hy), f"reservoir state over time ({n} units) — "
                        f"vertical ticks = chord changes",
              fill=(120, 120, 155), font=f9)

    # ── captions ──
    if narrow:
        draw.text((4, 3), f"cymatics -> reservoir ({n}, untrained) -> pitch",
                  fill=(150, 150, 190), font=f9)
    else:
        draw.text((x_in - 22, 4), "input (cymatics)", fill=(120, 220, 150), font=f9)
        draw.text(((x_r1 + x_r2) / 2 - 60, 4),
                  f"reservoir — {n} units, recurrent, untrained",
                  fill=(170, 150, 230), font=f9)
        draw.text((x_out - 40, 4), "pitch classes", fill=(120, 230, 140), font=f9)
        draw.text((w * 0.13, h - 12),
                  f"chord {harmonic.label}   drift={harmonic.drift:.2f}   ·   "
                  f"weights random & frozen — the activations are what move",
                  fill=(100, 110, 140), font=f9)
    return img


_LEARNER_BARS_Y = 34          # where render_learner_panel starts them
_LEARNER_BARS_H = 72          # the three bars and the motion line under them


def _draw_learner_bars(d, w, y, definition, stillness, motion, st, note=None):
    """The three live bars and the motion line. Returns the y after them. Small
    enough to redraw on every frame over the slower panel behind them."""
    dim, fg = (90, 100, 140), (187, 189, 208)
    f, f_s = _hg_font(11), _hg_font(9)
    moving = st.get("moving_x", 0.4)
    x0, x1 = 90, w - 50
    for label, val, shown, color in (
            ("definition", definition, definition, (90, 200, 140)),
            ("stillness", stillness, stillness, (90, 160, 232)),
            ("motion", motion / max(moving, 1e-6), motion, (232, 140, 90))):
        d.text((12, y), label, fill=fg, font=f)
        d.rectangle([x0, y + 3, x1, y + 11], outline=(50, 54, 80))
        if val is not None:
            d.rectangle([x0, y + 3, x0 + int((x1 - x0) * max(0.0, min(1.0, val))), y + 11], fill=color)
            d.text((x1 + 6, y), f"{shown:.2f}", fill=dim, font=f_s)
        y += 18
    d.text((12, y), f"motion {motion * 100:.0f}%   still up to {st.get('still_x', 0.08) * 100:.0f}%   "
                    f"moving from {moving * 100:.0f}%" + (f"   {note}" if note else ""),
           fill=dim, font=f_s)
    return y + 18


def live_learner_panel(panel, live, st):
    """`panel` with its bars redrawn from this frame's readings."""
    img = panel.copy()
    d = ImageDraw.Draw(img)
    w = img.size[0]
    d.rectangle([0, _LEARNER_BARS_Y, w, _LEARNER_BARS_Y + _LEARNER_BARS_H - 1], fill=(18, 18, 30))
    _draw_learner_bars(d, w, _LEARNER_BARS_Y, live[0], live[1], live[2], st, live[3])
    return img


def render_learner_panel(st, w, h):
    """The learner's mind, live: what it senses, what it is paid, what it
    believes (its reflex weights), and what it just decided."""
    img = Image.new("RGB", (w, h), (18, 18, 30))
    d = ImageDraw.Draw(img)
    f_t = _hg_font(13); f = _hg_font(11); f_s = _hg_font(9)
    dim, fg, hi, warn = (90, 100, 140), (187, 189, 208), (76, 155, 232), (245, 208, 208)
    y = 10
    d.text((12, y), "learner", fill=hi, font=f_t)
    d.text((90, y + 2), f"{'STOPPED — showing the last answer' if st.get('stopped') else ('ON PEAK' if st['on_peak'] else st['phase'].lower())}   "
                        f"updates {st['updates']}", fill=(232, 140, 90) if st.get("stopped") else dim, font=f_s)
    y += 24
    t = st["teacher"]
    mx = st.get("motion_x")
    if mx is not None:
        y = _draw_learner_bars(d, w, y, t[0] if t else None, t[1] if t else None, mx, st)
        fv = st.get("flow")
        if fv is not None:
            vetoed = fv[2] < 0.5
            why = fv[4] if len(fv) > 4 else ("travelling" if vetoed else "standing")
            skel = f", skeleton {fv[3]:.2f}px/f" if len(fv) > 3 and fv[3] is not None else ""
            d.text((12, y), f"flow {fv[0]:.2f} coherent, {fv[1]:.1f}px travel{skel} -> "
                            f"{why.upper() + ' (counted as moving)' if vetoed else 'standing'}"
                            f"{'' if st.get('flow_check', True) else '   [check off]'}",
                   fill=(232, 140, 90) if vetoed else dim, font=f_s)
            y += 16
        # The Flow view's red/blue picture, read two ways -- for the bench;
        # the learner does not use these. Rings: cells low. A lattice of
        # cells: high. Standing: the spots stay where they were a second ago.
        dv = st.get("divergence")
        if dv is not None:
            d.text((12, y), f"red/blue  cells {dv[0]:.2f}   standing "
                            f"{'--' if dv[1] is None else f'{dv[1]:.2f}'}   strength {dv[2]:.3f}"
                            f"   (watching only)", fill=(200, 140, 220), font=f_s)
            y += 16
    else:
        def bar(label, val, yy, color):
            d.text((12, yy), label, fill=fg, font=f)
            x0, x1 = 205, w - 16
            d.rectangle([x0, yy + 3, x1, yy + 11], outline=(50, 54, 80))
            if val is not None:
                d.rectangle([x0, yy + 3, x0 + int((x1 - x0) * max(0.0, min(1.0, val))), yy + 11], fill=color)
                d.text((x1 - 34, yy - 1), f"{val:.2f}", fill=dim, font=f_s)
        bar("definition (not rings)", t[0] if t else None, y, (90, 200, 140)); y += 18
        bar("stillness (image activity)", t[1] if t else None, y, (90, 160, 232)); y += 18
        bar("activity (shimmer)", st.get("activity"), y, (232, 140, 90)); y += 14
        cal = st.get("calib") or {}
        src_ = "yours" if cal.get("taught") else ("from the water" if cal.get("source") == "water" else "defaults, until the water sets them")
        d.text((12, y), f"marks: still {cal.get('still', float('nan')):.3f}   "
                        f"moving {cal.get('moving', float('nan')):.3f}   ({src_})",
               fill=dim, font=f_s)
        y += 18
    r = st["rewards"][-1] if st["rewards"] else None
    d.text((12, y), f"reward {r:+.2f}" if r is not None else "reward  --", fill=fg, font=f)
    d.text((150, y), f"nudge {st['nudge']:+.4f}   sigma {st['sigma']:.4f}", fill=fg, font=f)
    y += 16
    hm = st.get("home")
    d.text((12, y), f"amp {st['amp']:.3f}   home {hm:.3f}" if hm is not None else f"amp {st['amp']:.3f}   home --",
           fill=dim, font=f_s)
    y += 16
    cx_ = st.get("codex")
    if cx_:
        holding = st.get("holding")
        rc = cx_.get("recent") or []
        rcen = (sum(a * f for a, f in rc) / max(sum(f for _a, f in rc), 1e-9)) if len(rc) >= 12 else None
        agree = rcen is not None and abs(rcen - cx_["amp"]) < st.get("settle_spread", 0.015) \
            and cx_["fed"] >= st.get("settle_fed", 8)
        d.text((12, y), f"codex {cx_['amp']:.3f}", fill=(245, 208, 90) if holding else fg, font=f)
        d.text((100, y), f"fed {cx_['fed']}  spread {cx_['spread']:.3f}  food {cx_['food']:.2f}   "
                         f"{'HOLDING' if holding else ('agreed' if agree else 'settling')}",
               fill=(245, 208, 90) if holding else dim, font=f_s)
        y += 16
    mp = st.get("map")
    if mp and len(mp["amps"]) >= 2:
        # ── the map of the dish: worth per amplitude, refined by every answer ──
        amps, val, nn = mp["amps"], mp["value"], mp["n"]
        bh = max(70, (h - y - 14) * 2 // 5)
        x0, x1 = 12, w - 12; y0, y1 = y, y + bh
        d.rectangle([x0, y0, x1, y1], outline=(50, 54, 80))
        d.text((x0 + 4, y0 + 2), "map of the dish: worth (bars)  definition fit (green)  stillness fit (blue)  avoid (red)",
               fill=dim, font=f_s)
        lo, hi_a = amps[0], amps[-1]
        def X(a): return x0 + 4 + (x1 - x0 - 8) * (a - lo) / max(hi_a - lo, 1e-6)
        bw = max(1, int((x1 - x0 - 8) / len(amps)))
        avoid = mp.get("avoid") or [False] * len(amps)
        for a, v, cnt, av in zip(amps, val, nn, avoid):
            xx = int(X(a))
            if av:
                d.rectangle([xx, y0 + 14, xx + bw, y1 - 4], fill=(70, 28, 34)); continue
            if v < 0:
                d.rectangle([xx, y1 - 5, xx + bw, y1 - 4], fill=(40, 42, 60)); continue
            top = y1 - 4 - int((y1 - y0 - 20) * max(0.0, min(1.0, v)))
            col = (245, 208, 90) if cnt > 0 else (110, 110, 130)
            d.rectangle([xx, top, xx + bw, y1 - 4], fill=col)
        cv = mp.get("curves")
        if cv:
            # the fitted physics: definition (green) rising, stillness (blue) falling
            for curve, col in ((cv[0], (90, 200, 140)), (cv[1], (90, 160, 232))):
                pts = [(int(X(a)), y1 - 4 - int((y1 - y0 - 20) * max(0.0, min(1.0, c)))) for a, c in zip(amps, curve)]
                d.line(pts, fill=col, width=1)
        if mp.get("target") is not None:
            xt = int(X(mp["target"]))
            d.line([xt, y0 + 14, xt, y1 - 4], fill=(245, 208, 90), width=2)
        xm = int(X(st["amp"]))
        d.polygon([(xm, y0 + 14), (xm - 5, y0 + 4), (xm + 5, y0 + 4)], fill=hi)
        for a in (lo, (lo + hi_a) / 2, hi_a):
            d.text((int(X(a)) - 8, y1 + 1), f"{a:.2f}", fill=dim, font=f_s)
        g = mp.get("goal")
        if g:
            xg = int(X(g["amp"]))
            d.polygon([(xg, y1 - 4), (xg - 4, y1 + 2), (xg + 4, y1 + 2)], fill=(90, 200, 140))
        y = y1 + 14
        if g:
            d.text((12, y), f"goal: worth {g['worth']:.2f} at {g['amp']:.3f}  (still {g['still']:.2f}, crisp {g['crisp']:.2f})"
                            f"{'  — remembered' if not g.get('fresh') else ''}"
                            f"{'   ANCHORED: waiting there' if mp.get('anchored') else ''}",
                   fill=(90, 200, 140) if mp.get("anchored") else dim, font=f_s)
            y += 14
        d.text((12, y), f"aiming at {mp['target']:.3f}  worth {mp['worth']:.2f}   "
                        f"{'RESOLVED — holding exactly' if mp.get('resolved') else ('HOLDING, taste ±%.4f' % mp.get('taste', 0)) if st.get('holding') else 'moving to it'}"
                        f"   (blue marker = drive, gold line = aim)"
               if mp.get("target") is not None else "map: nothing known yet", fill=fg, font=f_s)
        y += 16
    if st.get("tally"):
        # The finder's own score this run (nudge_controller._count): visits
        # that formed a pattern, locked it, lost it, overshot and got back.
        d.text((12, y), st["tally"], fill=(150, 200, 235), font=f_s)
        y += 14
    dl = st.get("dial")
    if dl:
        # ── the dial: the note's level -> extra motion on the held wave ──
        gold, red, green = (245, 208, 90), (232, 120, 120), (90, 200, 140)
        lv, mn, nn_, kd = dl["levels"], dl["mean"], dl["n"], dl["kind"]
        fresh = dl.get("fresh") or [False] * len(lv)
        bh = 64
        x0, x1 = 12, w - 12; y0, y1 = y, y + bh
        d.rectangle([x0, y0, x1, y1], outline=(50, 54, 80))
        d.text((x0 + 4, y0 + 2), f"dial: {dl['note']:.1f}Hz on the held wave — level (x carrier amp) -> extra motion   "
                                 f"target {dl['target'] * 100:.0f}%  (red = destroys the pattern)",
               fill=dim, font=f_s)
        cap_ = max(dl.get("cap", 1.0), 0.1)
        span = max(2.0 * dl["target"], dl["target"] + 3 * dl["tol"], 0.1)
        def XL(l): return x0 + 4 + (x1 - x0 - 8) * min(l, cap_) / cap_
        def YA(a): return y1 - 4 - int((y1 - y0 - 20) * max(0.0, min(1.0, a / span)))
        bw = max(1, int((x1 - x0 - 8) * (lv[1] - lv[0]) / cap_)) if len(lv) > 1 else 2
        for l, a, cnt, k, fr in zip(lv, mn, nn_, kd, fresh):
            if l > cap_ + 1e-9 or cnt <= 0:
                continue
            xx = int(XL(l))
            if k == 3:
                d.rectangle([xx, y0 + 14, xx + bw, y1 - 4], fill=(70, 28, 34)); continue
            d.rectangle([xx, YA(a), xx + bw, y1 - 4], fill=gold if fr else (110, 110, 130))
        if dl["ceiling"] < cap_ + 1e-9 and dl["ceiling"] < 1.0:
            xc = int(XL(dl["ceiling"]))
            d.rectangle([xc, y0 + 14, x1 - 4, y1 - 4], fill=(70, 28, 34))
        ft = dl.get("fit")
        if ft:
            pts = [(int(XL(l)), YA(a)) for l, a in zip(lv, ft) if l <= cap_ + 1e-9]
            if len(pts) >= 2:
                d.line(pts, fill=green, width=1)
        yt = YA(dl["target"])
        d.line([x0 + 4, yt, x1 - 4, yt], fill=gold, width=1)
        if dl["phase"] in ("PROBE", "DIALED", "CAPPED"):
            xm = int(XL(dl["level"]))
            d.polygon([(xm, y0 + 14), (xm - 5, y0 + 4), (xm + 5, y0 + 4)], fill=hi)
            if dl.get("amount") is not None:
                d.ellipse([xm - 3, YA(dl["amount"]) - 3, xm + 3, YA(dl["amount"]) + 3], fill=red)
        for l in (0.0, cap_ / 2, cap_):
            d.text((int(XL(l)) - 8, y1 + 1), f"{l:.2f}", fill=dim, font=f_s)
        y = y1 + 14
        ph_ = dl["phase"]
        if ph_ == "WAIT":
            txt = "waiting for the learner to hold the carrier"
        elif ph_ == "BASE":
            txt = "reading the note-free baseline"
        else:
            am = dl.get("amount")
            txt = (f"{'DIALED' if ph_ == 'DIALED' else ('CAPPED (the note erases the pattern first)' if ph_ == 'CAPPED' else 'probing')}: level {dl['level']:.2f} "
                   f"(note amp {dl['note_amp']:.3f})"
                   + (f" -> +{am * 100:.0f}%" if am is not None else "")
                   + f"   baseline {dl['base_m'] * 100:.0f}%   +-{dl['tol'] * 100:.0f}%   answers {dl['answers']}")
        d.text((12, y), txt, fill=gold if ph_ == "DIALED" else (red if ph_ == "CAPPED" else fg), font=f_s)
        y += 16
    y += 4
    # amplitude and reward over the last answers
    n = len(st["amps"])
    # The dial's block can use up the panel; Pillow raises on an inverted box.
    if n >= 2 and h - 14 - y >= 24:
        x0, x1 = 12, w - 12; y0, y1 = y, h - 14
        d.rectangle([x0, y0, x1, y1], outline=(50, 54, 80))
        d.text((x0 + 4, y0 + 2), "amp (blue)  reward (green)  last answers", fill=dim, font=f_s)
        amax = max(0.05, max(st["amps"]))
        pts = [(x0 + (x1 - x0) * i / (n - 1), y1 - (y1 - y0 - 16) * (a / amax)) for i, a in enumerate(st["amps"])]
        d.line(pts, fill=(76, 155, 232), width=2)
        rw = st["rewards"][-n:]
        if len(rw) >= 2:
            m = len(rw)
            pr = [(x0 + (x1 - x0) * i / (m - 1), y1 - (y1 - y0 - 16) * max(0.0, min(1.0, v))) for i, v in enumerate(rw)]
            d.line(pr, fill=(90, 200, 140), width=1)
    return img


def render_slime_panel(st, w, h):
    """The slime mold, live: its body over the amplitude axis (thick where
    the water has fed it, thread where it has not, gone where it starved),
    the mouth on it, what it is being fed, and how far it just moved."""
    img = Image.new("RGB", (w, h), (18, 18, 30))
    d = ImageDraw.Draw(img)
    f_t = _hg_font(13); f = _hg_font(11); f_s = _hg_font(9)
    dim, fg, hi = (90, 100, 140), (187, 189, 208), (76, 155, 232)
    gold, green, red = (245, 208, 90), (90, 200, 140), (232, 120, 120)
    y = 10
    d.text((12, y), "slime mold", fill=hi, font=f_t)
    d.text((100, y + 2), f"{'ON PEAK' if st['on_peak'] else st['phase'].lower()}   "
                         f"answers {st['n']}"
                         f"{'   body remembered' if st.get('remembered') else ''}",
           fill=dim, font=f_s)
    y += 24
    t = st["teacher"]
    def bar(label, val, yy, color):
        d.text((12, yy), label, fill=fg, font=f)
        x0, x1 = 205, w - 16
        d.rectangle([x0, yy + 3, x1, yy + 11], outline=(50, 54, 80))
        if val is not None:
            d.rectangle([x0, yy + 3, x0 + int((x1 - x0) * max(0.0, min(1.0, val))), yy + 11], fill=color)
            d.text((x1 - 34, yy - 1), f"{val:.2f}", fill=dim, font=f_s)
    bar("definition (not rings)", t[0] if t else None, y, green); y += 18
    mx = st.get("motion_x")
    bar("stillness (frame change vs camera noise)" if mx is not None else "stillness (image activity)",
        t[1] if t else None, y, hi); y += 18
    bar("food = formed x stillness", st.get("food"), y, gold); y += 18
    if mx is not None:
        bar("motion  (% of the pattern's contrast per frame)", mx / max(st.get("moving_x", 0.4), 1e-6), y, (232, 140, 90)); y += 14
        nz = st.get("noise") or 0.0
        d.text((12, y), f"motion {mx * 100:.0f}%   still up to {st.get('still_x', 0.08) * 100:.0f}%   "
                        f"moving from {st.get('moving_x', 0.4) * 100:.0f}%   (the quiet dish reads {nz * 100:.1f}%)",
               fill=dim, font=f_s)
        y += 18
    d.text((12, y), f"amp {st['amp']:.3f}   move {st['move']:+.4f}   "
                    f"grip {st['grip']:.2f}  (step = {1.0 - st['grip']:.2f} x max)",
           fill=fg, font=f)
    y += 18
    cx_ = st.get("codex")
    if cx_:
        holding = st.get("holding")
        d.text((12, y), f"codex {cx_['amp']:.3f}", fill=gold if holding else fg, font=f)
        d.text((100, y), f"fed {cx_['fed']}  spread {cx_['spread']:.3f}  food {cx_['food']:.2f}   "
                         f"{'HOLDING' if holding else 'settling'}", fill=gold if holding else dim, font=f_s)
        y += 18

    # ── the body: conductivity per amplitude tube ──
    amps, body = st["body_amps"], st["body"]
    bh = max(60, (h - y - 14) * 3 // 5)
    x0, x1 = 12, w - 12; y0, y1 = y, y + bh
    d.rectangle([x0, y0, x1, y1], outline=(50, 54, 80))
    d.text((x0 + 4, y0 + 2), "body over amplitude  (thread = never fed, gone = starved)",
           fill=dim, font=f_s)
    if len(amps) >= 2:
        lo, hi_a = amps[0], amps[-1]
        def X(a): return x0 + 4 + (x1 - x0 - 8) * (a - lo) / max(hi_a - lo, 1e-6)
        bw = max(1, int((x1 - x0 - 8) / len(amps)) - 1)
        dmin = st.get("d_min", 0.05)
        for a, dv in zip(amps, body):
            xx = int(X(a))
            top = y1 - 4 - int((y1 - y0 - 20) * max(0.0, min(1.0, dv)))
            col = gold if dv > dmin + 0.02 else (dim if dv >= dmin * 0.6 else (60, 40, 50))
            d.rectangle([xx, top, xx + bw, y1 - 4], fill=col)
        ym = y1 - 4 - int((y1 - y0 - 20) * dmin)
        d.line([x0 + 4, ym, x1 - 4, ym], fill=(50, 54, 80))
        xm = int(X(st["amp"]))
        d.polygon([(xm, y0 + 14), (xm - 5, y0 + 4), (xm + 5, y0 + 4)], fill=hi)
        d.line([xm, y0 + 14, xm, y1 - 4], fill=hi)
        for a in (lo, (lo + hi_a) / 2, hi_a):
            d.text((int(X(a)) - 8, y1 + 1), f"{a:.2f}", fill=dim, font=f_s)
    y = y1 + 16

    # ── amplitude and food over the last answers ──
    n = len(st["amps"])
    if n >= 2 and h - y > 40:
        y0, y1 = y, h - 14
        d.rectangle([x0, y0, x1, y1], outline=(50, 54, 80))
        d.text((x0 + 4, y0 + 2), "amp (blue)  food (gold)  last answers", fill=dim, font=f_s)
        amax = max(0.05, max(st["amps"]))
        pts = [(x0 + (x1 - x0) * i / (n - 1), y1 - (y1 - y0 - 16) * (a / amax)) for i, a in enumerate(st["amps"])]
        d.line(pts, fill=hi, width=2)
        fd = st["foods"][-n:]
        if len(fd) >= 2:
            m = len(fd)
            pr = [(x0 + (x1 - x0) * i / (m - 1), y1 - (y1 - y0 - 16) * max(0.0, min(1.0, v))) for i, v in enumerate(fd)]
            d.line(pr, fill=gold, width=1)
    return img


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


def web_snapshot(controller, scorer, stats, smooth, tda_mask, memory, freq, live_bars, panel_st, vision, old=None,
                 neurons=None, relations=None):
    """The numbers behind the finder's graphs, for the website to draw live."""
    import base64
    r3 = lambda x: None if x is None else round(float(x), 4)
    out = {"t": time.time(), "freq": r3(freq)}
    # amplitude vs stability
    res = list(getattr(controller, "results", []) or [])[-120:]
    proved = getattr(controller, "confirmed_best", False)
    out["chart"] = {"pts": [[r3(a), r3(sc)] for a, sc, *_ in res],
                    "now": [r3(controller.current_amp), r3(scorer.score)],
                    "best": r3(controller.best_amp if proved is False else (proved[0] if proved else None)),
                    "found": bool(controller.found)}
    # persistence barcodes: (dimension, birth, death), longest first
    bars = []
    for arr in ((stats or {}).get("h0"), (stats or {}).get("h1")):
        if arr is not None and len(arr):
            bars += [[int(a[0]), r3(a[1]), r3(a[2])] for a in arr]
    bars.sort(key=lambda b: -(b[2] - b[1]))
    out["bars"] = bars[:40]
    # the masked view: the smoothed water, small, as grey levels (0-255)
    if smooth is not None:
        # as the finder shows it: 0..1 on the inferno scale, outside the dish dark
        # (sent as 0; the water's own levels are 1..255)
        g = np.asarray(smooth, dtype=np.float64)
        g = (1 + np.clip(g, 0, 1) * 254).astype(np.uint8)
        if tda_mask is not None and tda_mask.shape == g.shape and tda_mask.any():
            g[~tda_mask] = 0
            ys, xs = np.nonzero(tda_mask)          # just the dish, centred, its true shape
            g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        H, W = g.shape
        g = cv2.resize(g, (110, max(8, round(110 * H / W))), interpolation=cv2.INTER_NEAREST)
        out["mask"] = {"w": g.shape[1], "h": g.shape[0], "px": base64.b64encode(g.tobytes()).decode()}
    elif old and old.get("mask"):
        out["mask"] = old["mask"]
    # the learner: live bars, the map of the dish, the drive and reward history
    st = panel_st or {}
    L = {}
    if live_bars is not None:
        L["def"], L["still"], L["motion"] = r3(live_bars[0]), r3(live_bars[1]), r3(live_bars[2])
    mp = st.get("map")
    if mp:
        L["map"] = {"amps": [r3(x) for x in mp["amps"]], "value": [r3(x) for x in mp["value"]],
                    "avoid": list(mp.get("avoid") or []), "target": r3(mp.get("target"))}
    L["amps"] = [r3(x) for x in (st.get("amps") or [])][-80:]
    L["rewards"] = [r3(x) for x in (st.get("rewards") or [])][-80:]
    L["amp"] = r3(st.get("amp", controller.current_amp))
    L["phase"] = st.get("phase")
    out["learner"] = L
    # frequency ranking
    rows = []
    for fb, e in memory.ranking(n=8):
        rows.append([fb, r3(e["best_amp"]), r3(e["best_score"]), int(e.get("count", 0))])
    out["rank"] = {"rows": rows, "locks": [[r3(f), r3(a), r3(sc)] for f, a, sc in memory.locks[-3:]]}
    # the vision: the shapes the equation holds (Bessel modes) to redraw the water
    try:
        V = vision.latest or {}
        out["vision"] = {"held": [[int(m), int(nn), r3(A), r3(ang), r3(k), r3(sh)]
                                  for m, nn, A, ang, k, sh in (V.get("held") or [])[:6]],
                         "eq": V.get("equation"), "locked": bool(V.get("locked")),
                         "score": V.get("score"), "R": r3(getattr(vision, "radius_mm", None))}
    except Exception:
        out["vision"] = None
    # the water's live network (water_neurons.py): regional contrast, changes, readout
    if neurons is not None and neurons.last is not None:
        groups = np.array_split(np.arange(len(neurons.points)), 12)
        now = neurons.last
        out["neurons"] = {"contrast": [r3(neurons.activity[g].mean()) for g in groups],
                          "change": [r3(neurons.flash[g].mean()) for g in groups],
                          "out": [r3(neurons.activity.mean()), r3(neurons.flash.mean()),
                                  r3(np.mean(neurons.flash > .1))],
                          "fired": [r3(now - neurons.last_spike[g].max()) for g in groups]}
    out["relations"] = relations.latest if relations is not None else None
    return out


# ──────────────────────────────────────────────────────────────────────────────
#  Camera picker (reused)
# ──────────────────────────────────────────────────────────────────────────────

PREFS_PATH = os.path.expanduser("~/Downloads/cymagic_finder_prefs.json")


def load_prefs():
    try:
        with open(PREFS_PATH) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_prefs(d):
    """Merge `d` into the prefs file (other keys are kept)."""
    try:
        cur = load_prefs()
        cur.update(d)
        with open(PREFS_PATH, "w") as fh:
            json.dump(cur, fh, indent=1)
    except Exception as e:
        print(f"[prefs] save failed ({e})")


STRATEGIES = [("learn", "Learn  (the map of the dish: every answer refines it, the drive follows it)"),
              ("slime", "Slime mold  (a body over amplitude, fed by the water)"),
              ("rules", "Nudge rules  (find and hold, no learning)"),
              ("ramp",  "Ramp  (first stable pattern)"),
              ("peak",  "Peak-seek  (sweep, lock the best)")]


def camera_names():
    """The Mac's cameras' names in OpenCV's own numbering, or None.

    OpenCV numbers the cameras by sorting them on their unique ID
    (cap_avfoundation_mac.mm: devicesWithMediaType Video + Muxed, sorted by
    uniqueID), so VideoCapture(i) is the i-th camera by unique ID: not the
    order the system settings or ffmpeg list them in. system_profiler gives
    each camera's name and unique ID without opening any of them."""
    if sys.platform != "darwin":
        return None
    try:
        import subprocess
        out = subprocess.run(["/usr/sbin/system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=10).stdout
        cams = [(c.get("spcamera_unique-id"), c.get("_name"))
                for c in json.loads(out).get("SPCameraDataType", [])]
    except Exception:
        return None
    if not cams or any(not u or not n for u, n in cams):
        return None
    return [n for _u, n in sorted(cams)]


def camera_label(i, names):
    """'camera 0 (Cam Link 4K)', or 'camera 0' when the name isn't known."""
    known = names and isinstance(i, int) and 0 <= i < len(names)
    return f"camera {i}" + (f" ({names[i]})" if known else "")


def pick_camera(audio_default=None, strategy_default="learn", amp_max_default=0.5):
    """Start dialog: pick the camera, the audio output the drive goes to,
    the strategy and the amplitude ceiling. Remembers the last choices.
    Returns (cam_index, backend, audio_device, strategy, amp_max);
    audio_device is a sounddevice output index, or None for the system
    default; strategy is one of the STRATEGIES keys."""
    prefs = load_prefs()
    if audio_default is None:
        audio_default = prefs.get("audio_name")
    strategy_default = prefs.get("strategy", strategy_default)
    amp_max_default = float(prefs.get("amp_max", amp_max_default))
    import platform
    from tkinter import ttk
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

    tk.Label(root, text="Camera", bg="#12121E", fg="#7788AA",
             font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=24)
    lb = tk.Listbox(root, bg="#1A1A2E", fg="#BBBDD0",
                    selectbackground="#4C9BE8", selectforeground="white",
                    font=("Consolas", 9), width=58, height=6, bd=0)
    lb.pack(padx=24, pady=4)

    # ── Audio output: the interface the transducer amp hangs off. Listed
    # live, with a rescan for an interface plugged in after launch. ──
    tk.Label(root, text="Audio out (to the transducer amp)", bg="#12121E",
             fg="#7788AA", font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=24)
    arow = tk.Frame(root, bg="#12121E"); arow.pack(fill="x", padx=24, pady=(0, 4))
    audio_var = tk.StringVar()
    audio_box = ttk.Combobox(arow, textvariable=audio_var, state="readonly",
                             width=40, font=("Consolas", 9))
    audio_box.pack(side="left", fill="x", expand=True)
    audio_items = []       # parallel to the combobox values: device index or None

    def scan_audio():
        audio_items.clear()
        vals = ["System default"]; audio_items.append(None)
        for i, name, sr in SineDriver.list_devices():
            vals.append(f"[{i}] {name}  ({sr} Hz)"); audio_items.append(i)
        audio_box["values"] = vals
        pick = 0
        if audio_default is not None:
            want = str(audio_default).lower()
            for k, (i, v) in enumerate(zip(audio_items, vals)):
                if i is not None and (want == str(i) or want in v.lower()):
                    pick = k; break
        audio_box.current(pick)

    tk.Button(arow, text="Rescan", command=scan_audio,
              bg="#DED0F7", fg="#3A1A6E", highlightbackground="#12121E",
              font=("Segoe UI", 9), relief="flat", padx=8, bd=0).pack(side="left", padx=(6, 0))
    scan_audio()

    # ── Strategy: how the amplitude is found ──
    tk.Label(root, text="Strategy", bg="#12121E", fg="#7788AA",
             font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=24)
    strat_var = tk.StringVar()
    strat_box = ttk.Combobox(root, textvariable=strat_var, state="readonly",
                             width=48, font=("Consolas", 9),
                             values=[label for _k, label in STRATEGIES])
    keys = [k for k, _l in STRATEGIES]
    strat_box.current(keys.index(strategy_default) if strategy_default in keys else 0)
    strat_box.pack(padx=24, pady=(0, 4))

    # ── Amplitude ceiling: where THIS transducer starts to splash. A hard
    # wall the learner never has to discover by splashing. ──
    crow = tk.Frame(root, bg="#12121E"); crow.pack(fill="x", padx=24, pady=(0, 4))
    tk.Label(crow, text="Amp ceiling (splash point)", bg="#12121E", fg="#7788AA",
             font=("Segoe UI", 9)).pack(side="left")
    amp_var = tk.StringVar(value=f"{amp_max_default:.2f}")
    tk.Entry(crow, textvariable=amp_var, width=6, bg="#1A1A2E", fg="#BBBDD0",
             insertbackground="#BBBDD0", font=("Consolas", 10), bd=0).pack(side="left", padx=8)

    chosen = [(0, 0)]; found = []; audio_pick = [None]; strat_pick = [strategy_default]
    amp_pick = [amp_max_default]
    found_names = []; chosen_name = [None]     # parallel to found; None when unknown

    def on_start():
        sel = lb.curselection()
        if sel:
            chosen[0] = found[sel[0]]
            chosen_name[0] = found_names[sel[0]]
        root.quit()

    btn = tk.Button(root, text="Start", command=on_start,
                    bg="#D6E4F7", fg="#12305C", highlightbackground="#12121E",
                    font=("Segoe UI", 10, "bold"),
                    relief="flat", padx=24, pady=7, bd=0, state="disabled")
    btn.pack(pady=12)

    def scan():
        names = camera_names()
        sizes = []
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
                    found.append((i, bid)); sizes.append((w, h, bname))
                    cap.release(); break
                cap.release()
        # Names only when the system's list and what OpenCV opened agree
        # camera for camera; a wrong name is worse than none.
        named = names is not None and [i for i, _b in found] == list(range(len(names)))
        for (i, _b), (w, h, bname) in zip(found, sizes):
            name = names[i] if named else None
            found_names.append(name)
            lb.insert(tk.END, f"  Camera {i}  " + (f"{name}  " if name else "") + f"{w}x{h}"
                      + (f"  [{bname}]" if len(backends) > 1 else ""))
        if found:
            # The camera picked last time, by name first: the numbers move
            # when a camera (an iPhone, a virtual one) comes or goes.
            want_name, want = prefs.get("cam_name"), prefs.get("cam")
            sel = next((k for k, n in enumerate(found_names) if n and n == want_name), None)
            if sel is None:
                sel = next((k for k, (ci, _b) in enumerate(found) if ci == want), 0)
            lb.selection_set(sel); btn.configure(state="normal")
            status.set(f"Found {len(found)} camera(s)" + (
                "" if named else "  (names unavailable)" if names is None
                else f"  (no names: the system lists {len(names)}, {len(found)} opened)"))
        else:
            status.set("No cameras -- defaulting to 0")
            root.after(1800, root.quit)

    root.after(120, scan)
    root.mainloop()
    audio_name = None
    try:
        k = audio_box.current()
        audio_pick[0] = audio_items[k] if 0 <= k < len(audio_items) else None
        if audio_pick[0] is not None:
            audio_name = str(audio_box["values"][k]).split("] ", 1)[-1].rsplit("  (", 1)[0]
        s = strat_box.current()
        strat_pick[0] = keys[s] if 0 <= s < len(keys) else strategy_default
        amp_pick[0] = max(0.05, min(1.0, float(amp_var.get())))
    except Exception:
        pass
    try: root.destroy()
    except: pass
    cam, backend = chosen[0] if found else (0, 0)
    if chosen_name[0] is None:      # (closed without Start: the name of what runs)
        chosen_name[0] = next((n for (ci, _b), n in zip(found, found_names) if ci == cam), None)
    save_prefs({"cam": cam, "cam_name": chosen_name[0], "audio_name": audio_name,
                "strategy": strat_pick[0], "amp_max": amp_pick[0]})
    return cam, backend, audio_pick[0], strat_pick[0], amp_pick[0]


# ──────────────────────────────────────────────────────────────────────────────
#  Display
# ──────────────────────────────────────────────────────────────────────────────

class Display:
    _web = None                       # the graphs' numbers for the website
    _web_err = False
    _web_mine = False                 # this finder is the one the website is connected to
    def __init__(self, pw, ph, init_cx, init_cy, init_r, init_freq=120.0,
                 on_freq_change=None, on_test_midi=None):
        self.pw = pw; self.ph = ph
        self.cx = init_cx; self.cy = init_cy; self.radius = init_r
        self._drag = False; self._off = (0, 0)
        self._on_freq_change = on_freq_change
        self._on_test_midi = on_test_midi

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
                                    command=lambda: (self._sound_retune(),
                                                     self._on_find(force_relock=True)),
                                    bg="#D6E4F7", fg="#12305C",
                                    highlightbackground="#12121E",
                                    font=("Segoe UI", 10, "bold"),
                                    relief="flat", padx=16, pady=3, bd=0)
        self._find_btn.pack(side="left", padx=4)
        self._freq_entry.bind("<Return>", lambda e: (self._sound_retune(),
                                                     self._on_find(force_relock=False)))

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
        # How the sweep steps and how long the learner gets at each stop.
        # The learner does not "lock": it holds, then keeps refining, so a
        # stop is a time budget -- it hops once it is holding AND the budget
        # is spent (a stop that never holds is given up at twice the budget;
        # a NOT FOUND stop is left almost at once).
        tk.Label(ctrl, text="step", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(2, 2))
        self._scan_step_var = tk.StringVar(value="5")
        tk.Entry(ctrl, textvariable=self._scan_step_var, bg="#1A1A2E", fg="#BBBDD0",
                 insertbackground="#4C9BE8", font=("Consolas", 10), width=4,
                 bd=0, relief="flat").pack(side="left", padx=1)
        tk.Label(ctrl, text="dwell", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(4, 2))
        self._scan_dwell_var = tk.StringVar(value="180")
        tk.Entry(ctrl, textvariable=self._scan_dwell_var, bg="#1A1A2E", fg="#BBBDD0",
                 insertbackground="#4C9BE8", font=("Consolas", 10), width=4,
                 bd=0, relief="flat").pack(side="left", padx=1)
        tk.Label(ctrl, text="s", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(1, 4))
        self._scan_status = tk.StringVar(value="")
        tk.Label(ctrl, textvariable=self._scan_status, bg="#12121E", fg="#F5D05A",
                 font=("Consolas", 9), width=18, anchor="w").pack(side="left", padx=(2, 4))
        # Search the just-intonation lattice rather than sweeping evenly, so the
        # resonances that get measured are ones that can actually be played
        # together. Sits with the range because it changes what the range means.
        self._scan_musical = tk.BooleanVar(value=False)
        tk.Checkbutton(ctrl, text="musical", variable=self._scan_musical,
                       command=self._on_scan_musical,
                       bg="#12121E", fg="#7FFFD4", selectcolor="#12121E",
                       activebackground="#12121E", activeforeground="#7FFFD4",
                       highlightthickness=0, bd=0,
                       font=("Segoe UI", 9)).pack(side="left", padx=(0, 8))

        # --- MIDI status + Test button (packed to the right of row 0) ---
        # The app sends MIDI out an invisible virtual port, so without this you
        # can't tell it's working. The Test button plays a chord on demand so you
        # can confirm your synth is connected without needing a good dish pattern.
        self._midi_var = tk.StringVar(value="MIDI: starting…")
        # FIXED width. This text changes length every frame (note names, voice
        # counts, the motif), and a label sized to its content re-drives the
        # window geometry — which showed up as the window twitching constantly.
        tk.Label(ctrl, textvariable=self._midi_var, bg="#12121E", fg="#50C878",
                 font=("Consolas", 10), width=self.MIDI_STATUS_CHARS,
                 anchor="e").pack(side="right", padx=(4, 12))
        self._test_btn = tk.Button(ctrl, text="TEST SOUND",
                                   command=self._on_test,
                                   bg="#CDEBD8", fg="#12401F",
                                   highlightbackground="#12121E",
                                   font=("Segoe UI", 10, "bold"),
                                   relief="flat", padx=16, pady=4, bd=0)
        self._test_btn.pack(side="right", padx=4)

        # --- Row 1: Resonance finder settings ---
        sctrl = tk.Frame(self.root, bg="#12121E", pady=2)
        sctrl.grid(row=1, column=0, columnspan=3, sticky="ew")

        # --- Row 2: the learner's own controls (manual hold, Still / Moving,
        # the dial). On the top row they pushed the window past the screen. ---
        lctrl = tk.Frame(self.root, bg="#12121E", pady=2)
        lctrl.grid(row=2, column=0, columnspan=3, sticky="ew")
        tk.Label(lctrl, text="Learner:", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 10)).pack(side="left", padx=(12, 6))
        self._build_learner_controls(lctrl)
        self._build_sound_controls(lctrl)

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
        tk.Button(sctrl, text="Mirage", command=self._on_mirage,
                  bg="#CDEBD8", fg="#12401F", highlightbackground="#12121E",
                  font=("Segoe UI", 9, "bold"), relief="flat", padx=10,
                  pady=2, bd=0).pack(side="left", padx=4)
        self._save_status = tk.StringVar(value="")
        tk.Label(sctrl, textvariable=self._save_status, bg="#12121E",
                 fg="#66BB6A", font=("Segoe UI", 9)).pack(side="left", padx=2)

        self._controller = None
        self._driver = None     # SineDriver, so Stop can silence immediately
        self._memory = None     # HypergraphMemory, so Save can dump its locks

        # --- Panel labels & panels: 3 columns x 2 rows so it fits on screen ---
        tk_t = dict(bg="#12121E", fg="#BBBDD0", font=("Segoe UI", 9), pady=2)
        tk.Label(self.root, text="Camera  [drag=move, scroll=resize]", **tk_t).grid(row=3, column=0)
        # The Masked panel's Flow switch: the divergence of the optical flow
        # (flow_view.py's picture) in place of the inferno, with the same
        # numbered topology nodes on top -- flow and TDA read together.
        self.web_on = tk.BooleanVar(value=True)
        self.flow_on = tk.BooleanVar(value=True)
        self.flow_arrows = tk.BooleanVar(value=True)
        # Knots (phase_view.py): the dish coloured by its own cycle -- each
        # thread by when in the cycle it lights up. Over everything else when on.
        self.returns_on = tk.BooleanVar(value=False)
        mhead = tk.Frame(self.root, bg="#12121E")
        mhead.grid(row=3, column=1)
        tk.Label(mhead, text="Masked (inferno + topology)", **tk_t).pack(side="left")
        for _txt, _var in (("Web (experimental)", self.web_on),
                           ("Flow  (red out / blue in)", self.flow_on),
                           ("arrows", self.flow_arrows),
                           ("Knots", self.returns_on)):
            tk.Checkbutton(mhead, text=_txt, variable=_var,
                           bg="#12121E", fg="#9FE0C8", selectcolor="#1A1A2E",
                           activebackground="#12121E", activeforeground="#9FE0C8",
                           font=("Segoe UI", 9, "bold")).pack(side="left", padx=(8, 0))
        # Screenshot: the dish beside its cycle colours at the camera's own
        # size, to runs/cycle/ (taken on the next frame).
        self._cycle_shot = False
        tk.Button(mhead, text="Screenshot", command=lambda: setattr(self, "_cycle_shot", True),
                  bg="#CDEBD8", fg="#12401F", highlightbackground="#12121E",
                  font=("Segoe UI", 9, "bold"), relief="flat", padx=8, pady=1,
                  bd=0).pack(side="left", padx=(8, 0))
        tk.Label(self.root, text="Cymatic Hypergraph", **tk_t).grid(row=3, column=2)
        tk.Label(self.root, text="Persistence Barcodes", **tk_t).grid(row=5, column=0)
        tk.Label(self.root, text="Amplitude vs Stability", **tk_t).grid(row=5, column=1)
        tk.Label(self.root, text="Frequency Resonance Ranking", **tk_t).grid(row=5, column=2)

        self.lbl_cam = tk.Label(self.root, bg="#1A1A2E", bd=0, cursor="crosshair")
        self.lbl_mask = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_hg = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_bars = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_chart = tk.Label(self.root, bg="#1A1A2E", bd=0)
        self.lbl_rank = tk.Label(self.root, bg="#1A1A2E", bd=0)

        self.lbl_cam.grid(row=4, column=0, padx=3, pady=1)
        self.lbl_mask.grid(row=4, column=1, padx=3, pady=1)
        self.lbl_hg.grid(row=4, column=2, padx=3, pady=1)
        self.lbl_bars.grid(row=6, column=0, padx=3, pady=1)
        self.lbl_chart.grid(row=6, column=1, padx=3, pady=1)
        # Right column under the hypergraph holds the ranking (compact) with the
        # neural readout beneath it, so the window height stays on screen.
        rcol = tk.Frame(self.root, bg="#12121E")
        rcol.grid(row=6, column=2, padx=3, pady=1, sticky="n")
        self.lbl_rank.pack(in_=rcol, side="top")
        self.lbl_neural = tk.Label(rcol, bg="#0A0A12", bd=0)
        self.lbl_neural.pack(side="top", pady=(3, 0))
        threading.Thread(target=self._publish_panels, daemon=True).start()

        # --- MUSIC control strip (live composer controls, ported from the
        # original Cymagic app's MIDI panel). Wired to the composers by
        # bind_music(); until then the widgets sit at their defaults. ---
        self._music = None            # (voicer, composer, geo_composer, args)
        self._ear = None              # the built-in synth, once bound
        self._build_music_strip()

        self._status = tk.StringVar(value="Starting...")
        # width=1 + sticky="ew": the label fills the row but never asks for more
        # space than the panels above it, so a long status line cannot widen the
        # window. set_status() also truncates as a second line of defence.
        tk.Label(self.root, textvariable=self._status,
                 bg="#0E0E1A", fg="#8899BB", font=("Consolas", 10),
                 anchor="w", padx=6, width=1).grid(row=9, column=0, columnspan=3,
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
        self.water_neurons = WaterNeurons(model_readout=True)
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
        label._pil = pil_img            # the website's small copies are made from this

    # The website shows these graphs small beside the live dish (dish_live.py
    # serves ~/.cymagic/panels). Written off the Tk thread, every few seconds, and
    # only by the finder that holds the control port: a second one open at the same
    # time wrote its own idle graphs over the playing one's (12-27: the site's
    # readouts went blank twice a second).
    PANELS = (("mask", "lbl_mask"), ("learner", "lbl_hg"), ("barcodes", "lbl_bars"),
              ("stability", "lbl_chart"), ("ranking", "lbl_rank"), ("redraw", "lbl_neural"))

    def _publish_panels(self):
        folder = os.path.expanduser("~/.cymagic/panels")
        last = {}
        while True:
            time.sleep(1)
            if not self._web_mine:
                continue
            try:
                os.makedirs(folder, exist_ok=True)
                web = self._web
                if web is not None and web is not last.get("web"):
                    last["web"] = web
                    path = os.path.join(folder, "finder.json")
                    with open(path + ".new", "w") as fh:
                        json.dump(web, fh, separators=(",", ":"))
                    os.replace(path + ".new", path)
                last["n"] = last.get("n", 0) + 1
                for name, attr in (self.PANELS if last["n"] % 3 == 0 else ()):
                    img = getattr(getattr(self, attr, None), "_pil", None)
                    if img is None or last.get(name) is img:
                        continue
                    last[name] = img
                    small = img.convert("RGB").copy()
                    small.thumbnail((640, 640))
                    path = os.path.join(folder, name + ".jpg")
                    small.save(path + ".new", "JPEG", quality=82)
                    os.replace(path + ".new", path)   # a visitor never gets half a picture
            except Exception as e:                    # never let this touch the finder
                print(f"  [PANELS] {e}")
                time.sleep(30)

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
        # The nodes are kept for the Flow view, which draws them over the
        # divergence instead of the inferno.
        self._topo_nodes = (h0, h1, tda_mask, smooth_f64.shape)
        if self.flow_on.get() or self.web_on.get() or self.returns_on.get():
            return
        u8 = (np.clip(smooth_f64, 0, 1) * 255).astype(np.uint8)
        rgb = _INFERNO_LUT[u8]
        if tda_mask is not None and tda_mask.shape == smooth_f64.shape:
            rgb[~tda_mask] = [10, 10, 18]
        img = Image.fromarray(rgb).resize((self.pw, self.ph), Image.BILINEAR)
        self._draw_topology(img, h0, h1, tda_mask, smooth_f64.shape)
        self._set_img(self.lbl_mask, img)

    def show_flow(self, rgb):
        """The Flow view: the divergence picture (render_flow_panel) with the
        topology's numbered nodes over it."""
        if not self.flow_on.get() or self.web_on.get() or self.returns_on.get():
            return
        img = Image.fromarray(rgb)
        nodes = getattr(self, "_topo_nodes", None)
        if nodes is not None:
            self._draw_topology(img, *nodes, hollow=True)
        self._set_img(self.lbl_mask, img)

    def _draw_topology(self, img, h0, h1, tda_mask, shape, hollow=False):
        """Numbered H0/H1 nodes over a panel-sized image, in place. Hollow
        rings (the Flow view) let the picture underneath show through."""
        has_h0 = h0 is not None and len(h0) and h0.shape[1] >= 5
        has_h1 = h1 is not None and len(h1) and h1.shape[1] >= 5
        if has_h0 or has_h1:
            draw = ImageDraw.Draw(img)
            th, tw = shape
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
                    if hollow:
                        draw.ellipse([px-r, py-r, px+r, py+r], outline=label_col, width=2)
                    else:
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

    def _on_mirage(self):
        """A separate local observer reads our published camera JPEGs."""
        import subprocess
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "mirage_start.py")
        try:
            subprocess.Popen([sys.executable, script], stdin=subprocess.DEVNULL,
                             start_new_session=True)
        except OSError as error:
            self._save_status.set("Mirage could not open")
            print(f"  [MIRAGE] {error}")

    def _hold_pressed(self):
        """While an uploaded sound plays, Hold keeps the level it is at now
        (a jump to the box's old number would lose the pattern). The box can
        still be typed in afterwards."""
        level = float(getattr(getattr(self, "_driver", None), "amp", 0.0) or 0.0)
        if self.manual_hold.get() and level > 0 and (self.sound_wave or self.sound_chord):
            self._manual_var.set(f"{level:.4f}")

    def _build_learner_controls(self, row):
        """The learner's controls, on their own row."""
        # ── Manual hold: take the amplitude by hand (the learner pauses and
        # keeps watching), find the pattern you mean, press Still / Moving,
        # release. ──
        self.manual_hold = tk.BooleanVar(value=False)
        self._manual_var = tk.StringVar(value="0.25")
        mrow = tk.Frame(row, bg="#12121E"); mrow.pack(side="left", padx=(4, 14))
        tk.Checkbutton(mrow, text="Hold", variable=self.manual_hold,
                       command=self._hold_pressed,
                       bg="#12121E", fg="#BBBDD0", selectcolor="#1A1A2E",
                       activebackground="#12121E", activeforeground="#BBBDD0",
                       font=("Segoe UI", 10, "bold")).pack(side="right")
        tk.Entry(mrow, textvariable=self._manual_var, width=6, bg="#1A1A2E",
                 fg="#BBBDD0", insertbackground="#BBBDD0",
                 font=("Consolas", 10), bd=0).pack(side="right", padx=4)
        tk.Label(mrow, text="Manual amp", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 9)).pack(side="right")
        # ── Threshold sweep (threshold_sweep.py): at the current frequency,
        # the silent dish, then slowly up until the pattern moves and back
        # down. Owns the amplitude while on; the learner pauses as in Hold. ──
        # Its switch sits on the Second Tone row: on this row it made the
        # window wider than the screen and pushed the right panel off it.
        self.sweep_on = tk.BooleanVar(value=False)

        # ── Teach the learner what "still" and "moving" look like on this
        # rig: each press records the image activity at that moment. The
        # eye calibrates a physical measurement once; after that the learner
        # judges on its own. ──
        self._still_btn = tk.Button(row, text="Still \u2713",
                                    command=lambda: self._calibrate("still"),
                                    bg="#D6E4F7", fg="#12305C",
                                    highlightbackground="#12121E",
                                    font=("Segoe UI", 10, "bold"),
                                    relief="flat", padx=10, pady=4, bd=0)
        self._still_btn.pack(side="left", padx=2)
        self._moving_btn = tk.Button(row, text="Moving \u2717",
                                     command=lambda: self._calibrate("moving"),
                                     bg="#F5D0D0", fg="#8A1414",
                                     highlightbackground="#12121E",
                                     font=("Segoe UI", 10, "bold"),
                                     relief="flat", padx=10, pady=4, bd=0)
        self._moving_btn.pack(side="left", padx=2)

        # ── Flow check: optical flow verifies what the topology calls
        # formed. A pattern that travels over an answer is moving, however
        # still each frame looks. Off = the learner judges as before. ──
        self.flow_check = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Flow check", variable=self.flow_check,
                       bg="#12121E", fg="#9FE0C8", selectcolor="#1A1A2E",
                       activebackground="#12121E", activeforeground="#9FE0C8",
                       font=("Segoe UI", 10, "bold")).pack(side="left", padx=(10, 2))

        # ── The dial: once the learner holds the carrier, add a note and
        # tune its level until the standing wave is perturbed by the amount
        # asked for. Note blank = the next mode above the carrier that the
        # map knows (else a major third up). ──
        self.dial_on = tk.BooleanVar(value=False)
        self._dial_note_var = tk.StringVar(value="")
        self._dial_pct_var = tk.StringVar(value="15")
        drow = tk.Frame(row, bg="#12121E"); drow.pack(side="left", padx=(14, 4))
        tk.Checkbutton(drow, text="Dial", variable=self.dial_on,
                       bg="#12121E", fg="#F5D05A", selectcolor="#1A1A2E",
                       activebackground="#12121E", activeforeground="#F5D05A",
                       font=("Segoe UI", 10, "bold")).pack(side="right")
        tk.Label(drow, text="%", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 9)).pack(side="right")
        tk.Entry(drow, textvariable=self._dial_pct_var, width=4, bg="#1A1A2E",
                 fg="#BBBDD0", insertbackground="#BBBDD0",
                 font=("Consolas", 10), bd=0).pack(side="right", padx=2)
        tk.Label(drow, text="perturb", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 9)).pack(side="right")
        tk.Entry(drow, textvariable=self._dial_note_var, width=6, bg="#1A1A2E",
                 fg="#BBBDD0", insertbackground="#BBBDD0",
                 font=("Consolas", 10), bd=0).pack(side="right", padx=2)
        tk.Label(drow, text="Note Hz", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 9)).pack(side="right")

        # ── Dish size, read off the pattern (DishGeometry). The ruler
        # calibrates the rig once: measure the dish across its inside wall,
        # type it in cm, press Set while a pattern is held. ──
        grow = tk.Frame(row, bg="#12121E"); grow.pack(side="left", padx=(14, 4))
        self._geom_var = tk.StringVar(value="dish \u00d8 \u2014")
        # A fixed width: the text grows from "dish Ø —" to
        # "dish Ø 43mm  ±7% over 2 freqs  n=62" during a run, and each
        # longer one stretched this row, and the window with it, until the
        # right-hand panel was off the screen.
        # 22 units, not characters: on this Mac a unit measured about 8.7 px
        # and a character of the text about 6.3, so 22 holds the longest text
        # (28 characters); 30 made the row 60 px wider than the text ever was.
        tk.Label(grow, textvariable=self._geom_var, bg="#12121E", fg="#9FE0C8",
                 font=("Consolas", 10), width=22, anchor="w").pack(side="left")
        tk.Label(grow, text="ruler \u00d8 cm", bg="#12121E", fg="#7788AA",
                 font=("Segoe UI", 9)).pack(side="left", padx=(10, 2))
        self._ruler_var = tk.StringVar(value="")
        tk.Entry(grow, textvariable=self._ruler_var, width=5, bg="#1A1A2E",
                 fg="#BBBDD0", insertbackground="#BBBDD0",
                 font=("Consolas", 10), bd=0).pack(side="left", padx=2)
        tk.Button(grow, text="Set", command=self._calibrate_ruler,
                  bg="#D6E4F7", fg="#12305C", highlightbackground="#12121E",
                  font=("Segoe UI", 9, "bold"), relief="flat", padx=8, pady=2,
                  bd=0).pack(side="left", padx=2)


    @property
    def manual_amp(self):
        try:
            return max(0.0, min(1.0, float(self._manual_var.get())))
        except ValueError:
            return 0.0

    @property
    def dial_note(self):
        """The note to dial, Hz, or None for 'the map's next mode up'."""
        try:
            v = float(self._dial_note_var.get())
            return v if v > 0 else None
        except ValueError:
            return None

    @property
    def dial_target(self):
        """The wanted perturbation: extra motion as a fraction (entry is %)."""
        try:
            return max(0.01, min(0.9, float(self._dial_pct_var.get()) / 100.0))
        except ValueError:
            return 0.15

    def _calibrate(self, which):
        c = self._controller
        if c is not None and hasattr(c, "calibrate"):
            c.calibrate(which)
        else:
            print("  [calibrate] only the learner (Strategy: Learn) takes this")

    def _on_stop(self):
        """Stop the running search and silence the tone. Also turns off Auto
        Scan so it doesn't immediately launch the next frequency."""
        if self.autoscan:
            self._toggle_autoscan()
        self._sound_set_playing(False)
        if self._controller is not None:
            secondary = getattr(self._controller, "second_tone", None)
            if secondary is not None:
                secondary.cancel("Stop pressed")
            self._controller.abort()
        # Silence the audio right now, without waiting for the next frame
        if self._driver is not None:
            self._driver.set_amp(0.0)

    def _build_sound_controls(self, row):
        """Sound...: pick an audio file, average the whole of it, fold it by
        octaves into one octave, and find its resonance -- the same path as
        typing the frequency and pressing Find.

        Sound... only analyses; Start plays the result in whichever mode is
        selected at that moment (so one file can be tried several ways),
        Stop silences it.

        Fractal: four scales of grains resynthesized as a periodic waveform.
        Tone: the average's single strongest peak, one sine.
        Chord: the WHOLE average folded into the octave; its strongest note
        is the carrier the learner tunes, the others ride on it as partials
        at the sound's own balance (main loop: `sound_chord`).
        Cycle: every pitched atom of the sound repitched to one period, slid
        into step and summed -- the sound's average cycle, looped as the
        carrier's own waveform: a flat tone with the sound's shape
        (main loop: `sound_wave`)."""
        self.sound_chord = None
        self.sound_wave = None
        self._sound_result = None
        self._sound_playing = False
        if not HAVE_STANDING_TONE:
            return
        srow = tk.Frame(row, bg="#12121E"); srow.pack(side="left", padx=(4, 14))
        self._sound_btn = tk.Button(srow, text="Sound…",
                                    command=self._on_sound,
                                    bg="#F7E6C8", fg="#5C3A0A",
                                    highlightbackground="#12121E",
                                    font=("Segoe UI", 10, "bold"),
                                    relief="flat", padx=12, pady=2, bd=0)
        self._sound_btn.pack(side="left", padx=(0, 4))
        self._sound_play_btn = tk.Button(srow, text="\u25B6 Start",
                                         command=self._on_sound_play,
                                         state="disabled",
                                         bg="#CDEBD8", fg="#12401F",
                                         highlightbackground="#12121E",
                                         font=("Segoe UI", 10, "bold"),
                                         relief="flat", padx=10, pady=2, bd=0)
        self._sound_play_btn.pack(side="left", padx=(0, 8))
        # Where the sound plays. A number = exactly that frequency: the cycle's
        # shape and the chord's intervals ride on whatever carrier it is. (It
        # used to be the bottom of an octave the sound was folded into, so 100
        # played the sound's own A at 110.8 -- not what anyone typing a
        # frequency expects.) Empty = that fold, into the dish's 45-90 Hz
        # window, which keeps the sound's own note.
        tk.Label(srow, text="at", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(0, 2))
        self._sound_into_var = tk.StringVar(value="")
        tk.Entry(srow, textvariable=self._sound_into_var, bg="#1A1A2E",
                 fg="#BBBDD0", insertbackground="#4C9BE8", font=("Consolas", 10),
                 width=4, bd=0, relief="flat").pack(side="left", padx=1)
        tk.Label(srow, text="Hz", bg="#12121E", fg="#8FA0C8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(1, 6))
        self._sound_mode = tk.StringVar(value="tone")
        menu = tk.OptionMenu(srow, self._sound_mode, "tone", "chord", "cycle", "fractal", "mirror",
                             command=self._sound_mode_changed)
        menu.configure(bg="#12121E", fg="#F5B85A", highlightthickness=0,
                       font=("Segoe UI", 9), width=7)
        menu.pack(side="left")
        self._grain_window = None
        # The sound's status text sits on the Second Tone row (see there).
        # Here, at the end of this row, its 44 reserved characters were about
        # 350 px of empty space past "cycle": the row was wider than the
        # screen, the window grew to fit it, and the right-hand panel was cut
        # off.
        self._sound_var = tk.StringVar(value="")

    def _show_grains(self):
        """Display the same one-cycle table the driver receives."""
        window = tk.Toplevel(self.root)
        self._grain_window = window
        window.title("The sound and its mirror, as one cycle" if self.sound_wave.get("mirror")
                     else "Harmonic fractal granulation")
        canvas = tk.Canvas(window, width=440, height=210, bg="#10152d", highlightthickness=0)
        canvas.pack()
        controls = tk.Frame(window)
        controls.pack(pady=6)
        entry = tk.Entry(controls, textvariable=self._freq_var, width=8)
        entry.pack(side="left")
        tk.Label(controls, text="Hz").pack(side="left")

        def retune(event=None):
            if self.sound_wave and "grains" in self.sound_wave:
                self._sound_retune()
                self._on_find(force_relock=True)

        entry.bind("<Return>", retune)
        tk.Button(controls, text="Retune", command=retune).pack(side="left")
        tk.Button(controls, text="Stop", command=self._on_stop).pack(side="left")
        canvas.create_oval(24, 24, 176, 176, outline="#38486b")
        canvas.create_line(200, 100, 430, 100, fill="#38486b")
        cursor = canvas.create_oval(0, 0, 8, 8, fill="#ffc181", outline="")
        previous = None

        def refresh():
            nonlocal previous
            if self._grain_window is not window:
                return
            wave = self.sound_wave
            if not wave or "grains" not in wave:
                self._grain_window = None
                window.destroy()
                return
            table = wave["table"]
            if previous is not table:
                previous = table
                canvas.delete("trace")
                ring, line = [], []
                for i in range(len(table) + 1):
                    u = i / len(table)
                    r = 76 + 20 * table[i % len(table)]
                    ring.extend((100 + r * math.sin(math.tau*u), 100 - r * math.cos(math.tau*u)))
                    line.extend((200 + 230*u, 100 - 65*table[3*i % len(table)]))
                for points in (ring, line):
                    canvas.create_line(*points, fill="#77deea", width=2, tags="trace")
                hz = wave["carrier"]
                canvas.create_text(320, 188, text=f"{hz:.1f} Hz    {1000/hz:.2f} ms per cycle",
                                   fill="white", tags="trace")
                canvas.tag_raise(cursor)
            # A slowed phase marker keeps the cycle readable at audio rates.
            u = (time.monotonic() * .4) % 1
            r = 76 + 20 * table[int(u * len(table))]
            x, y = 100 + r * math.sin(math.tau*u), 100 - r * math.cos(math.tau*u)
            canvas.coords(cursor, x-4, y-4, x+4, y+4)
            window.after(40, refresh)

        def close():
            self._grain_window = None
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close)
        refresh()

    def _on_sound(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a sound",
            filetypes=[("Audio", "*.wav *.mp3 *.m4a *.aac *.aif *.aiff *.aifc *.caf *.flac *.mp4 *.ogg *.opus *.webm"),
                       ("All files", "*")])
        if not path:
            return
        lo = self.SOUND_FOLD_LO          # Start places it; this is only the first look
        hi = 2 * lo
        self._sound_var.set(f"averaging {os.path.basename(path)}…")
        self._sound_btn.configure(state="disabled")

        # The window is driven by tick() -> root.update(), not mainloop(), so a
        # worker thread cannot call root.after() ("main thread is not in main
        # loop" -- the result was silently lost). The worker only fills a box;
        # the Tk thread polls it.
        box = []

        def work():
            try:
                box.append(standing_tone.analyze(path, lo, hi))
            except Exception as e:
                box.append(e)
        threading.Thread(target=work, daemon=True).start()

        def poll():
            if not self._alive:
                return
            if box:
                self._on_sound_done(box[0])
            else:
                self.root.after(50, poll)
        self.root.after(50, poll)

    def _on_sound_done(self, r):
        self._sound_btn.configure(state="normal")
        if isinstance(r, Exception):
            self._sound_var.set(self._fit(str(r), 44))
            print(f"  [sound] {r}")
            return
        self._sound_result = r
        self._sound_play_btn.configure(state="normal")
        cyc = r.get("cycle")
        self._sound_var.set(self._fit(
            f"{r['name']}: {r['note']}"
            + (f" coh {cyc['coherence']:.2f}" if cyc else " no pitch")
            + " \u2014 ready", 44))
        print(f"  [sound] loaded {r['name']} ({r['seconds']:.1f} s): tone "
              f"{r['source_hz']:.2f} Hz ({r['note']})"
              + (f", cycle {cyc['f0']:.2f} Hz coherence {cyc['coherence']:.2f}"
                 if cyc else ", no pitched atoms"))

    def _sound_set_playing(self, on):
        self._sound_playing = on
        if not on:
            self.sound_chord = self.sound_wave = None
            if getattr(self, "_grain_window", None) is not None:
                self._grain_window.destroy()
                self._grain_window = None
        if hasattr(self, "_sound_play_btn"):
            self._sound_play_btn.configure(
                text="\u25A0 Stop" if on else "\u25B6 Start",
                bg="#F5D0D0" if on else "#CDEBD8",
                fg="#8A1414" if on else "#12401F")

    SOUND_FOLD_LO = 45.0      # empty box: fold by octaves into 45-90 Hz

    def _sound_mode_changed(self, mode):
        pitch = self._sound_into_var.get().strip()
        if mode == "fractal" and not pitch:
            self._sound_into_var.set("40")
        elif mode != "fractal" and pitch in ("0", "40"):
            self._sound_into_var.set("")

    def _sound_at(self):
        """The frequency typed in the `at` box, or None for the fold."""
        try:
            pitch = float(self._sound_into_var.get())
            if self._sound_mode.get() == "fractal":
                return pitch if math.isfinite(pitch) and pitch >= 1 else None
            return max(1.0, pitch)
        except ValueError:
            return None

    def _sound_retune(self):
        """A frequency typed while a sound plays MOVES the sound there: the
        cycle's shape and the chord's intervals ride on whatever carrier the
        learner drives, so any Hz works, not only octaves of the original."""
        if not self._sound_playing:
            return
        try:
            f = max(1.0, float(self._freq_var.get()))
        except ValueError:
            return
        if self.sound_wave and "grains" in self.sound_wave:
            f = round(f, 1)
            rate = getattr(self._driver, "samplerate", 44100)
            if not math.isfinite(f) or f > .47 * rate:
                self.set_freq_display(self.sound_wave["carrier"])
                self._sound_var.set("Pitch outside the audio device range")
                return
            self.set_freq_display(f)
            self.sound_wave["table"] = standing_tone.grain_table(self.sound_wave["grains"], f, rate)
        for snd in (self.sound_wave, self.sound_chord):
            if snd is not None:
                snd["carrier"] = f
        name = self._sound_result["name"] if self._sound_result else "sound"
        self._sound_var.set(self._fit(f"{name}: moved \u2192 {f:.1f} Hz", 44))
        print(f"  [sound] moved to {f:.1f} Hz")

    def _on_sound_play(self):
        if self._sound_playing:
            self._on_stop()               # abort + silence; resets the button
        elif self._sound_result is not None:
            self._start_sound(self._sound_result)

    def _remote_find(self, command):
        """Route visitor tones through the same waveform and learner as Sound."""
        hz = round(command["hz"], 1)
        if command["cmd"] == "fractal":
            if not HAVE_STANDING_TONE:
                return
            grains = rig_control.decode_wave(command["wave"])
            table = standing_tone.grain_table(grains, hz, self._driver.samplerate)
            if self.autoscan:
                self._toggle_autoscan()
            self._sound_set_playing(False)
            self.sound_wave = dict(carrier=hz, table=table, grains=grains, remote=True)
            self._sound_var.set(f"Live fractal · {hz:.1f} Hz")
        elif self.sound_wave and self.sound_wave.get("remote"):
            self._sound_set_playing(False)
            self._sound_var.set(f"Live tone · {hz:.1f} Hz")
        self.set_freq_display(hz)
        self._on_find(True)

    def _start_sound(self, r):
        # Read NOW, not at upload, so changing the box and pressing Start is
        # enough. The chord's intervals are always taken from the 45-90 fold;
        # a typed frequency then moves the whole sound there exactly.
        r = standing_tone.refold(r, self.SOUND_FOLD_LO)
        at = self._sound_at()
        if self._sound_mode.get() == "fractal" and at is None:
            self._sound_var.set("Choose a fractal pitch of at least 1 Hz")
            return
        if at is not None:
            r = dict(r, drive_hz=at)
            if r.get("cycle"):
                r["cycle"] = dict(r["cycle"], drive_hz=at)
            if r.get("chord"):
                f0 = r["chord"][0][0]
                r["chord"] = [(f * at / f0, lv) for f, lv in r["chord"]]
        mode = self._sound_mode.get()
        cyc = r.get("cycle")
        ch = r.get("chord") if mode == "chord" else None
        self.sound_chord = self.sound_wave = None
        if mode == "fractal":
            carrier = round(r["drive_hz"], 1)
            rate = getattr(self._driver, "samplerate", 44100)
            if not math.isfinite(carrier) or carrier > .47 * rate:
                self._sound_var.set("Pitch outside the audio device range")
                return
            table = standing_tone.grain_table(r["grains"], carrier, rate)
            self.sound_wave = dict(carrier=carrier, table=table, grains=r["grains"])
            r = dict(r, drive_hz=carrier)
            self._sound_var.set(self._fit(f"Fractal {carrier:.1f} Hz · {r['name']}", 44))
            self._show_grains()
        elif mode == "mirror":
            # The whole recording's loudness shape, then its inverse, as one
            # cycle (standing_tone.mirror_cycle). Empty box = the recording's
            # own strongest note, dropped by octaves into 40-80 Hz.
            carrier = round(at if at is not None
                            else standing_tone.fold(r["source_hz"], 40.0, 80.0), 1)
            rate = getattr(self._driver, "samplerate", 44100)
            if not math.isfinite(carrier) or carrier > .47 * rate:
                self._sound_var.set("Pitch outside the audio device range")
                return
            table = standing_tone.grain_table(r["mirror"], carrier, rate)
            self.sound_wave = dict(carrier=carrier, table=table, grains=r["mirror"], mirror=True)
            r = dict(r, drive_hz=carrier)
            self._sound_var.set(self._fit(f"Mirror {carrier:.1f} Hz · {r['name']}", 44))
            self._show_grains()
        elif mode == "cycle" and cyc:
            carrier = round(cyc["drive_hz"], 1)
            self.sound_wave = {"carrier": carrier, "table": cyc["table"]}
            r = dict(r, drive_hz=carrier)
            self._sound_var.set(self._fit(
                f"{r['name']}: cycle {cyc['note']} \u2192 {carrier:.1f} "
                f"coh {cyc['coherence']:.2f}", 44))
            print(f"  [sound] cycle {cyc['f0']:.2f} Hz ({cyc['note']}) from "
                  f"{cyc['atoms']} atoms, coherence {cyc['coherence']:.2f} "
                  f"(1 = every atom the same shape)")
        elif mode == "cycle":
            # Nothing pitched to average (noise, a hiss): fall back to the tone.
            self._sound_var.set(self._fit(
                f"{r['name']}: no pitch \u2192 tone {r['drive_hz']:.1f}", 44))
            print("  [sound] no pitched atoms to average -- playing the tone")
        elif ch:
            # The box holds 0.1 Hz, so the partials are kept as ratios to the
            # carrier the learner actually drives, not as absolute Hz.
            carrier = round(ch[0][0], 1)
            self.sound_chord = {"carrier": carrier,
                                "voices": [(f / ch[0][0], lv) for f, lv in ch[1:]]}
            r = dict(r, drive_hz=carrier)
            notes = " ".join(standing_tone.note_name(f).split()[0] for f, _ in ch)
            self._sound_var.set(self._fit(f"{r['name']}: {notes}", 44))
            print("  [sound] chord " + ", ".join(
                f"{f:.2f} Hz {standing_tone.note_name(f)} x{lv:.2f}" for f, lv in ch))
        else:
            self._sound_var.set(self._fit(
                f"{r['name']}: {r['source_hz']:.1f} Hz {r['note']} "
                f"→ {r['drive_hz']:.1f}", 44))
        print(f"\n  >>> SOUND {r['name']} ({r['seconds']:.1f} s, "
              f"{r['frames']} frames): standing tone {r['source_hz']:.2f} Hz "
              f"({r['note']}) -> drive {r['drive_hz']:.2f} Hz <<<\n")
        if self.autoscan:          # a scan would hop straight off the sound
            self._toggle_autoscan()
        self.set_freq_display(r['drive_hz'])
        self._on_find(force_relock=True)
        self._sound_set_playing(True)

    def _toggle_autoscan(self):
        """Flip auto-scan. The main loop watches this flag and starts a new
        search whenever the controller finishes one."""
        self.autoscan = not self.autoscan
        if self.autoscan:
            self._sound_set_playing(False)
            self._scan_btn.configure(text="Stop Scan", bg="#F5D0D0", fg="#8A1414")
            lo, hi = self.scan_range
            print(f"\n  >>> AUTO SCAN ON — stepping {lo:.0f}Hz -> {hi:.0f}Hz "
                  f"sequentially <<<\n")
        else:
            self._scan_btn.configure(text="Auto Scan", bg="#DED0F7", fg="#3A1A6E")
            self.set_scan_status("")
            print("\n  >>> AUTO SCAN OFF <<<\n")

    def _on_scan_musical(self):
        """The lattice and the linear sweep keep different cursors, so restart
        the sweep rather than resuming from a frequency the other one chose."""
        self._scan_restart = True

    @property
    def scan_musical(self):
        return bool(self._scan_musical.get())

    @property
    def scan_step(self):
        """Hz between stops of a linear sweep (the entry; never under 0.1)."""
        try:
            return max(0.1, float(self._scan_step_var.get()))
        except ValueError:
            return 5.0

    @property
    def scan_dwell(self):
        """Seconds the learner gets at each stop (the entry; never under 5)."""
        try:
            return max(5.0, float(self._scan_dwell_var.get()))
        except ValueError:
            return 180.0

    def set_geom_status(self, text):
        try:
            self._geom_var.set(text)
        except Exception:
            pass

    def _calibrate_ruler(self):
        """The ruler: the dish's real inside diameter fixes the rig's scale
        factor once (optics, mask placement); every dish after uses it."""
        g = getattr(self, "_geometry", None)
        try:
            cm = float(self._ruler_var.get())
        except ValueError:
            print("  [GEOM] ruler: type the dish's inside diameter in cm, then Set")
            return
        if g is None or cm <= 0:
            return
        before = g.estimate()
        c = g.calibrate(cm * 10.0 / 2.0)
        if c is None:
            print("  [GEOM] ruler: nothing measured yet this session -- hold a formed "
                  "pattern for a few answers, then Set")
            return
        print(f"\n  === RULER: dish {cm:.1f} cm across; the pattern read "
              f"{2 * before['r_mm'] / 10:.1f} cm -> scale {c:.3f} for this rig "
              f"(saved; every dish after is measured with it) ===\n")
        self.set_geom_status(g.label())

    def set_scan_status(self, text):
        try:
            self._scan_status.set(text)
        except Exception:
            pass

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
    MIDI_STATUS_CHARS = 58
    STATUS_CHARS = 168

    @staticmethod
    def _fit(text, n):
        return text if len(text) <= n else text[:n - 1] + "…"

    def set_status(self, text):
        self._status.set(self._fit(text, self.STATUS_CHARS))

    def set_midi_status(self, text):
        self._midi_var.set(self._fit(text, self.MIDI_STATUS_CHARS))

    def _on_test(self):
        if self._on_test_midi:
            self._on_test_midi()

    # ── MUSIC control strip ────────────────────────────────────────────────
    def _build_music_strip(self):
        BG = "#141422"
        LBL = dict(bg=BG, fg="#8FA0C8", font=("Segoe UI", 10))
        CHK = dict(bg=BG, selectcolor="#2A2A44", activebackground=BG,
                   activeforeground="white", font=("Segoe UI", 10))

        outer = tk.Frame(self.root, bg=BG, pady=5)
        outer.grid(row=8, column=0, columnspan=3, sticky="ew")
        self._mtop = tk.Frame(outer, bg=BG)
        self._mtop.pack(side="top", fill="x")
        self._synth_row = tk.Frame(outer, bg=BG, pady=3)
        self._synth_row.pack(side="top", fill="x")
        tone_row = tk.Frame(outer, bg=BG, pady=3)
        tone_row.pack(side="top", fill="x")
        self.second_command = None
        self.second_hz = tk.StringVar(value="1")
        self.second_limit = tk.StringVar(value="0.05")
        self.second_seconds = tk.StringVar(value="30")
        tk.Label(tone_row, text="SECOND TONE  Hz", **LBL).pack(side="left", padx=(12, 3))
        tk.Entry(tone_row, textvariable=self.second_hz, width=7).pack(side="left")
        tk.Label(tone_row, text="Amplitude limit", **LBL).pack(side="left", padx=(8, 3))
        tk.Entry(tone_row, textvariable=self.second_limit, width=7).pack(side="left")
        tk.Label(tone_row, text="Seconds to limit", **LBL).pack(side="left", padx=(8, 3))
        tk.Entry(tone_row, textvariable=self.second_seconds, width=5).pack(side="left")
        for label, action in (("Tune", "tune"), ("Hold", "hold"), ("Stop tone / check carrier", "stop")):
            tk.Button(tone_row, text=label,
                      command=lambda a=action: setattr(self, "second_command", a)).pack(side="left", padx=4)
        tk.Checkbutton(tone_row, text="Threshold sweep", variable=self.sweep_on,
                       bg=BG, fg="#FFD27F", selectcolor="#1A1A2E",
                       activebackground=BG, activeforeground="#FFD27F",
                       font=("Segoe UI", 10, "bold")).pack(side="left", padx=(24, 4))
        # Record the dish itself (192 px crops, 5 a second, about 11 MB a
        # minute) into build/recordings while ticked. Off unless ticked.
        self.record_on = tk.BooleanVar(value=False)
        tk.Checkbutton(tone_row, text="Record dish", variable=self.record_on,
                       bg=BG, fg="#FF9E9E", selectcolor="#1A1A2E",
                       activebackground=BG, activeforeground="#FF9E9E",
                       font=("Segoe UI", 10, "bold")).pack(side="left", padx=(16, 4))
        tk.Label(tone_row, textvariable=self._sound_var, bg=BG, fg="#F5B85A",
                 font=("Consolas", 9), width=44, anchor="w").pack(side="left", padx=(16, 0))
        self.second_status = tk.StringVar(value="Lock the carrier first. Tune raises one sine; Hold keeps its level; Stop checks the carrier.")
        tk.Label(outer, textvariable=self.second_status, bg=BG, fg="#7FFFD4",
                 anchor="w", font=("Segoe UI", 10)).pack(side="top", fill="x", padx=12)
        self._organisation = tk.StringVar(value="Web measurements: waiting for camera")
        tk.Label(outer, textvariable=self._organisation, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(side="top", fill="x", padx=12)
        # The dish's kinds of pattern (kinds.py), live.
        self._kinds = tk.StringVar(value="Kinds: waiting for the silent dish")
        tk.Label(outer, textvariable=self._kinds, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(side="top", fill="x", padx=12)
        self._relations = tk.StringVar(value="Relations: waiting for camera")
        relation_row = tk.Frame(outer, bg=BG)
        relation_row.pack(side="top", fill="x", padx=12)
        self.relations_record = tk.BooleanVar(value=True)
        tk.Checkbutton(relation_row, text="Record relations", variable=self.relations_record,
                       bg=BG, fg="#A7D7FF", selectcolor="#1A1A2E",
                       activebackground=BG, activeforeground="#A7D7FF",
                       font=("Segoe UI", 10)).pack(side="left", padx=(0, 8))
        tk.Label(relation_row, textvariable=self._relations, bg=BG, fg="#A7D7FF",
                 font=("Segoe UI", 10), anchor="w", wraplength=1040).pack(side="left", fill="x", expand=True)
        # What the monitoring is REALLY doing, measured, not what it was asked.
        self._monitor = tk.StringVar(value="")
        tk.Label(outer, textvariable=self._monitor, bg=BG, fg="#BBBDD0",
                 font=("Consolas", 10), anchor="w").pack(
                     side="top", fill="x", padx=12)
        self._synth_status = tk.StringVar(value="Synth off")
        tk.Label(outer, textvariable=self._synth_status, bg=BG, fg="#7FFFD4",
                 font=("Segoe UI", 10), anchor="w").pack(
                     side="top", fill="x", padx=12)
        tk.Label(outer, text="Automatic tuning: leave Manual amplitude off. Uses perturb % above; music pauses while each note is measured.",
                 bg=BG, fg="#8FA0C8", font=("Segoe UI", 10),
                 anchor="w").pack(side="top", fill="x", padx=12)
        self._mbot = tk.Frame(outer, bg=BG, pady=2)
        self._mbot.pack(side="top", fill="x")
        self._mbot2 = tk.Frame(outer, bg=BG, pady=2)
        self._mbot2.pack(side="top", fill="x")
        self._outer = outer

        # ---- top row: toggles + the one dropdown that matters for the mode ----
        tk.Label(self._mtop, text="MUSIC", bg=BG, fg="#50C878",
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(12, 10))

        self._m_music = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Music", variable=self._m_music,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 8))

        self._m_send = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Send MIDI", variable=self._m_send,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 8))

        self._m_auto = tk.BooleanVar(value=False)
        tk.Checkbutton(self._mtop, text="Auto-learn", variable=self._m_auto,
                       command=self._apply_music, fg="#FFD54F",
                       font=("Segoe UI", 10, "bold"), bg=BG, selectcolor="#3A3A22",
                       activebackground=BG, activeforeground="white"
                       ).pack(side="left", padx=(0, 12))

        tk.Label(self._mtop, text="Mode", **LBL).pack(side="left", padx=(0, 3))
        self._m_mode = tk.StringVar(value="loops")
        om = tk.OptionMenu(self._mtop, self._m_mode, "loops", "harmony",
                           "oscillators", "geo", "chord", "node",
                           command=self._apply_music)
        om.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                  activebackground="#C0C8E0", activeforeground="#12121E",
                  highlightbackground=BG, highlightthickness=0, bd=0)
        om.pack(side="left", padx=(0, 12))

        self._m_just = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Just / MPE", variable=self._m_just,
                       command=self._apply_music, fg="#7FD0FF",
                       **CHK).pack(side="left", padx=(0, 10))

        self._m_emo = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Emotion", variable=self._m_emo,
                       command=self._apply_music, fg="#FFCC80",
                       **CHK).pack(side="left", padx=(0, 10))

        self._m_motif = tk.BooleanVar(value=True)
        tk.Checkbutton(self._mtop, text="Motif", variable=self._m_motif,
                       command=self._apply_music, fg="#FFB4E6",
                       **CHK).pack(side="left", padx=(0, 12))

        # Water leads: the composition retunes the dish itself. This takes the
        # carrier away from the resonance finder, so it is a toggle rather than
        # a slider — you are either hunting resonances or playing them. (Under
        # the Learn strategy the harmony asks and the learner keeps the
        # carrier: root from the map, interval through the dial.)
        self._m_dish = tk.BooleanVar(value=False)
        tk.Checkbutton(self._mtop, text="Water leads", variable=self._m_dish,
                       command=self._apply_music, fg="#7FFFD4",
                       **CHK).pack(side="left", padx=(0, 12))

        tk.Button(self._mtop, text="Panic", command=self._music_panic,
                  bg="#F5D0D0", fg="#8A1414", highlightbackground=BG,
                  font=("Segoe UI", 10, "bold"),
                  relief="flat", padx=16, pady=3, bd=0).pack(side="right",
                                                             padx=(4, 12))

        # ── MIDI destination ──
        # Always visible, because it applies to every mode and it is the first
        # thing to check when nothing sounds. A hardware interface cannot
        # subscribe to a virtual port, so picking it here talks to the
        # instrument directly instead of needing a bridge app in between.
        tk.Label(self._mtop, text="MIDI output", **LBL).pack(side="left", padx=(0, 3))
        self._m_port = tk.StringVar(value=HypergraphVoicer.VIRTUAL)
        self._port_menu = tk.OptionMenu(self._mtop, self._m_port,
                                        HypergraphVoicer.VIRTUAL,
                                        command=self._apply_music)
        self._port_menu.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0",
                               fg="#12121E", activebackground="#C0C8E0",
                               activeforeground="#12121E",
                               highlightbackground=BG, highlightthickness=0,
                               bd=0)
        self._port_menu.pack(side="left", padx=(0, 12))
        # Rebuild the list every time it is opened, so gear plugged in after
        # launch shows up without restarting.
        self._port_menu["menu"].config(postcommand=self._refresh_ports)
        self._refresh_ports()

        # ── The built-in synth ──
        # It plays into the water unless a separate output is picked to monitor
        # on. The learner tunes each note to the perturb %; `by hand` gives you
        # one amp for all of them instead, in the carrier's units.
        tk.Label(self._synth_row, text="INTERNAL SYNTH", bg=BG, fg="#50C878",
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(12, 10))
        self._m_internal = tk.BooleanVar(value=False)
        tk.Checkbutton(self._synth_row, text="Synth on", variable=self._m_internal,
                       command=self._apply_music, fg="#BBBDD0",
                       **CHK).pack(side="left", padx=(0, 3))
        self._m_ear = tk.StringVar(value=EarSynth.WATER)
        self._ear_menu = tk.OptionMenu(self._synth_row, self._m_ear, EarSynth.WATER,
                                       command=self._apply_music)
        self._ear_menu.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0",
                              fg="#12121E", activebackground="#C0C8E0",
                              activeforeground="#12121E",
                              highlightbackground=BG, highlightthickness=0,
                              bd=0)
        self._ear_menu.pack(side="left", padx=(0, 6))
        self._ear_menu["menu"].config(postcommand=self._refresh_ears)
        self.ear_by_hand = tk.BooleanVar(value=False)
        tk.Checkbutton(self._synth_row, text="Manual amplitude", variable=self.ear_by_hand,
                       fg="#BBBDD0", **CHK).pack(side="left", padx=(0, 3))
        tk.Label(self._synth_row, text="Music amplitude", **LBL).pack(side="left", padx=(0, 2))
        self._m_ear_level = tk.DoubleVar(value=0.25)
        tk.Scale(self._synth_row, variable=self._m_ear_level, from_=0.0,
                 to=SineDriver.MAX_SUM, resolution=0.01, orient="horizontal",
                 length=110, width=12,
                 showvalue=True, command=lambda _e: self._apply_music(), bg=BG,
                 fg="#DDE2F5", troughcolor="#22223A", highlightthickness=0,
                 font=("Consolas", 9), sliderrelief="flat", bd=0,
                 activebackground="#5A5A88").pack(side="left", padx=(0, 12))

        # Which MIDI channel a single-channel instrument is listening on. Only
        # meaningful with Just/MPE OFF — MPE spreads voices over 2…16 by design
        # and leaves channel 1 free, so a hardware synth set to one channel
        # hears nothing until this and that toggle agree.
        tk.Label(self._mtop, text="ch", **LBL).pack(side="left", padx=(0, 3))
        self._m_chan = tk.IntVar(value=1)
        cm = tk.OptionMenu(self._mtop, self._m_chan, *range(1, 17),
                           command=self._apply_music)
        cm.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                  activebackground="#C0C8E0", activeforeground="#12121E",
                  highlightbackground=BG, highlightthickness=0, bd=0)
        cm.pack(side="left", padx=(0, 12))

        # A container per mode-specific control, so we can show/hide as a unit.
        self._mrow = {}

        def _menu(name, label, var, opts):
            fr = tk.Frame(outer, bg=BG)
            tk.Label(fr, text=label, **LBL).pack(side="left", padx=(0, 3))
            mm = tk.OptionMenu(fr, var, *opts, command=self._apply_music)
            mm.config(font=("Segoe UI", 10, "bold"), bg="#D8DEF0", fg="#12121E",
                      activebackground="#C0C8E0", activeforeground="#12121E",
                      highlightbackground=BG, highlightthickness=0, bd=0)
            mm.pack(side="left")
            self._mrow[name] = fr

        def _slider(name, label, lo, hi, res, init):
            # Master is `outer`, not a row, so visibility can pack it into
            # either row (tk only allows in_= a master or its descendant).
            fr = tk.Frame(outer, bg=BG)
            tk.Label(fr, text=label, **LBL).pack(side="left", padx=(0, 2))
            var = tk.DoubleVar(value=init)
            tk.Scale(fr, variable=var, from_=lo, to=hi, resolution=res,
                     orient="horizontal", length=96, width=12, showvalue=True,
                     command=lambda _e: self._apply_music(), bg=BG, fg="#DDE2F5",
                     troughcolor="#22223A", highlightthickness=0,
                     font=("Consolas", 9), sliderrelief="flat", bd=0,
                     activebackground="#5A5A88").pack(side="left")
            self._mrow[name] = fr
            return var

        self._m_lscale = tk.StringVar(value="minor")
        _menu("scale", "Scale", self._m_lscale,
              sorted(HypergraphVoicer.SCALES.keys()))
        self._m_circle = tk.StringVar(value="fifths")
        _menu("circle", "Circle", self._m_circle, ["fifths", "chromatic"])
        self._m_harmony = tk.StringVar(value="minor")
        _menu("key", "Key", self._m_harmony, ["major", "minor", "dorian"])

        self._m_tonic   = _slider("root", "root", 24, 60, 1, 45)
        self._m_loct    = _slider("octaves", "octaves", 1, 5, 1, 3)
        self._m_lvoices = _slider("voices", "voices", 1, 24, 1, 12)
        self._m_bend    = _slider("bend", "bend", 2, 96, 1, 48)
        # The one tempo control. 3 BPM = a 20 s beat, slow enough to drift.
        self._m_bpm     = _slider("bpm", "BPM", 3, 240, 1, 72)
        self._m_resp    = _slider("respond", "respond", 0.0, 1.0, 0.05, 0.6)
        self._m_sym     = _slider("symmetry", "symmetry", 0.0, 1.0, 0.05, 0.75)
        self._m_reg     = _slider("register", "register", 36, 84, 1, 60)
        self._m_drift   = _slider("drift", "drift", 0.0, 1.0, 0.05, 0.35)
        self._m_novel   = _slider("novelty", "novelty", 0.0, 1.0, 0.05, 0.5)
        self._m_keyg    = _slider("keygrav", "key", 0.0, 1.0, 0.05, 0.4)
        self._m_tempo   = _slider("tempo", "water<>tempo", -1.0, 1.0, 0.05, 0.5)
        self._m_emob    = _slider("emob", "water<>arc", 0.0, 1.0, 0.05, 0.5)
        self._m_emos    = _slider("emos", "sect s", 10, 180, 5, 45)
        self._m_plast   = _slider("plast", "plastic", 0.0, 1.0, 0.05, 0.25)
        self._m_codex   = _slider("codex", "codex", 0.0, 1.0, 0.05, 0.4)
        self._m_mdiv    = _slider("mdiv", "beats/chord", 0.25, 8.0, 0.25, 2.0)
        self._m_mvary   = _slider("mvary", "motif var", 0.0, 1.0, 0.05, 0.35)

        self._vis_key = None
        self._update_music_visibility("loops", True)

    # Show only the controls that matter for the current mode, so the strip
    # stays legible instead of being a wall of tiny sliders.
    _MODE_MENU = {"loops": "scale", "harmony": "key", "geo": "circle",
                  "chord": "key"}
    _MODE_SLIDERS = {
        "loops": ["root", "octaves", "voices"],
        "harmony": ["root", "octaves", "voices", "bpm", "drift", "novelty",
                    "keygrav", "tempo", "mdiv", "mvary",
                    "emob", "emos", "plast", "codex"],
        "oscillators": ["voices"],
        "geo":   ["root", "bpm", "symmetry", "register"],
        "chord": ["root", "bpm", "respond", "register"],
        "node":  [],
    }

    def _refresh_ports(self):
        """Repopulate the Out menu from what is plugged in right now."""
        menu = self._port_menu["menu"]
        menu.delete(0, "end")
        for name in HypergraphVoicer.available_ports():
            menu.add_command(
                label=name,
                command=lambda n=name: (self._m_port.set(n),
                                        self._apply_music()))

    @property
    def ear_level(self):
        """The music's amp as the slider sets it."""
        try:
            return float(self._m_ear_level.get())
        except (tk.TclError, ValueError):
            return 0.0

    def _refresh_ears(self):
        """Repopulate the Internal output menu: the water, then the rest."""
        if self._ear is None:
            return
        menu = self._ear_menu["menu"]
        menu.delete(0, "end")
        for name in [self._ear.water_label()] + self._ear.choices():
            menu.add_command(
                label=name,
                command=lambda n=name: (self._m_ear.set(n),
                                        self._apply_music()))

    def _update_music_visibility(self, mode, just):
        key = (mode, bool(just))
        if key == self._vis_key:
            return
        self._vis_key = key
        for fr in self._mrow.values():
            fr.pack_forget()
        menu = self._MODE_MENU.get(mode)
        if menu:
            self._mrow[menu].pack(in_=self._mtop, side="left", padx=(0, 12))
        names = list(self._MODE_SLIDERS.get(mode, []))
        if just:
            names.append("bend")
        # Wrap onto a second row rather than growing the window sideways.
        per_row = 7
        for i, nm in enumerate(names):
            row = self._mbot if i < per_row else self._mbot2
            self._mrow[nm].pack(in_=row, side="left", padx=(0, 8))

    def bind_music(self, voicer, composer, geo_composer, loop_conductor, args,
                   harmonic, ear):
        """Link the live composers so the MUSIC strip drives them, and seed the
        widgets from the values the app launched with."""
        self._music = (voicer, composer, geo_composer, loop_conductor, args)
        self._harmonic = harmonic
        self._ear = ear
        self._m_music.set(bool(args.music))
        self._m_internal.set(bool(args.internal))
        self._m_ear.set(args.ear_device or EarSynth.WATER)
        self._m_ear_level.set(args.ear_volume)
        self._refresh_ears()
        if args.internal:
            self._apply_internal()
        self._m_dish.set(bool(args.dish_lead))
        self._scan_musical.set(bool(args.scan_musical))
        self._m_send.set(bool(args.midi))
        self._m_port.set(getattr(voicer, "port_name", None)
                         or HypergraphVoicer.VIRTUAL)
        self._m_chan.set(max(1, min(16, int(args.midi_channel))))
        self._m_auto.set(bool(args.auto))
        self._m_mode.set(args.midi_mode)
        self._m_just.set(bool(args.just))
        self._m_lscale.set(args.loop_scale)
        self._m_circle.set(args.geo_circle)
        self._m_harmony.set(args.harmony)
        self._m_tonic.set(args.midi_tonic)
        self._m_loct.set(args.loop_octaves)
        self._m_lvoices.set(args.loop_voices)
        self._m_bend.set(args.bend_range)
        self._m_bpm.set(args.bpm)
        self._m_resp.set(args.midi_responsiveness)
        self._m_sym.set(args.geo_symmetry_thresh)
        self._m_reg.set(args.midi_register)
        self._m_drift.set(args.harmony_drift)
        self._m_novel.set(args.harmony_novelty)
        self._m_keyg.set(args.harmony_key_gravity)
        self._m_tempo.set(args.harmony_tempo)
        self._m_emo.set(bool(args.emotion))
        self._m_emob.set(args.emotion_blend)
        self._m_emos.set(args.emotion_secs)
        self._m_motif.set(bool(args.motif))
        self._m_mdiv.set(args.motif_div)
        self._m_mvary.set(args.motif_vary)
        self._m_plast.set(args.plasticity)
        self._m_codex.set(args.codex)

    def _apply_music(self, *_):
        """Push the strip's values into the live composers. Runs on the GUI
        thread, same thread as the main loop, so mutation is safe."""
        if self._music is None:
            return
        voicer, composer, geo_composer, loop_conductor, args = self._music

        # MIDI destination — switching ports silences and reopens, so do it
        # before anything else pushes notes at the old one.
        want_port = self._m_port.get()
        if want_port and want_port != getattr(voicer, "port_name", None):
            self._music_panic()
            voicer.set_port(want_port)
            args.midi_port = voicer.port_name
            self._m_port.set(voicer.port_name)

        # MIDI channel for single-channel instruments. Re-channelling would
        # strand any note already sounding on the old channel, so panic first.
        new_ch = max(1, min(16, int(self._m_chan.get()))) - 1
        if new_ch != voicer.channel:
            self._music_panic()
            voicer.channel = new_ch
            voicer.h1_channel = (new_ch + 1) & 0x0F
            composer.channel = new_ch
            geo_composer.channel = new_ch
            args.midi_channel = new_ch + 1

        # Just intonation / MPE — changing it re-channels voices, so panic first.
        new_just = bool(self._m_just.get())
        if new_just != voicer.just:
            self._music_panic()
            voicer.just = new_just
        args.just = new_just
        voicer.bend_range = float(self._m_bend.get())

        args.auto = bool(self._m_auto.get())

        # Send on/off — silence immediately when turned off. Harmony keeps
        # deciding meanwhile, so turning Send back on must re-sound what it
        # holds: the port never heard those notes start.
        was_send = args.midi
        args.midi = bool(self._m_send.get())
        voicer.send = args.midi
        if was_send and not args.midi:
            composer.all_off()
            geo_composer.all_off()
            voicer.midi_all_off()       # the synth, if it is on, plays on
        elif args.midi and not was_send:
            # MIDI is off at launch, so no port is open until Send is first ticked.
            if voicer.out is None and HAVE_MIDI:
                voicer.enabled = True
                voicer._open(voicer.port_name)
            self._harmonic.all_off()
            loop_conductor.all_off()

        self._apply_internal()

        # Music on/off — whether the music decides anything at all.
        was_music = args.music
        args.music = bool(self._m_music.get())
        if was_music and not args.music:
            self._harmonic.all_off()
            self._music_panic()

        # Mode change — release the old mode's held notes before switching.
        new_mode = self._m_mode.get()
        if new_mode != args.midi_mode:
            self._music_panic()
            args.midi_mode = new_mode

        # Show only the controls relevant to this mode (cheap; guarded to only
        # re-lay-out when mode or Just/MPE actually changes).
        self._update_music_visibility(args.midi_mode, args.just)

        args.geo_circle = self._m_circle.get()
        args.harmony = self._m_harmony.get()
        args.loop_scale = self._m_lscale.get()
        tonic = int(self._m_tonic.get())
        bpm = max(1.0, float(self._m_bpm.get()))
        step = _beat_ms(bpm)      # every mode steps on the same master beat
        resp = float(self._m_resp.get())
        sym = float(self._m_sym.get())
        reg = int(self._m_reg.get())
        args.midi_tonic = tonic
        args.bpm = bpm
        args.midi_responsiveness = resp
        args.geo_symmetry_thresh = sym
        args.midi_register = reg
        args.loop_octaves = int(self._m_loct.get())
        args.loop_voices = int(self._m_lvoices.get())
        args.harmony_drift = float(self._m_drift.get())
        args.harmony_novelty = float(self._m_novel.get())
        args.harmony_key_gravity = float(self._m_keyg.get())
        args.harmony_tempo = float(self._m_tempo.get())
        args.emotion = bool(self._m_emo.get())
        args.emotion_blend = float(self._m_emob.get())
        args.emotion_secs = float(self._m_emos.get())
        args.motif = bool(self._m_motif.get())
        args.motif_div = float(self._m_mdiv.get())
        args.motif_vary = float(self._m_mvary.get())
        args.plasticity = float(self._m_plast.get())
        args.codex = float(self._m_codex.get())
        args.dish_lead = bool(self._m_dish.get())

        # Loop conductor
        loop_conductor.root = tonic
        loop_conductor.set_scale(args.loop_scale)
        loop_conductor.radius_octaves = args.loop_octaves
        loop_conductor.max_voices = args.loop_voices

        # Diatonic-grammar composer
        composer.mode = args.harmony
        composer.tonic = tonic
        composer.register_center = reg
        composer.step_ms = step
        composer.responsiveness = resp

        # Geometric composer (+ its pitch circle)
        geo_composer.circle.ordering = args.geo_circle
        geo_composer.circle.tonic_pc = tonic % 12
        geo_composer.tonic = tonic
        geo_composer.register_center = reg
        geo_composer.step_ms = step
        geo_composer.responsiveness = resp
        geo_composer.symmetry_thresh = sym

    def _apply_internal(self):
        """Follow the Internal switch and its output menu. A refusal unticks the
        box and says why, so a ticked box always means it really is playing."""
        voicer, _composer, _geo, loop_conductor, args = self._music
        want = bool(self._m_internal.get())
        if want:
            err = self._ear.open(self._m_ear.get())
            if err:
                print(f"[EarSynth] Not playing: {err}")
                self.set_midi_status(f"Internal: {err}")
                self._m_internal.set(False)
                want = False
            else:
                self._m_ear.set(self._ear.water_label() if self._ear.into_water
                                else self._ear.device_name)
        args.internal = want
        if want and voicer.synth is None:
            voicer.synth = self._ear
            # Notes already held were never heard by the synth: voice them again.
            self._harmonic.all_off()
            loop_conductor.all_off()
        elif not want and voicer.synth is not None:
            voicer.synth = None
            self._ear.all_off()

    def _music_panic(self):
        """All notes off across every layer, the synth included."""
        if self._music is None:
            return
        voicer, composer, geo_composer, loop_conductor, _args = self._music
        composer.all_off()
        geo_composer.all_off()
        loop_conductor.all_off()
        self._harmonic.all_off()
        voicer.all_off_now()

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
    def _release(self, ev):
        if self._drag:
            self._drag = False
            self.save_mask()
    def _scroll_win(self, ev): self._scroll(7 if ev.delta > 0 else -7)
    def _scroll(self, d):
        self.radius = max(10, self.radius + d)
        self.save_mask()

    def save_mask(self):
        """Remember where the dish is, as fractions of the preview."""
        save_prefs({"mask": {"cx": self.cx / self.pw, "cy": self.cy / self.ph,
                             "r": self.radius / self.pw}})

    @property
    def mask_params(self): return self.cx, self.cy, self.radius


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def _beat_ms(bpm):
    """The one conversion, in one place: master BPM -> milliseconds per beat.
    A beat is one melody note; a chord is `motif_div` beats."""
    return 60000.0 / max(float(bpm), 1.0)


def resolve_score_memory_paths(args):
    """Keep observations with different score units in separate default stores.

    Explicit paths remain caller-owned (including harness temporary paths).
    Legacy mode uses the original filenames; no existing memory is migrated
    or overwritten by a default geometry run.
    """
    mode = getattr(args, "score_mode", "auto")
    if mode == "auto":
        # Every strategy, Learn included, runs on the legacy score; geometry
        # is opt-in. On the real dish (10-23, 60/93/120 Hz) the geometry
        # score FELL as patterns formed: the lamp and meniscus texture
        # already scores ~2.4 on silent water and the waves break it up.
        # Learn reads its definition off this score, so the gate stopped
        # telling a formed pattern from a faint one.
        mode = "legacy"
    args.score_mode = mode
    defaults = {
        "map": "~/Downloads/cymagic_resonance_map.jsonl",
        "policy": "~/Downloads/cymagic_nudge_policy.npz",
        "amp_codex": "~/Downloads/cymagic_amp_codex.json",
        "dish_map": "~/Downloads/cymagic_dish_map.json",
        "body": "~/Downloads/cymagic_slime_body.json",
        "note_dials": "~/Downloads/cymagic_note_dials.json",
        "profile": "~/Downloads/cymagic_rig_profile.json",
        "locks": "locks.csv",
    }
    for attr, path in defaults.items():
        if getattr(args, attr, None) is not None:
            continue
        if mode == "geometry":
            stem, ext = os.path.splitext(path)
            path = f"{stem}_geometry_v1{ext}"
        setattr(args, attr, os.path.expanduser(path))


MORPH_SECONDS = 4.0  # how far back "change over seconds" compares the pattern


def run(args):
    resolve_score_memory_paths(args)
    cap = cv2.VideoCapture(args.cam, args.backend) if args.backend \
          else cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {args.cam}"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, first = cap.read()
    _until = time.time() + 2.0      # a camera can take a moment to send its first frame
    while not ret and time.time() < _until:
        time.sleep(0.1)
        ret, first = cap.read()
    if not ret:
        print(f"ERROR: {camera_label(args.cam, camera_names())} opened but sent no picture.\n"
              "  A virtual camera (OBS, Elgato) with nothing feeding it, or a capture card\n"
              "  with no HDMI signal, opens fine and then sends nothing. Pick another camera\n"
              "  in the start dialog, or wake the camera behind the capture card.")
        cap.release(); sys.exit(1)
    orig_h, orig_w = first.shape[:2]

    PW = 420; PH = max(32, int(orig_h * (420 / orig_w)))
    tda_size = args.tda_size
    tda_sc = tda_size / max(orig_w, orig_h)
    tda_w = max(16, int(orig_w * tda_sc))
    tda_h = max(16, int(orig_h * tda_sc))

    init_cx = PW // 2; init_cy = PH // 2; init_r = min(PW, PH) // 2 - 4
    # The mask from last time, if it was ever moved (drag=move, scroll=resize).
    _m = load_prefs().get("mask")
    if isinstance(_m, dict):
        try:
            init_cx = int(round(float(_m["cx"]) * PW))
            init_cy = int(round(float(_m["cy"]) * PH))
            init_r = max(10, int(round(float(_m["r"]) * PW)))
            print(f"  Mask      : remembered at ({init_cx}, {init_cy}) r={init_r} "
                  f"(drag=move, scroll=resize; saved as you go)")
        except Exception:
            pass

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
    print(f"  Strategy  : {'slime mold (body over amplitude)' if args.slime else 'nudge (learn, find and hold)' if args.nudge else 'nudge rules (find and hold)' if args.nudge_rules else 'peak-seek (sweep for best)' if args.peak_seek else 'first stable pattern'}")
    print(f"  Camera    : {args.cam}  ({orig_w}x{orig_h})")
    print(f"  TDA       : {tda_w}x{tda_h}")
    print(f"{'='*58}\n")

    display = Display(PW, PH, init_cx, init_cy, init_r,
                      init_freq=args.freq, on_freq_change=on_freq_change,
                      on_test_midi=lambda: voicer.test_chord())
    barcode_path = getattr(args, "barcode_log", None)
    worker = TDAWorker(sigma=args.sigma, min_persist=args.min_persistence,
                       barcode_path=barcode_path)
    print(f"  Barcodes  : {os.path.expanduser(barcode_path) if barcode_path else 'off'}")
    worker.start()

    scorer = StabilityScorer(window=max(8, int(args.score_window)),
                             score_mode=getattr(args, "score_mode", "legacy"))
    print(f"  Score     : {scorer.score_mode} (geometry and legacy logged per answer)")
    print(f"  Score win : {scorer.window} TDA updates per answer")
    if (args.nudge or args.nudge_rules or args.slime) and not HAVE_NUDGE:
        print("ERROR: --nudge needs nudge_controller.py in the repo root")
        sys.exit(1)
    if args.slime and not HAVE_SLIME:
        print("ERROR: --slime needs slime_mold.py in the repo root")
        sys.exit(1)
    if args.nudge or args.nudge_rules or args.slime:
        saved_memory = bool(getattr(args, "saved_memory", False))
        map_path = (args.map or os.path.expanduser(
            "~/Downloads/cymagic_resonance_map.jsonl")) if saved_memory else None
        if args.slime:
            body_path = args.body or os.path.expanduser(
                "~/Downloads/cymagic_slime_body.json")
            codex_path = args.amp_codex or os.path.expanduser(
                "~/Downloads/cymagic_amp_codex.json")
            controller = SlimeMoldNudger(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path),
                body_path=body_path, prefs_path=PREFS_PATH, codex=Codex(codex_path))
            print(f"  Slime     : body over amplitude, kept in {body_path}")
            print(f"  Codex     : one number per frequency, in {codex_path}")
        elif args.nudge:
            policy_path = args.policy or os.path.expanduser(
                "~/Downloads/cymagic_nudge_policy.npz")
            codex_path = args.amp_codex or os.path.expanduser(
                "~/Downloads/cymagic_amp_codex.json")
            dish_map_path = args.dish_map or os.path.expanduser(
                "~/Downloads/cymagic_dish_map.json")
            note_dials_path = args.note_dials or os.path.expanduser(
                "~/Downloads/cymagic_note_dials.json")
            if not saved_memory:
                policy_path = codex_path = dish_map_path = note_dials_path = None
            controller = NeuralNudger(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path),
                policy_path=policy_path, prefs_path=PREFS_PATH,
                codex=Codex(codex_path), dish_map_path=dish_map_path,
                note_dials_path=note_dials_path, live_only=not saved_memory)
            if saved_memory:
                print(f"  Dish map  : food per amplitude, per frequency, in {dish_map_path}")
                print(f"  Dial      : a note's effect on the held wave, per (carrier, note), in "
                      f"{note_dials_path}")
                print(f"  Codex     : one number per frequency, in {codex_path}")
                print(f"  Network   : learning in the background, weights in {policy_path}")
            if args.lattice:
                controller.USE_LATTICE = True
                print("  Lattice   : experimental cripser tube network on (--lattice); logged only")
        else:
            controller = NudgeController(
                freq=args.freq, amp_min=args.amp_min, amp_max=args.amp_max,
                amp_lock_min=args.amp_lock_min, memory=ResonanceMap(map_path))
            print(f"  Nudge     : hand rules, no learning")
        print(f"  Memory    : every settled answer appends to {map_path}" if saved_memory else
              "  Memory    : off - this run's physical results only; saved files not read or written")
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
    # Open for monitoring only. Find Resonance explicitly starts the drive.
    if not getattr(args, "autostart", False):
        controller.abort()

    def retune(new_freq):
        """Point the controller at a new frequency. The nudger keeps its
        memory across frequencies; the ramp just restarts."""
        secondary = getattr(controller, "second_tone", None)
        if secondary is not None and secondary.active:
            secondary.cancel("carrier retuned")
        if hasattr(controller, "set_freq"):
            controller.set_freq(new_freq)
        else:
            controller.reset()

    def settled():
        """The ramp is done when it locks; the nudger never locks, but it
        reports when it is sitting on the peak -- same meaning for every
        consumer here (scan hop, bit tuner, explorer, lock record, music)."""
        if getattr(controller, "aborted", False):
            return False                # Stop is not a lock
        if not getattr(controller, "dial_done", True):
            return False                # a dial in progress: not there yet
        return controller.found or getattr(controller, "on_peak", False)

    # Optional amp/H1/score curve log — inspect after a run to see where the
    # pattern actually is (freq,amp,H1,baseline_H1,score,phase per line)
    amp_log = None
    if args.log_curve:
        amp_log = open(args.log_curve, "w")
        amp_log.write("freq,amp,H1,baseline_H1,score,phase\n")
        print(f"  Logging amp/H1 curve to {args.log_curve}")

    # Frame recorder — off unless --record. Writes the same 96x96 crop the
    # topology is computed from, so a model trained on it sees what the
    # finder saw.
    # Untrained detector. Random weights, nothing learned, no labels. Reads
    # the regime off the SHAPE of its state trajectory: flat water is a fixed
    # point, a standing wave a closed orbit, chaos a wandering one.
    # When the learner drives, the hypergraph layer comes off: no geoCanvas
    # pass on every frame, no MIDI voicing, no reservoir, no neural strip.
    # The loop is camera -> TDA -> score -> learner -> drive, and nothing else
    # is modulating the carrier or eating the CPU the audio callback needs.
    lean = bool(args.nudge or args.slime)
    if lean:
        # The hypergraph DRAWING and everything that would steer the drive
        # stay off (oscillators' amplitude modulation, the dish conductor's
        # retuning); the cripser topology runs as the learner's sensor, and
        # the music reads that same topology. Send is the checkbox.
        print("  Lean      : hypergraph drawing OFF — the learner drives; the "
              "reservoir detector and the cripser topology stay on as its "
              "teacher; MIDI voicing follows the Send checkbox and never "
              "touches the drive")
    rnet = ResonanceReservoir() if args.reservoir else None
    _rnet_print = 0.0
    # The learner's motion reading. Recent dish crops (blurred to cell
    # scale, normalised) for the lag search; the window is sized per
    # frequency from the beat between the drive (and its f/2 subharmonic)
    # and the MEASURED frame rate -- adaptive aliasing.
    _crop_hist = collections.deque(maxlen=41)
    _morph_hist = collections.deque(maxlen=200)  # (time, blurred crop, mean, contrast, drive)
    live_morph = None
    _fps_est = [30.0]
    _alias_freq = [None]
    _dish_flow = DishFlow()   # the flow check's eyes, on the same crop
    _flow_reader = None       # the Masked panel's Flow view (and the [DIV] readings)
    _div_reading = DivergenceReading(160) if HAVE_FLOW_VIEW else None

    def _alias_window(freq, fps):
        """Frames needed for a stable wave at `freq` (or freq/2, the Faraday
        subharmonic) to return to the same phase at `fps`, plus slack."""
        lags = []
        for f in (float(freq), 0.5 * float(freq)):
            beat = abs(f - round(f / fps) * fps)
            lags.append(1 if beat < 0.3 else fps / beat)
        need = int(math.ceil(max(lags))) + 2
        # The loop samples the camera irregularly (it runs at 9-18 fps
        # against a 60 fps camera), so a frame's phase in the wave's cycle
        # is luck: the search needs enough earlier frames that one of them
        # caught the same phase. A dozen was too few: on 12-13 at 42 Hz a
        # perfectly still full pattern read 9-18% "motion" and was lowered
        # until it died. In cymatic_sim (still pattern, 60 fps camera, loop
        # 7-12 fps) 13 frames read over 8% on 9-24% of answers, 40 frames
        # on 0-1%; a pattern turning 3 deg/s still read over 8% on 86%.
        return max(41, min(61, need)), lags
    if rnet is not None:
        print(f"  Reservoir : untrained detector on "
              f"({rnet.n} units, seed frozen)")

    recorder = None
    if args.record:
        recorder = FrameRecorder(args.record)
        _resume = f" (resuming at frame {recorder.n})" if recorder.n else ""
        print(f"  Recording : {args.record}{_resume}")

    hg_mem = HypergraphMemory(lock_file=args.locks)
    display._memory = hg_mem   # so the Save Locks button can dump them
    print(f"  Locks     : auto-appending to {hg_mem.lock_file}")
    # The learned physics of the dish (freq -> resonant amp/score), persisted.
    profile_path = args.profile or os.path.expanduser("~/Downloads/cymagic_rig_profile.json")
    profile = RigProfile(profile_path, band=(args.explore_lo, args.explore_hi))
    if hasattr(controller, "prior") and not getattr(controller, "live_only", False):
        # The learner starts a new frequency from what the profile knows
        controller.prior = lambda f: (profile.predict_amp(f), profile.confidence(f))
    explorer = ResonanceExplorer(profile, dwell_secs=args.explore_dwell)
    explorer.seed_freq(args.freq)
    tracked_h0 = []          # geoCanvas temporal node trackers
    tracked_h1 = []
    geo_state = GeoFlowState()
    barcode_smooth = BarcodeSmooth()
    organisation = OrganisationObserver()
    relations = relational_motion.Background(archive_root=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "relations"),
        train_between_runs=True)
    # The physics of the dish (faraday.py): which waves belong at this
    # frequency, and how much of the wave energy the Faraday pattern carries.
    # Its scale is the dish's size, and so is every reading below's: the
    # size the pattern measured last time (DishGeometry, saved as
    # "dish_mm"), replaced as soon as this session's pattern has measured it
    # at two frequencies. 40 mm only on a first run.
    dish_mm0 = float(getattr(args, "dish_mm", None) or load_prefs().get("dish_mm") or 40.0)
    # Live, like the modes: saving faraday.py moves this onto the new code
    # without a restart, keeping the silent dish and what it has learned.
    pat_lines = PatternLines()
    evenness = Symmetry()                       # how much of a mandala it is (symmetry.py)
    physics = live.Live(lambda: FaradayReader(dish_mm=dish_mm0,
                                              depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The mode analysis (modes.py): which solutions of the wave equation the
    # dish allows at this frequency (Bessel modes whose wavenumber sits at the
    # Faraday wavenumber), and which of them the picture carries the
    # signature of. Analysis only: nothing is predicted and nothing steers.
    # (wave_pnn.py and witness.py, the prediction models tried on 2026-11-13,
    # are not run: Jeff wanted the cymatic analysed, not forecast.)
    # Live: saving modes.py moves this onto the new code without a restart.
    mode_view = live.Live(lambda: modes.ModeAnalyzer(
        dish_mm=dish_mm0,
        depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The dish's own kinds of pattern (kinds.py): looks clustered on where
    # their energy sits (ring of the dish x times around), turned or not,
    # strong or weak; another kind is anything farther than the water's own
    # look-to-look spread at one drive. Watch-only, live like the modes.
    kinds_view = live.Live(lambda: kinds.Kinds(mode_view))
    _kinds_n = 0
    # The Knots panel (phase_view.py): the last few seconds of pictures at one
    # drive go round a loop, the water's cycle; each spot of the dish is
    # coloured by when in that cycle it lights up. Watch-only, live like the kinds.
    cycle_view = live.Live(lambda: phase_view.PhaseView())
    # Analysis by synthesis (synthesis.py): the surface written as a sum of
    # the dish's modes, checked by how much of the picture that formula
    # rebuilds against the same modes at the wrong size, by an analyzer that
    # tunes its own constants (the water's size and centre in the mask) on
    # the live water and keeps a change only when fresh looks prove it. On
    # its own thread; unsupervised; it steers nothing.
    analysis = synthesis.Background(synthesis.Synthesis(
        dish_mm=dish_mm0,
        depth_mm=float(getattr(args, "depth_mm", None) or 5.0)))
    # The vision (live_fit.py): the water's equation fitted to every picture.
    # The lamp is measured from the silent dish; the water, written as the
    # dish's own shapes at half the drive, is nudged until its redraw (the
    # lamp's light moved by the water's slope) matches the camera; each
    # picture starts from the last one's answer. Full camera resolution; its
    # own thread; steers nothing. Live: saving live_fit.py updates it.
    # (surface.py, reading the floor through the water, is no longer run:
    # the floor's loose flecks move with the water.)
    vision = live.Threaded(live.Live(lambda: live_fit.LiveFit(
        dish_mm=dish_mm0, depth_mm=float(getattr(args, "depth_mm", None) or 5.0))), name="cymatic-vision")
    web_crop = None
    vis_n1 = None            # raw cripser H1 count — the detection signal

    driver = SineDriver(freq=args.freq, amp=(args.amp_min if getattr(args, "autostart", False) else 0.0),
                        device=args.audio_device,
                        blocksize=args.audio_block)
    driver.start()
    display._driver = driver   # so the Stop button can silence instantly
    # The dish's size, read off the pattern: frequency -> wavelength (mm),
    # the cells' spacing -> wavelength (px), the mask -> radius (px).
    geometry = DishGeometry(
        os.path.expanduser(args.geometry_log) if args.geometry_log else None,
        # A new key: "geometry_scale" (1.35) was set against the readout
        # before 11-30, which read the lamp's glare and halved its own
        # answers; on the measuring that replaced it, that factor is wrong.
        cal=load_prefs().get("dish_scale"),
        save_cal=lambda c: save_prefs({"dish_scale": float(c)}),
        sigma_px=args.sigma, depth_mm=args.depth_mm)
    display._geometry = geometry
    _geom_seen = None             # the learner's answer count at the last geometry row
    _audio_seen = {"underruns": 0, "jumps": 0, "clips": 0}
    _audio_n = 0
    if lean:
        # The hypergraph panel stays put but says why it is idle.
        _ph = Image.new("RGB", (PW, PW), (18, 18, 30))
        _d = ImageDraw.Draw(_ph)
        _d.text((16, PW // 2 - 18), "hypergraph off", fill=(90, 100, 140),
                font=_hg_font(14))
        _d.text((16, PW // 2 + 4), "the learner is driving the dish",
                fill=(70, 78, 110), font=_hg_font(11))
        display.show_hypergraph(_ph)

    # Hypergraph -> MIDI. The voicer owns the virtual port. Mapping modes:
    #   loops — the β₁ cells (circles) conduct: each holds a sustained voice
    #   geo   — the inscribed shape on the pitch circle is the chord
    #   chord — diatonic-grammar composer
    #   node  — raw: one sustained note per tracked hypergraph node
    voicer = HypergraphVoicer(
        enabled=args.midi, port_name=args.midi_port,
        scale=args.midi_scale, root=args.midi_root, octaves=args.midi_octaves,
        channel=max(0, args.midi_channel - 1), max_voices=args.midi_max_voices)
    voicer.just = bool(args.just)
    voicer.bend_range = float(args.bend_range)
    voicer.send = bool(args.midi)
    # Diagnostic files are opt-in; normal operation writes no note stream.
    if args.midi_log:
        voicer.start_log(os.path.expanduser(args.midi_log))
    loop_conductor = LoopConductor(
        voicer, root=args.midi_tonic, scale=args.loop_scale,
        radius_octaves=args.loop_octaves, max_voices=args.loop_voices)
    # Neural harmonic voicer: keeps developing even when the pattern is still.
    harmonic = HarmonicVoicer(
        voicer, root=args.midi_tonic, mode=args.harmony,
        octaves=args.loop_octaves, max_voices=args.loop_voices,
        drift=args.harmony_drift, novelty=args.harmony_novelty,
        key_gravity=args.harmony_key_gravity, bpm=args.bpm,
        tempo_sense=args.harmony_tempo,
        motif=args.motif, motif_len=args.motif_len, motif_div=args.motif_div,
        motif_vary=args.motif_vary, motif_recall=args.motif_recall)
    harmonic.emotion.enabled = bool(args.emotion)
    harmonic.emotion.blend = float(args.emotion_blend)
    harmonic.emotion.section_secs = float(args.emotion_secs)
    harmonic.net.plasticity = float(np.clip(args.plasticity, 0.0, 1.0))
    harmonic.codex_amt = float(np.clip(args.codex, 0.0, 1.0))
    harmonic.codex = MorphCodex(
        args.codex_file
        or os.path.expanduser("~/Downloads/cymagic_morph_codex.json"))
    harmonic.codex.load()
    # The dish's own scale, read off the resonances this rig has already
    # measured. Needs a profile with at least two real standing waves in it —
    # run the finder (or Auto Scan) first on a new dish.
    dish_scale = DishScale().load_profile(profile_path)
    if getattr(args, "saved_memory", False):
        dish_scale.load_dish_map(args.dish_map or "~/Downloads/cymagic_dish_map.json")
    # The search lattice. Anchored to the dish's strongest measured mode unless
    # a tonic is given, so the scale is built on a frequency this water already
    # resonates at rather than on an arbitrary concert pitch.
    music_grid = (MusicalGrid(args.scan_tonic) if args.scan_tonic > 0
                  else MusicalGrid.from_scale(dish_scale))
    if args.scan_musical:
        profile.grid = music_grid
        _lo, _hi = args.explore_lo, args.explore_hi
        print(f"[Grid] musical search on, tonic {music_grid.tonic:.1f}Hz — "
              f"{len(music_grid.targets(_lo, _hi))} targets in "
              f"{_lo:.0f}–{_hi:.0f}Hz")
    dish_conductor = DishConductor(driver, dish_scale,
                                   settle_s=args.dish_settle,
                                   voices=args.dish_voices)
    dish_conductor.enabled = bool(args.dish_lead) and dish_scale.ready and not lean
    # Water leads with the learner driving: the harmony asks, the dial tunes.
    harmony_ask = HarmonyAsk(dish_scale)
    lead_since = None             # when the current carrier was chosen (its dwell)
    music_leads = False
    lead_rng = np.random.default_rng(23)
    _lead_warned = [False]
    if args.dish_lead and not dish_scale.ready:
        print("[DishScale] not enough measured modes to compose with — "
              "run the finder or Auto Scan first, then re-enable Water leads.")
    # The other modes step on the same master beat, so BPM means one thing
    # everywhere: the rate of the events you actually hear.
    step_ms = _beat_ms(args.bpm)
    composer = HypergraphComposer(
        voicer, channel=max(0, args.midi_channel - 1),
        mode=args.harmony, tonic=args.midi_tonic,
        register_center=args.midi_register, step_ms=step_ms,
        responsiveness=args.midi_responsiveness)
    geo_composer = GeometricComposer(
        voicer, channel=max(0, args.midi_channel - 1),
        ordering=args.geo_circle, tonic=args.midi_tonic,
        register_center=args.midi_register, step_ms=step_ms,
        symmetry_thresh=args.geo_symmetry_thresh,
        responsiveness=args.midi_responsiveness, comma=args.geo_comma)
    # Physical coupled-oscillator loop. The drive stays the SINGLE steady carrier
    # (the resonance sine below); the field only produces the message-passing
    # music and modulates the carrier's amplitude — no separate audio driver.
    osc_field = OscillatorField(
        voicer, coupling=args.osc_coupling,
        music_transpose=args.osc_transpose, max_osc=args.loop_voices)
    # Wire the live MUSIC control strip to the composers.
    # Same block as the drive, and for the same reason: this thread waits its
    # turn behind the camera and topology work. At 512 frames (12 ms) it missed
    # 3% of its deadlines in the lead harness, heard as broken-up sound; at
    # 4096 (93 ms) it missed none, and music does not need lower latency.
    ear = EarSynth(driver=driver, volume=args.ear_volume, blocksize=args.audio_block)
    music_levels, music_levels_on, music_dialing = {}, None, False
    second = SecondTone(driver.set_note,
                        log_path=(os.path.expanduser(args.second_tone_log)
                                  if args.second_tone_log else None))
    controller.second_tone = second
    # The learner, live (live.py): saving nudge_controller.py or
    # second_tone.py moves the running learner (the controller and everything
    # it holds: dish map, codex, memory, dials, the second tone) onto the new
    # code within a second, keeping all it has learned. If the new code
    # raises, the learner is put back to the version before it and the call
    # runs again there. Nothing is different until a file is saved.
    learner_live = live.LiveGraph(
        [controller, second],
        [m for m in ("nudge_controller", "second_tone", "slime_mold")
         if getattr(sys.modules.get(m), "__file__", None)])
    display.bind_music(voicer, composer, geo_composer, loop_conductor, args,
                       harmonic, ear)
    if args.midi and voicer.enabled:
        if args.midi_mode == "loops":
            extra = (f"  scale={args.loop_scale}  root={args.midi_tonic}  "
                     f"octaves={args.loop_octaves}  voices={args.loop_voices}")
        elif args.midi_mode == "geo":
            extra = (f"  circle={args.geo_circle}  tonic={args.midi_tonic}  "
                     f"{args.bpm:.0f}bpm"
                     + ("  +comma" if args.geo_comma else ""))
        elif args.midi_mode == "chord":
            extra = (f"  harmony={args.harmony}  tonic={args.midi_tonic}  "
                     f"{args.bpm:.0f}bpm")
        else:
            extra = f"  scale={args.midi_scale}  root={args.midi_root}"
        extra += "  [Just/MPE]" if args.just else "  [1-ch]"
        print(f"[MIDI] mode={args.midi_mode}{extra}")

    CHART_DT = 1.0
    t_chart = -CHART_DT
    HG_DT = 0.5
    t_hg = -HG_DT
    # The learner's panel redraws up to this often, but only in time the frame
    # has spare: drawn on every frame it took the camera loop from 18 fps to 14
    # and slowed the topology too, which is the opposite of watching more
    # closely. HG_DT is its floor. The charts above are matplotlib and stay
    # slow: every thread here shares the GIL with the audio, and starving that
    # is a pop in the coil.
    PANEL_DT = 1.0 / max(args.panel_fps, 0.1)
    t_panel = -PANEL_DT
    panel_cost, frame_spare = 0.0, 0.0
    frame_rate, topo_rate, panel_rate, bars_rate = RateMeter(), RateMeter(), RateMeter(), RateMeter()
    panel_img, panel_st = None, None
    t_web = 0.0
    features_now, features_silent = None, None    # the learner's second opinion on "is there a pattern"
    neural_blank = False
    live_motion = None
    live_contrast = None     # the dish crop's contrast (blurred), for the threshold sweep
    sweep = None             # a ThresholdSweep while the Sweep switch is on
    live_rec, live_rec_t = None, 0.0   # the Record dish switch's FrameRecorder
    # Redraw every frame: measured at ~4ms, and the scrolling state history
    # needs a steady cadence to read as motion rather than jumps.
    NEURAL_DT = 1.0 / 30.0
    t_neural = -NEURAL_DT
    lock_recorded = False
    # ── Bit tuner setup. Candidates come from the frequencies this rig has
    # already been shown to lock, because A/B-ing a frequency that never forms
    # a standing wave measures nothing but noise.
    tuner = None
    if getattr(args, "bit_tune", False):
        if not HAVE_BIT_TUNER:
            print("[!] --bit-tune requested but bit_tuner.py is missing.")
        else:
            if args.bit_freqs.strip():
                cand_f = [float(x) for x in args.bit_freqs.split(",") if x.strip()]
            else:
                # locks.csv first: it is the file that actually exists after a
                # sweep. The RigProfile JSON is written only by --auto.
                cand_f = read_lock_candidates(args.locks, n=args.bit_n)
                if not cand_f and profile._pts():
                    cand_f = [r[0] for r in sorted(profile._pts(),
                                                   key=lambda r: -r[2])[:args.bit_n]]
            if len(cand_f) < 2:
                print("[!] --bit-tune needs at least 2 candidates. Give them "
                      "with --bit-freqs, or sweep first to fill locks.csv.")
            else:
                tuner = bit_tuner.BitTuner(cand_f, visits=args.bit_visits,
                                           dwell_secs=args.bit_dwell,
                                           settle_secs=args.bit_settle)
                done, total = tuner.progress()
                print(f"\n  >>> BIT TUNE: {len(tuner.cands)} candidates x "
                      f"{args.bit_visits} visits = {total} dwells, "
                      f"~{total * (args.bit_dwell + args.bit_settle) / 60:.0f} min "
                      f"plus lock time <<<")
                print(f"      candidates: "
                      f"{', '.join(f'{c.freq:.0f}Hz' for c in tuner.cands)}\n")
                args.freq = tuner.target()

    # ── Hello world: the register test. Owns the driver outright -- it sets
    # partials directly at calibrated amplitudes, so the amplitude ramp must
    # not run, exactly as for the dish conductor.
    word_tuner = None
    if getattr(args, "hello", False):
        if not HAVE_BIT_TUNER:
            print("[!] --hello requested but dish_word.py is missing.")
        else:
            hm = []
            if args.hello_modes.strip():
                for tok in args.hello_modes.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    if ":" in tok:
                        f, a = tok.split(":", 1)
                        hm.append((float(f), float(a)))
                    else:
                        hm.append((float(tok), None))
                # Fill missing amplitudes from the lock table -- driving a mode
                # at the wrong level forms no pattern, so a bare frequency is
                # only usable if the rig has already calibrated it.
                known = dict(read_lock_candidates(args.locks, n=99, detail=True))
                filled = []
                for f, a in hm:
                    if a is None:
                        near = min(known, key=lambda k: abs(k - f)) if known else None
                        a = known[near] if near is not None and abs(near - f) <= 2.0 else None
                    if a is None:
                        print(f"[!] no calibrated amplitude for {f:.1f}Hz -- "
                              f"give it as {f:.0f}:0.20 or lock it first.")
                    else:
                        filled.append((f, a))
                hm = filled
            else:
                # Spread the modes wide: adjacent modes beat, and a chord of
                # beating modes measures the beat, not the word.
                hm = read_lock_candidates(args.locks, n=args.hello_n,
                                          min_spread=1.25, detail=True)
            if len(hm) < 2:
                print("[!] --hello needs at least 2 calibrated modes. Give them "
                      "with --hello-modes, or sweep first to fill locks.csv.")
            else:
                hm = hm[:args.hello_n]
                word_tuner = dish_word.WordTuner(
                    hm, visits=args.hello_visits, dwell_secs=args.hello_dwell,
                    settle_secs=args.hello_settle)
                _d, _tot = word_tuner.progress()
                print(f"\n  >>> HELLO WORLD: {len(hm)} modes -> "
                      f"{2 ** len(hm)} states x {args.hello_visits} visits "
                      f"= {_tot} dwells, "
                      f"~{_tot * (args.hello_dwell + args.hello_settle) / 60:.0f} min <<<")
                for f, a in hm:
                    print(f"      mode {f:6.1f}Hz  amp {a:.3f}")
                print()

    # ── Pulse probe. Owns the driver: it sets amplitude every frame from its
    # own clock, so no amplitude search may run alongside it.
    pulse = None
    if getattr(args, "pulse", False):
        if not HAVE_BIT_TUNER:
            print("[!] --pulse requested but dish_time.py is missing.")
        else:
            pm = None
            if args.pulse_mode.strip():
                tok = args.pulse_mode.strip()
                if ":" in tok:
                    f, a = tok.split(":", 1); pm = (float(f), float(a))
                else:
                    f = float(tok)
                    known = dict(read_lock_candidates(args.locks, n=99, detail=True))
                    near = min(known, key=lambda k: abs(k - f)) if known else None
                    if near is not None and abs(near - f) <= 2.0:
                        pm = (f, known[near])
                    else:
                        print(f"[!] no calibrated amplitude near {f:.1f}Hz -- "
                              f"give it as {f:.0f}:0.20")
            else:
                top = read_lock_candidates(args.locks, n=1, detail=True)
                pm = top[0] if top else None
            if pm is None:
                print("[!] --pulse needs a calibrated mode. Give --pulse-mode "
                      "FREQ:AMP, or sweep first to fill locks.csv.")
            else:
                # Two hard floors on the step, and going under either makes the
                # measurement meaningless rather than merely noisy.
                blk = args.audio_block / 44100.0
                if args.pulse_step < blk * 5:
                    print(f"[!] --pulse-step {args.pulse_step*1000:.0f}ms is "
                          f"close to the audio block ({blk*1000:.0f}ms). The "
                          f"driver glides amplitude across one block, so the "
                          f"pulse edge would smear over a large part of the "
                          f"step. Use >= {blk*5*1000:.0f}ms.")
                if args.pulse_step < 0.1:
                    print(f"[!] --pulse-step {args.pulse_step*1000:.0f}ms is "
                          f"near the camera frame time (~33ms); you will get "
                          f"very few frames per step.")
                pulse = dish_time.PulseProbe(
                    pm, n_steps=args.pulse_steps, step_secs=args.pulse_step,
                    repeats=args.pulse_repeats, duty=args.pulse_duty,
                    rich=args.pulse_rich)
                _tot = pulse.train.total_steps
                print(f"\n  >>> PULSE PROBE: {pm[0]:.1f}Hz @ amp {pm[1]:.3f}, "
                      f"{args.pulse_steps} steps x {args.pulse_repeats} passes "
                      f"= {_tot} steps, "
                      f"{_tot * args.pulse_step / 60:.1f} min <<<")
                print(f"      readout: {len(pulse.channels)} features "
                      f"-> memory capacity ceiling {len(pulse.channels)} steps\n")
                driver.set_freq(pm[0])
                pulse.start()

    last_pers_id = None
    controller_freq = args.freq   # the freq the controller is currently searching
    scan_hold_until = 0.0         # let a lock sit visible before the next hop
    scan_next = None              # next frequency in the sequential sweep
    scan_started = None           # when the learner's current stop began
    scan_status_at = 0.0          # last time the scan status label was refreshed
    sound_chord_on = False        # this loop put a sound chord's partials on

    # The remote control (rig_control.py): programs on this Mac can ask what
    # the finder is doing and press its buttons (find at a frequency, stop,
    # snapshot, quit); the commands are carried out here, between frames.
    # Only one finder can have the port. A second one says so, leaves the website
    # to the first, and takes over when that one closes.
    control = None
    _control_try = time.perf_counter()
    if getattr(args, "control_port", 0):
        try:
            control = rig_control.ControlServer(args.control_port)
            print(f"  Control   : 127.0.0.1:{control.port} (programs on this Mac; token in "
                  f"{rig_control.CONTROL_FILE})")
        except OSError as e:
            print(f"  Control   : off ({e}). Another finder is probably open: the website stays "
                  f"with that one, and this one takes over when it closes.")
    display._web_mine = control is not None
    _control_t = -1.0
    _snapshot_wanted = None
    _live_frame_t = 0.0          # when the website's live picture was last handed over
    _sweep_wanted = None          # a remote sweep waiting for its frequency to take effect
    _sweep_low = None             # and how far down it eases, whatever the pattern does
    _sweep_start = None           # where a remote sweep starts (None: the sweep's own start)

    def _control_state():
        L = vision.latest or {}
        est = geometry.estimate()
        lock = getattr(controller, "_fixed_lock", None) or {}
        tb = getattr(controller, "_tally_by", None) or {}
        teach = getattr(controller, "_last_teacher", None)
        return {
            "time": time.time(), "freq": float(driver.freq), "amp": float(driver.amp),
            "fractal": (HAVE_STANDING_TONE and hasattr(rig_control, "decode_wave")
                        and not dish_conductor.enabled and word_tuner is None and pulse is None),
            "fractal_active": bool(display.sound_wave and display.sound_wave.get("remote")),
            # where the dish sits in the full camera picture (x, y, radius in camera pixels,
            # and the picture's size), so dish_live.py can crop its own camera reads
            "view": [display.mask_params[0] * orig_w / PW, display.mask_params[1] * orig_h / PH,
                     display.mask_params[2] * min(orig_w / PW, orig_h / PH), orig_w, orig_h],
            "amp_max": float(args.amp_max), "phase": str(getattr(controller, "_phase", "")),
            "locked": bool(lock.get("locked")), "lock_amp": lock.get("amp"),
            "found": bool(getattr(controller, "found", False)),
            "definition": (None if teach is None else float(teach[0])),
            "stillness": (None if teach is None else float(teach[1])),
            "motion": getattr(controller, "_last_motion_x", None),
            "symmetry": getattr(controller, "even", None),
            "faraday": (physics.latest or {}).get("definition"),
            "bands_mm": (physics.latest or {}).get("peak_mm"),
            "dish_mm": physics.dish_mm,
            "dish_measured_mm": (None if est is None else 2.0 * est["r_mm"]),
            "dish_freqs": (None if est is None else len(est["freqs"])),
            "vision": {"status": vision.status(), "locked": L.get("locked"),
                       "match": L.get("match"), "flat": L.get("flat"),
                       "equation": L.get("equation"),
                       "shapes": [(m, nn, round(A * 1000, 1), round(a, 1), round(sh, 3))
                                  for m, nn, A, a, _k, sh in (L.get("held") or [])[:4]],
                       "error": vision.broken is not None},
            "relations": relations.latest,
            "tally": {str(k): dict(v) for k, v in tb.items()},
            "tally_text": (controller.tally_text() if hasattr(controller, "tally_text") else None),
            "answers": len(getattr(controller, "results", []) or []),
            "sweep": (sweep.summary_dict() if sweep is not None and hasattr(sweep, "summary_dict")
                      else ({"phase": "WAITING", "freq": _sweep_wanted} if _sweep_wanted else None)),
        }

    try:
        _prev_frame_t = time.perf_counter()
        _health_t, _health_n = _prev_frame_t, 0     # the [HEALTH] line's clock and frame count
        while display.tick():
            t0 = time.perf_counter()
            dt_frame = t0 - _prev_frame_t
            _prev_frame_t = t0
            learner_live.check()      # a saved learner file takes over here
            if control is None and getattr(args, "control_port", 0) and t0 - _control_try >= 3.0:
                _control_try = t0
                try:
                    control = rig_control.ControlServer(args.control_port)
                    display._web_mine = True
                    print(f"  [CONTROL] the other finder has closed: this one has the website now "
                          f"(127.0.0.1:{control.port})")
                except OSError:
                    pass
            if control is not None:
                for _cmd in control.pending():
                    print(f"  [CONTROL] {_cmd['cmd']}" + (f" {_cmd['hz']:g} Hz" if _cmd["cmd"] == "find" else ""))
                    if _cmd["cmd"] in ("find", "fractal"):
                        display._remote_find(_cmd)
                    elif _cmd["cmd"] == "stop":
                        state["freq_changed"] = False
                        display._on_stop()
                    elif _cmd["cmd"] == "snapshot":
                        _snapshot_wanted = _cmd["id"]
                    elif _cmd["cmd"] == "quit":
                        display._alive = False         # the loop ends after this frame
                    elif _cmd["cmd"] == "sweep":
                        if abs(float(driver.freq) - _cmd["hz"]) >= 0.05:
                            display.set_freq_display(_cmd["hz"])
                            display._on_find(True)
                        _sweep_wanted = _cmd["hz"]
                        _sweep_start, _sweep_low = _cmd.get("start"), _cmd.get("low")
                    elif _cmd["cmd"] == "sweep_off":
                        _sweep_wanted = None
                        display.sweep_on.set(False)
                if _sweep_wanted is not None and abs(float(state["freq"]) - _sweep_wanted) < 0.05 \
                        and not state.get("freq_changed"):
                    display.sweep_on.set(True)
                    _sweep_wanted = None
                if t0 - _control_t >= 0.5:
                    _control_t = t0
                    try:
                        control.publish(_control_state())
                    except Exception as _e:
                        control.publish({"time": time.time(), "error": repr(_e)})
            # Every 30 s, one line for the log: is the loop keeping up, has the
            # audio dropped out, and where the drive and the learner are. (The
            # audio counters are read, not reset: the [AUDIO] check owns that.)
            _health_n += 1
            if t0 - _health_t >= 30.0:
                print(f"  [HEALTH] {time.strftime('%H:%M:%S')}  loop {_health_n / (t0 - _health_t):.1f} fps  "
                      f"audio underruns {getattr(driver, 'glitches', '-')} "
                      f"discontinuities {getattr(driver, 'jumps', '-')} clipped {getattr(driver, 'clips', '-')}  "
                      f"drive {float(driver.freq):.1f} Hz amp {float(driver.amp):.4f}  "
                      f"learner {getattr(controller, '_phase', '-')}")
                _health_t, _health_n = t0, 0

            # The `musical` checkbox is read EVERY frame, not inside the Auto
            # Scan hop. There are two searches — Auto Scan and Auto-learn — and
            # only Auto Scan runs that hop, so syncing there left Auto-learn
            # with no grid attached and the checkbox visibly doing nothing.
            args.scan_musical = display.scan_musical
            profile.grid = music_grid if args.scan_musical else None

            # ── Pulse probe: the clock runs free. There is nothing to settle
            # to -- the transient IS the measurement -- so every frame is filed
            # against whichever step it landed in.
            if pulse is not None and not pulse.finished:
                pulse.tick()
                # The transient is the measurement here, so the step must be
                # a step: no slew limit on the pulse probe's edges.
                driver.set_amp(pulse.drive_amp(), slew=float("inf"))
                if pulse.finished:
                    driver.set_amp(0.0)
                    print("\n  >>> PULSE PROBE COMPLETE <<<\n")
                    print(dish_time.format_report(pulse, max_lag=args.pulse_lag))

            # ── Hello world: drive the current word as a chord, sample it,
            # move to the next. No amplitude search happens -- every mode is
            # already calibrated, and re-searching would change the very
            # amplitudes whose superposition is being measured.
            if word_tuner is not None and not word_tuner.finished \
                    and pulse is None:
                if word_tuner.phase == word_tuner.SEEK:
                    parts = word_tuner.target_partials()
                    driver.set_partials(parts)
                    word_tuner.begin()
                    _d, _tot = word_tuner.progress()
                    cur = word_tuner.current
                    print(f"  [hello] word {cur.label} -> "
                          + (", ".join(f"{f:.0f}Hz" for f, _a in parts) or "silence")
                          + f"   (dwell {_d + 1}/{_tot})")
                word_tuner.tick()
                if word_tuner.finished:
                    driver.set_partials([])
                    print("\n  >>> HELLO WORLD COMPLETE <<<\n")
                    print(dish_word.format_report(word_tuner))

            # ── Bit tune: round-robin the candidates, sampling each dwell.
            # It owns the carrier while it runs, so it must pre-empt Auto Scan
            # and Auto-learn rather than share -- three things retuning the same
            # driver would interleave three measurements into one useless one.
            if tuner is not None and not tuner.finished \
                    and word_tuner is None and pulse is None:
                if tuner.phase == tuner.SEEK and settled() \
                        and not controller.not_found \
                        and abs(controller_freq - tuner.target()) < 0.05:
                    tuner.on_locked(controller.best_amp)
                    done, total = tuner.progress()
                    print(f"  [bit] sampling {tuner.target():.1f}Hz @ "
                          f"amp {controller.best_amp:.3f}  "
                          f"(dwell {done + 1}/{total})")
                if tuner.tick():
                    nf = tuner.target()
                    done, total = tuner.progress()
                    print(f"  [bit] -> {nf:.1f}Hz  ({done}/{total} dwells done)")
                    display.set_freq_display(nf)
                    state["freq"] = nf
                    state["freq_changed"] = True
                    state["force_relock"] = True
                if tuner.finished:
                    print("\n  >>> BIT TUNE COMPLETE <<<\n")
                    print(bit_tuner.format_ranking(tuner))

            # ── Auto Scan: step sequentially through the range in --scan-step
            # increments, searching each. Drives the exact same path as typing a
            # frequency + pressing Find Resonance.
            if getattr(display, "autoscan", False) and tuner is None \
                    and word_tuner is None and pulse is None:
                _now = time.time()
                if scan_next is None:
                    # The scan was just switched on (or restarted): go to
                    # the range's first frequency NOW. It used to wait for
                    # the current search to settle first -- and after Stop,
                    # or at a frequency that never holds, that never came:
                    # no drive, no sweep, a status stuck on "searching".
                    scan_hold_until = _now
                    scan_started = None
                elif lean:
                    # The learner never locks; each stop is a TIME BUDGET
                    # (the dwell entry). Hop once it is holding and the
                    # budget is spent; give a stop that never holds twice
                    # the budget; leave a NOT FOUND stop after a moment;
                    # and if the scan was switched on outside its range,
                    # go to the range at once.
                    lo_r, hi_r = display.scan_range
                    if scan_started is None:
                        scan_started = _now
                    budget = display.scan_dwell
                    elapsed = _now - scan_started
                    outside = not (lo_r - 0.05 <= controller_freq <= hi_r + 0.05)
                    if outside:
                        hop = True
                    elif getattr(controller, "not_found", False):
                        hop = elapsed >= 10.0
                    elif settled():
                        hop = elapsed >= budget
                    else:
                        hop = elapsed >= 2.0 * budget
                    if _now - scan_status_at >= 1.0:
                        scan_status_at = _now
                        display.set_scan_status(
                            f"{controller_freq:.1f}Hz {int(elapsed) // 60}:{int(elapsed) % 60:02d}"
                            f"/{int(budget) // 60}:{int(budget) % 60:02d} "
                            + ("held" if settled() else "searching"))
                    if hop:
                        _map = getattr(controller, "dishmap", None)
                        _g = getattr(_map, "goal", None) if _map is not None else None
                        why = ("outside the range" if outside else
                               "NOT FOUND" if getattr(controller, "not_found", False) else
                               "held" if settled() else "never held (giving up)")
                        print(f"\n  [scan] {controller_freq:.1f}Hz done after {elapsed:.0f}s: {why}"
                              + (f" — goal amp {_g['amp']:.3f} worth {_g['worth']:.2f} "
                                 f"still {_g['still']:.2f}" if _g else "") + "\n")
                    scan_hold_until = _now if hop else 0.0     # hop now, or not yet
                elif settled():
                    if scan_hold_until == 0.0:
                        scan_hold_until = _now + args.scan_dwell
                if scan_hold_until and _now >= scan_hold_until:
                    lo, hi = display.scan_range
                    if getattr(display, "_scan_restart", False):
                        display._scan_restart = False
                        scan_next = None
                    if args.scan_musical:
                        # Walk the just-intonation lattice instead of a
                        # linear sweep: every stop is a frequency that would
                        # be worth having in the dish's scale.
                        if scan_next is None or not (lo <= scan_next <= hi):
                            nf = music_grid.targets(lo, hi)[0] \
                                if music_grid.targets(lo, hi) else lo
                        else:
                            nf = scan_next
                        scan_next = music_grid.next_after(nf, lo, hi)
                        if scan_next <= nf:
                            print(f"\n  >>> LATTICE WRAPPED — restarting at "
                                  f"{scan_next:.1f}Hz <<<\n")
                    else:
                        if scan_next is None or not (lo <= scan_next <= hi):
                            nf = lo
                        else:
                            nf = scan_next
                        scan_next = nf + (display.scan_step if lean else args.scan_step)
                        if scan_next > hi:
                            scan_next = lo   # wrap for a continuous sweep
                            print(f"\n  >>> SWEEP WRAPPED — restarting at "
                                  f"{lo:.0f}Hz <<<\n")
                    nf = round(nf, 2)
                    if args.scan_musical:
                        print(f"  [grid] {nf:.1f}Hz = "
                              f"{music_grid.label(nf)} of "
                              f"{music_grid.tonic:.1f}Hz")
                    scan_hold_until = 0.0
                    scan_started = time.time()
                    display.set_freq_display(nf)
                    state["freq"] = nf
                    state["freq_changed"] = True
                    state["force_relock"] = True
                elif not lean and not settled():
                    scan_hold_until = 0.0
            else:
                scan_next = None   # restart the sweep next time it is enabled
                scan_started = None

            # Check for frequency change from UI. Ignore a re-trigger at the
            # SAME frequency once we've locked — that's almost always a stray
            # Return keypress or a double-click, and restarting silently drops
            # the lock and rides past the resonance we already found.
            if state["freq_changed"]:
                state["freq_changed"] = False
                new_freq = state["freq"]
                same_freq = abs(new_freq - controller_freq) < 0.05
                if settled() and same_freq and not state.get("force_relock"):
                    print(f"  >>> Ignoring re-trigger at {new_freq:.1f}Hz — already "
                          f"locked at amp={controller.best_amp:.3f}. Change the "
                          f"frequency or press Relock to search again. <<<")
                else:
                    print(f"\n  >>> New search: {new_freq:.1f} Hz <<<\n")
                    if second.active:
                        second.cancel("new carrier search")
                    controller_freq = new_freq
                    scan_started = time.time()
                    driver.set_freq(new_freq)
                    scorer.reset()
                    retune(new_freq)
                    geometry.flush()
                    driver.set_amp(controller.amp_min)
                    last_pers_id = None
                    lock_recorded = False
                state["force_relock"] = False

            ret, frame = cap.read()
            if not ret: time.sleep(0.02); continue
            _cam_t = time.monotonic()     # when the camera handed the frame over (the cycle view's clock)

            disp = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)

            # Mask
            cx_d, cy_d, r_d = display.mask_params
            sx = tda_w / PW; sy = tda_h / PH
            m_cx = cx_d * sx; m_cy = cy_d * sy; m_r = max(r_d * min(sx, sy), 1.0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if _snapshot_wanted is not None:
                _snap_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "runs", "snapshots")
                os.makedirs(_snap_dir, exist_ok=True)
                _snap = os.path.join(_snap_dir, time.strftime("%Y-%m-%d_%H%M%S")
                                     + f"_{float(driver.freq):g}Hz_amp{float(driver.amp):.4f}.png")
                cv2.imwrite(_snap, frame)
                print(f"  [CONTROL] snapshot -> {_snap}")
                _snapshot_wanted = None
            if control is not None and t0 - _live_frame_t >= 0.05:
                # the website's live view: the dish square, small, every frame (up to 20 a second)
                _live_frame_t = t0
                try:
                    _lx, _ly = cx_d * orig_w / PW, cy_d * orig_h / PH
                    _lr = max(r_d * min(orig_w / PW, orig_h / PH), 8.0) * 1.08
                    _x0, _y0 = max(int(_lx - _lr), 0), max(int(_ly - _lr), 0)
                    _sq = frame[_y0:int(_ly + _lr), _x0:int(_lx + _lr)]
                    if _sq.size:
                        _sq = cv2.resize(_sq, (540, 540), interpolation=cv2.INTER_AREA)
                        _ok, _jpg = cv2.imencode(".jpg", _sq, [cv2.IMWRITE_JPEG_QUALITY, 78])
                        if _ok:
                            control.publish_frame(_jpg.tobytes())
                except Exception:
                    pass
            web_crop = dish_crop(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                                 max(r_d * min(orig_w / PW, orig_h / PH), 8.0), res=160)
            _mixed = (second.active or bool(getattr(controller, "music_in_water", False))
                      or getattr(controller, "_dial", None) is not None
                      or display.sound_chord is not None
                      or display.sound_wave is not None)
            if web_crop is not None:
                organisation.update(web_crop, time.monotonic(), float(driver.amp),
                                    (float(driver.freq), cx_d, cy_d, r_d), mixed=_mixed)
                relations.update(web_crop, float(driver.freq), float(driver.amp), _cam_t,
                                 view=(cx_d, cy_d, r_d), mixed=_mixed,
                                 record=display.relations_record.get(),
                                 phase=(cycle_view.speed[6] if cycle_view.speed else None))
            _pcrop = dish_crop(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                               max(r_d * min(orig_w / PW, orig_h / PH), 8.0), res=FaradayReader.RES)
            pat_lines.update(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                         max(r_d * min(orig_w / PW, orig_h / PH), 8.0), float(driver.freq), time.monotonic())
            if float(driver.amp) > 0:
                evenness.update(gray, cx_d * orig_w / PW, cy_d * orig_h / PH,
                                max(r_d * min(orig_w / PW, orig_h / PH), 8.0),
                                float(driver.freq), float(driver.amp), time.monotonic())
            if _pcrop is not None:
                physics.update(_pcrop, float(driver.freq), float(driver.amp),
                               view=(cx_d, cy_d, r_d), mixed=_mixed)
                mode_view.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                 view=(cx_d, cy_d, r_d), mixed=_mixed)
                kinds_view.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                  view=(cx_d, cy_d, r_d), mixed=_mixed,
                                  definition=(physics.latest or {}).get("definition"))
                analysis.update(_pcrop, float(driver.freq), float(driver.amp), time.monotonic(),
                                view=(cx_d, cy_d, r_d), mixed=_mixed)
            # The cycle view keeps the dish at the camera's own size, for the
            # Screenshot button; its panel works from a smaller copy.
            _cgx, _cgy = cx_d * orig_w / PW, cy_d * orig_h / PH
            _cgr = max(r_d * min(orig_w / PW, orig_h / PH), 8.0)
            cycle_view.update(dish_crop(gray, _cgx, _cgy, _cgr, res=max(16, int(round(2 * _cgr)))),
                              float(driver.freq), float(driver.amp), mixed=_mixed, t=_cam_t)
            if display._cycle_shot:
                display._cycle_shot = False
                _H, _W = frame.shape[:2]
                _csq = frame[int(max(_cgy - _cgr, 0)):int(min(_cgy + _cgr, _H)),
                             int(max(_cgx - _cgr, 0)):int(min(_cgx + _cgr, _W))]
                _shot = cycle_view.save(cv2.cvtColor(_csq, cv2.COLOR_BGR2RGB),
                                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "runs", "cycle"),
                                        label=f"_amp{float(driver.amp):.4f}")
                print(f"  [CYCLE] screenshot -> {_shot}")
            # The vision needs the glints sharp: the full-resolution square
            # around the mask, not the shrunk crop (handed over as a copy).
            _fcx, _fcy = cx_d * orig_w / PW, cy_d * orig_h / PH
            _fr = int(max(r_d * min(orig_w / PW, orig_h / PH), 8.0))
            _x0, _y0 = int(round(_fcx)) - _fr, int(round(_fcy)) - _fr
            if _x0 >= 0 and _y0 >= 0 and _x0 + 2 * _fr <= gray.shape[1] and _y0 + 2 * _fr <= gray.shape[0]:
                vision.update(gray[_y0:_y0 + 2 * _fr, _x0:_x0 + 2 * _fr], float(driver.freq),
                              float(driver.amp), time.monotonic(), view=(cx_d, cy_d, r_d), mixed=_mixed)
            tda_gray = cv2.resize(gray, (tda_w, tda_h), interpolation=cv2.INTER_AREA)
            tda_mask = make_mask(tda_h, tda_w, int(m_cx), int(m_cy), int(m_r))
            masked = apply_mask(tda_gray, tda_mask)
            worker.put(masked, capture={
                "time": time.time(), "frequency_hz": float(driver.freq),
                "command_amplitude": float(driver.amp),
                "mask": {"cx": m_cx, "cy": m_cy, "radius": m_r},
                "score_mode": scorer.score_mode,
                "controller_phase": str(getattr(controller, "_phase", "")),
            })

            # Get TDA result
            pers, stats, smooth = worker.get()
            new_tda = (id(pers) != last_pers_id)
            if new_tda:
                last_pers_id = id(pers)
                topo_rate.mark(time.time())
                _f = _strong_features(pers)
                features_now = _f if features_now is None else features_now + 0.2 * (_f - features_now)
                if getattr(controller, "_phase", "") == "BASELINE":
                    features_silent = features_now
                controller.pattern_features = features_now
                controller.silent_features = features_silent
                scorer.update(pers, stats)
                geometry.observe(stats.get("h0"), m_cx, m_cy, m_r, masked,
                                 silent=(float(driver.amp) <= 0 and not _mixed))

            # Controller decides amplitude — fed the raw cripser H1 count
            # (previous frame's; 33ms stale is nothing next to GUDHI's lag)
            # Follow the Water-leads toggle. Only harmony mode has a harmonic
            # preference to choose modes with, and turning it off must hand the
            # carrier back as a single tone or the finder would inherit a chord.
            # While the learner drives, the water cannot lead: the interlock
            # below would stop the learner's amplitude reaching the driver,
            # and with the conductor's chords also off nothing would set it
            # -- the drive froze and every frequency read NOT FOUND.
            want_lead = (bool(args.dish_lead) and dish_scale.ready and not second.active
                         and args.midi_mode == "harmony" and not lean)
            if want_lead != dish_conductor.enabled:
                dish_conductor.enabled = want_lead
                if not want_lead:
                    dish_conductor.release()
                    state["freq"] = driver.freq
                print(f"[DishScale] water leads: {'ON' if want_lead else 'off'}")

            # ── Water leads, with the learner driving. The conductor above
            # takes the carrier, so it cannot run here; instead the harmony
            # ASKS: which of the dish's modes to hold (the chord's root), which
            # to add beside it (the interval it wants most), and how much that
            # note should perturb the standing wave (the chord's tension). The
            # learner holds the carrier at its goal, the dial finds the note's
            # level. The water sets the pace: a new note only once the dial
            # has landed, a new carrier only once the dwell is spent -- never
            # mid-probe. The manual Dial (its checkbox) overrides the music's
            # ask; Auto Scan and the probes pre-empt it. ──
            # Music in the water: through the drive's mixer, unless a probe owns
            # the carrier. Each frequency moves the water differently, so the
            # learner tunes the notes ONE AT A TIME: a sounding note with no level
            # yet goes through the dial alone, held still, on the same hold and
            # baseline as any dial, climbing gently to the perturb % and stopping
            # at the first sag in definition. Then the music plays again, with every tuned note at its
            # own level and untuned ones left out. Levels last for this carrier
            # and this run: the dish drifts, so they are measured, not remembered.
            # By hand (or under a strategy with no dial) `amp` sets every note,
            # and the learner holds and files nothing. Water leads waits either
            # way: its dial could not read one note under the music.
            # Explicit second-tone trials own the added partial and the carrier
            # gate until their carrier-only check finishes. Other experiments
            # pre-empt them; ordinary music cannot overwrite their partial.
            _busy = (tuner is not None or word_tuner is not None or pulse is not None
                     or getattr(display, "autoscan", False) or display.manual_hold.get()
                     or sweep is not None
                     or getattr(display, "sound_chord", None) is not None
                     or getattr(display, "sound_wave", None) is not None)
            if second.active and _busy:
                second.cancel("another drive control took over")
            _command = getattr(display, "second_command", None)
            display.second_command = None
            if _command == "stop":
                second.stop(time.time())
            elif _command == "hold" and second.phase == "RAMP":
                second.hold(time.time())
            elif _command == "tune":
                if (not lean or _busy or display.dial_on.get() or controller._dial is not None
                        or music_dialing or (voicer.synth is ear and ear.into_water and bool(args.music))):
                    second.status = "Stop internal music, Dial and other experiments; lock the carrier first"
                else:
                    try:
                        second.start(controller, float(display.second_hz.get()),
                                     min(float(display.second_limit.get()), max(0.0, driver.MAX_SUM - controller.current_amp)), time.time(),
                                     seconds_to_limit=float(display.second_seconds.get()))
                    except ValueError:
                        second.status = "Enter numeric frequency, amplitude limit and sweep seconds"
            if second.active and new_tda:
                second.reading = {
                    "barcode": [[float(v) if np.isfinite(v) else None for v in row[:3]] for row in pers],
                    "nodes": [[int(n.get("uid", -1)), float(n["nx"]), float(n["ny"])]
                              for n in tracked_h0 + tracked_h1],
                    "jitter": float(scorer.mean_jitter),
                }
                # The same live readings as the bars, or a sweep would only have
                # definition and motion at its few completed answers.
                _now = controller.live_teacher(scorer.score) \
                    if hasattr(controller, "live_teacher") else None
                if _now is not None:
                    second.reading.update(definition=float(_now[0]), stillness=float(_now[1]),
                                          motion=float(_now[2]))
                if getattr(controller, "morph", None) is not None:
                    second.reading["change_over_seconds"] = float(controller.morph)
                second.observe(time.time())
            second.tick(time.time())
            if hasattr(display, "second_status"):
                display.second_status.set(second.status)
            music_in_water = (not second.active and voicer.synth is ear and ear.into_water
                              and bool(args.music)
                              and tuner is None and word_tuner is None and pulse is None
                              and not getattr(display, "autoscan", False))
            music_tuned = (music_in_water and lean and hasattr(controller, "begin_dial")
                           and not display.ear_by_hand.get()
                           and not display.dial_on.get())
            if music_tuned:
                if music_levels_on != controller.freq:
                    if music_dialing:
                        controller.end_dial("new carrier")
                        music_dialing = False
                    music_levels = {}
                    music_levels_on = controller.freq
                ear.levels = music_levels
                if music_dialing and controller.dial_note is None:
                    music_dialing = False       # the retune path ended it
                if music_dialing and controller.dial_done:
                    _n = round(controller.dial_note, 1)
                    music_levels[_n] = controller.dial_note_amp
                    print(f"  [MUSIC] {_n:.1f}Hz tuned to amp {music_levels[_n]:.3f} on "
                          f"{controller.freq:.1f}Hz ({controller.dial_phase}); "
                          f"{len(music_levels)} notes known")
                    controller.end_dial("tuned")
                    music_dialing = False
                if not music_dialing:
                    _next = ear.next_untuned()
                    if _next is not None:
                        controller.begin_dial(_next, display.dial_target, driver.set_note,
                                              driver.MAX_SUM, level_max=EarSynth.TUNED_MAX,
                                              gentle=True)
                        music_dialing = True
                else:
                    controller.retarget(display.dial_target)
            else:
                if music_dialing:
                    controller.end_dial("music not tuning")
                    music_dialing = False
                ear.levels = None
                ear.volume = display.ear_level
            # Alone while a note is on the dial, so the dial reads only that note.
            ear.set_water(music_in_water and not music_dialing)
            controller.music_in_water = music_in_water and not music_dialing
            music_leads = (lean and bool(args.dish_lead) and bool(args.music)
                           and not second.active
                           and not music_in_water
                           and args.midi_mode == "harmony" and dish_scale.ready
                           and hasattr(controller, "begin_dial")
                           and not display.dial_on.get()
                           and not getattr(display, "autoscan", False)
                           and tuner is None and word_tuner is None and pulse is None)
            if lean and bool(args.dish_lead) and not music_leads \
                    and not _lead_warned[0]:
                _lead_warned[0] = True
                print("[DishScale] water leads (learner): waiting -- needs Music on, "
                      "harmony mode, two known modes, Dial unchecked, Auto Scan off")
            if music_leads:
                harmony_ask.amount_max = display.dial_target
                _now = time.time()
                if lead_since is None:
                    lead_since = _now
                    _lead_warned[0] = False
                    print(f"\n  >>> WATER LEADS (learner): {len(dish_scale.modes)} modes, "
                          f"asking up to +{harmony_ask.amount_max * 100:.0f}% <<<\n")
                _pcs = harmonic.last_pcs
                _ask_amt = harmony_ask.amount(harmonic, dt_frame)
                _ask_note = harmony_ask.note_for(_pcs, controller_freq)
                _elapsed = _now - lead_since
                _held = display.manual_hold.get()
                if controller.dial_done and _elapsed >= display.scan_dwell and not _held:
                    # A new root, at the water's pace: the dial has landed and
                    # the carrier has had its dwell. Same path as typing a
                    # frequency; the learner re-finds the knee from its map.
                    nf = harmony_ask.carrier_for(_pcs, controller_freq, lead_rng)
                    lead_since = _now
                    if nf is not None and abs(nf - controller_freq) >= 0.5:
                        if controller._dial is not None:
                            controller.end_dial("chord change")
                        harmony_ask.changes += 1
                        print(f"\n  [WATER LEADS] {harmonic.label}: carrier "
                              f"{controller_freq:.1f}Hz -> {nf:.1f}Hz "
                              f"(tension {harmony_ask.tension:.2f}, "
                              f"#{harmony_ask.changes})\n")
                        display.set_freq_display(nf)
                        state["freq"] = nf
                        state["freq_changed"] = True
                        state["force_relock"] = True
                    else:
                        print(f"  [WATER LEADS] {harmonic.label}: root stays at "
                              f"{controller_freq:.1f}Hz for another dwell")
                elif _ask_note is not None and not _held:
                    _cur = controller.dial_note
                    if _cur is None or (controller.dial_done
                                        and abs(_cur - _ask_note) >= 0.5):
                        # A new interval: chosen for the chord at hand, kept
                        # until the dial has landed it (the chord changes by
                        # the second; the water answers by the half minute).
                        print(f"  [WATER LEADS] {harmonic.label}: "
                              f"{controller_freq:.1f}Hz + {_ask_note:.1f}Hz, "
                              f"asking +{_ask_amt * 100:.0f}% "
                              f"(tension {harmony_ask.tension:.2f})")
                        controller.begin_dial(_ask_note, _ask_amt,
                                              driver.set_note, driver.MAX_SUM)
                    else:
                        # Same note: the ask drifts with the arc. Retune only
                        # when it has moved further than the dial could tell
                        # apart -- within tolerance it is the same ask.
                        _tgt = controller.dial_target or _ask_amt
                        if abs(_ask_amt - _tgt) > controller._dial_tol(_tgt):
                            controller.retarget(_ask_amt)
            else:
                lead_since = None

            # ── The dial: a note tuned to perturb the held pattern by an
            # amount. The learner owns the carrier; the note goes in beside
            # it through set_note and never touches it. ──
            if lean and hasattr(controller, "begin_dial") and not second.active:
                if display.dial_on.get():
                    _note = display.dial_note
                    if _note is None:
                        _m = dish_scale.next_mode_above(controller.freq)
                        _note = _m[0] if _m else controller.freq * 1.25
                    controller.begin_dial(_note, display.dial_target,
                                          driver.set_note, driver.MAX_SUM)
                elif controller._dial is not None and not music_leads and not music_tuned:
                    controller.end_dial("dial off")
            # ── Threshold sweep: owns the amplitude while its switch is on;
            # the learner pauses as in Hold. A frequency change ends it. ──
            _sweep_ok = lean and hasattr(controller, "hold_at")
            if display.sweep_on.get() and _sweep_ok and sweep is None:
                sweep = ThresholdSweep(controller_freq, out_dir=os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "recordings"),
                    still_x=getattr(controller, "STILL_X", None),
                    **({"start": _sweep_start} if _sweep_start else {}),
                    **({"low": _sweep_low} if _sweep_low else {}))
                _sweep_start = _sweep_low = None
            elif sweep is not None and (not display.sweep_on.get()
                                        or abs(controller_freq - sweep.freq) >= 0.05):
                sweep.stop("Sweep switched off" if not display.sweep_on.get()
                           else "frequency changed; sweep ended")
                sweep = None
                display.sweep_on.set(False)
            if sweep is not None:
                _web = organisation.latest
                amp = sweep.feed({
                    "line": _web.get("line") if _web else None,
                    "web": _web.get("web") if _web else None,
                    "contrast": live_contrast, "motion": live_motion,
                    "morph": live_morph, "score": float(scorer.score),
                    "definition": (physics.latest or {}).get("definition")})
                amp = 0.0 if amp is None else amp   # done: tone off until switched off
                controller.hold_at(amp)
            elif lean and display.manual_hold.get() and hasattr(controller, "hold_at"):
                amp = display.manual_amp
                controller.hold_at(amp)          # learner pauses, keeps watching
            else:
                amp = controller.tick(scorer, vis_n1)
            # INTERLOCK. While the water is leading, the conductor owns both the
            # frequency AND the amplitude of the drive — it plays chords of
            # calibrated modes, and the finder's amplitude ramp would overwrite
            # them the very next frame. The controller still runs and still
            # scores, so the readouts stay live; it just does not touch the
            # output.
            if not dish_conductor.enabled and word_tuner is None \
                    and pulse is None:
                driver.set_amp(amp)

            # ── Sound chord: the rest of an uploaded sound's folded spectrum
            # rides on the learner's carrier at the sound's own balance, so it
            # follows every move the learner makes. Ends on a retune, or when
            # anything else (dial, conductor, word, pulse) takes the partials.
            # Sound cycle: the carrier's own waveform, held while the learner
            # drives the sound's frequency. The dial may add its note on top;
            # only the conductor, word and pulse (which own the carrier
            # outright) end it, as does a retune.
            _sw = getattr(display, "sound_wave", None)
            if _sw is not None and (dish_conductor.enabled or word_tuner is not None
                                    or pulse is not None
                                    or abs(controller_freq - _sw["carrier"]) >= 0.05):
                display.sound_wave = _sw = None
            # Optional, like health(): the harnesses' FakeDriver has no
            # carrier shape, and calling it every frame crashed them at start.
            if hasattr(driver, "set_wave"):
                driver.set_wave(_sw["table"] if _sw is not None else None)
            # However the chord ends -- a retune here, or Stop / Start / Find /
            # Auto Scan clearing `sound_chord` from the window -- its partials
            # are faded HERE. Clearing the flag alone used to leave them
            # sounding at their last level after Stop had silenced the carrier.
            _sc = getattr(display, "sound_chord", None)
            _mine = (not dish_conductor.enabled and word_tuner is None
                     and pulse is None and not display.dial_on.get())
            if _sc is not None and _mine \
                    and abs(controller_freq - _sc["carrier"]) < 0.05:
                driver.set_partials(
                    [(controller_freq, amp)]
                    + [(controller_freq * q, lv * amp) for q, lv in _sc["voices"]])
                sound_chord_on = True
            else:
                if _sc is not None:
                    display.sound_chord = None
                if sound_chord_on and _mine:
                    driver.set_note(None, 0.0)   # fade the partials only
                # Anything else that took them (dial, conductor) owns them now.
                sound_chord_on = False

            # ── Dish size: one row per ANSWER (the learner's count moves
            # once per answer, in every phase, the dial's included). ──
            _ans = getattr(controller, "_nudges", None)
            if _ans is not None and _ans != _geom_seen:
                if _geom_seen is not None:
                    print(f"  [SCORE] {controller_freq:.1f}Hz "
                          f"geometry={scorer.geometry_score:.4f} "
                          f"legacy={scorer.legacy_score:.4f} "
                          f"using={scorer.score_mode} "
                          f"features={features_now if features_now is not None else 0:.0f} "
                          f"silent={features_silent if features_silent is not None else 0:.0f}")
                    _t = getattr(controller, "_last_teacher", None)
                    _formed = (_t is not None and
                               _t[0] >= getattr(controller, "FORMED", (0.6,))[0])
                    _pf = getattr(driver, "partial_freqs", None) or []
                    _row = geometry.answer(
                        controller_freq, amp=amp, formed=_formed,
                        holding=getattr(controller, "_hold", None) is not None,
                        note_hz=_pf[1] if len(_pf) > 1 else None)
                    if _row is not None:
                        print(geometry.line(_row))
                        display.set_geom_status(geometry.label())
                        # The definition's scale from the size the pattern
                        # measured: once two frequencies agree on it (one
                        # alone can be an octave out), or after a ruler.
                        _est = geometry.estimate()
                        if (_est is not None and not getattr(args, "dish_mm", None)
                                and (len(_est["freqs"]) >= 2 or _est["calibrated"])):
                            _d = 2.0 * _est["r_mm"]
                            # The definition, the modes and the synthesis
                            # together (the kinds read the modes' size).
                            _moved = [name for name, part in (("definition", physics), ("modes", mode_view),
                                                             ("synthesis", analysis), ("vision", vision))
                                      if part.set_dish_mm(_d)]
                            if _moved:
                                print(f"  [FARADAY] dish size from the pattern: Ø {_d:.0f} mm "
                                      f"({len(_est['freqs'])} freqs, n={_est['n']}); rescaled: {', '.join(_moved)}")
                                save_prefs({"dish_mm": round(_d, 1)})
                    # The red/blue picture over the same answer: for the
                    # bench, beside the learner's own line in the log.
                    _dv = _div_reading.answer() if _div_reading is not None else None
                    if _dv is not None:
                        print(f"  [DIV] {controller_freq:.1f}Hz amp={amp:.4f}  cells {_dv[0]:.2f}  "
                              f"standing {'-' if _dv[1] is None else f'{_dv[1]:.2f}'}  "
                              f"strength {_dv[2]:.3f}  ({_dv[3]} frames)")
                    _ph = physics.latest
                    if _ph is not None:
                        _ln = pat_lines.latest
                        print(f"  [FARADAY] {controller_freq:.1f}Hz amp={amp:.4f}  "
                              f"lines {'-' if _ln is None else format(_ln['definition'], '.2f')}  definition {_ph['definition']:.2f}  "
                              f"faraday {_ph['faraday']:.1f}x  edge {_ph['edge']:.1f}x  "
                              f"bands {'-' if _ph['peak_mm'] is None else format(_ph['peak_mm'], '.1f')}mm "
                              f"(Faraday {_ph['faraday_mm'] / 2:.1f} edge {_ph['edge_mm'] / 2:.1f})  "
                              f"scale {_ph['scale']:.3f}mm/px")
                    if analysis.latest is not None and amp > 0:
                        print(f"  [ANALYSIS] {controller_freq:.1f}Hz amp={amp:.4f}  " + analysis.status()[10:])
                    if amp > 0 and (vision.latest is not None or vision.broken is not None):
                        print(f"  [VISION] {controller_freq:.1f}Hz amp={amp:.4f}  " + str(vision.status())[8:])
                    if mode_view.latest is not None and amp > 0:
                        print(f"  [MODES] {controller_freq:.1f}Hz amp={amp:.4f}  " + mode_view.status()[7:])
                    if kinds_view.latest is not None and amp > 0:
                        print(f"  [KINDS] {controller_freq:.1f}Hz amp={amp:.4f}  {kinds_view.status()}")
                        _kinds_n += 1
                        if _kinds_n % 25 == 0:
                            print("  [KINDS] the census so far, most seen first:\n" + (kinds_view.table() or ""))
                    # The drive's self-check: loud when something went wrong
                    # since the last answer, quiet every 60 answers so a long
                    # run shows whether the deadline margin is shrinking.
                    if hasattr(driver, "health"):
                        _h = driver.health()
                        _prev = _audio_seen
                        _bad = (_h["underruns"] > _prev["underruns"] or _h["jumps"] > _prev["jumps"]
                                or _h["clips"] > _prev["clips"]
                                or (_h["margin_ms"] is not None and _h["margin_ms"] < 0.5 * _h["block_ms"]))
                        _audio_n += 1
                        if _bad or _audio_n % 60 == 0:
                            print(f"  [AUDIO] {'CHECK' if _bad else 'ok'}: underruns {_h['underruns']}  "
                                  f"discontinuities {_h['jumps']}"
                                  + (f" (worst {_h['jump_worst']:.1f}x a sine's fastest step)" if _h["jumps"] else "")
                                  + f"  clipped blocks {_h['clips']}  tightest deadline margin "
                                  + (f"{_h['margin_ms']:.0f} ms" if _h["margin_ms"] is not None else "n/a")
                                  + f" of a {_h['block_ms']:.0f} ms block")
                        _audio_seen = _h
                _geom_seen = _ans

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
            # In geo mode, overlay where the music is coming from (uses the
            # last chord's marks — chords change ~once/sec so the lag is unseen).
            music_ov = None
            if args.midi and voicer.enabled and args.midi_mode == "geo":
                music_ov = {"marks": geo_composer.music_marks,
                            "played": geo_composer.played_pcs,
                            "label": geo_composer.label,
                            "circle": geo_composer.circle.ordering}
            if HAVE_CRIPSER and (not lean or hasattr(controller, "sense_topology")):
                # In lean mode this is a SENSOR only: the tracked cells go to
                # the learner's topology network (which cells stayed, which
                # tubes between them held) and nothing is drawn or voiced.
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
                    if lean:
                        controller.sense_topology(
                            [t for t in tracked_h0 if t["life"] == GEO_FADE_LIFE])
                    else:
                        display.show_hypergraph(render_geo_canvas(
                            tracked_h0, tracked_h1, geo_state, PW, music=music_ov))
            elif lean:
                pass                      # no cripser: the learner falls back to image activity
            elif new_tda:
                # Fallback: sparse GUDHI features when cripser is missing
                raw_h0, raw_h1 = parse_geo_nodes(pers, m_cx, m_cy, m_r)
                tracked_h0 = match_and_smooth(tracked_h0, raw_h0)
                tracked_h1 = match_and_smooth(tracked_h1, raw_h1)
                display.show_hypergraph(render_geo_canvas(
                    tracked_h0, tracked_h1, geo_state, PW, music=music_ov))

            # ── Untrained detector: one step per frame on the live crop ──
            # The learner's stillness is read here too: the mean change of
            # the dish crop since the previous frame, in gray levels -- the
            # shimmer, in a plain unit the teacher scales by camera noise.
            if rnet is not None or hasattr(controller, "sense"):
                _fxn = orig_w / PW; _fyn = orig_h / PH
                _c = dish_crop(gray, cx_d * _fxn, cy_d * _fyn,
                               max(r_d * min(_fxn, _fyn), 8.0))
                if _c is not None:
                    _act, _rec, _q = rnet.step(_c) if rnet is not None else (0.0, 0.0, 0.0)
                    # Geometric motion, not pixel motion: blur to cell scale
                    # (sparkle on the surface averages out) and normalise
                    # (exposure and white-balance hunting cancel), THEN
                    # take the smallest mean change over the lag window --
                    # a stable wave filmed off-rate comes back to itself at
                    # the beat lag; cells shifting, flickering or breaking
                    # up come back at none.
                    if dt_frame > 1e-3:
                        _fps_est[0] += 0.02 * (1.0 / dt_frame - _fps_est[0])
                    if _alias_freq[0] is None or _alias_freq[0][0] != state["freq"] \
                            or (abs(_alias_freq[0][1] - _fps_est[0]) > 1.0
                                and time.time() - _alias_freq[0][2] > 10.0):
                        _alias_freq[0] = (state["freq"], _fps_est[0], time.time())
                        _win, _lags = _alias_window(state["freq"], _fps_est[0])
                        _crop_hist = collections.deque(_crop_hist, maxlen=_win)
                        print(f"  [aliasing] {state['freq']:.1f} Hz at {_fps_est[0]:.2f} fps: a stable wave "
                              f"returns every {_lags[0]:.1f} frames (subharmonic every {_lags[1]:.1f}); "
                              f"motion window {_win - 1} frames")
                    _cb = cv2.GaussianBlur(_c.astype(np.float32), (0, 0), 2.0)
                    _mu, _sd = float(_cb.mean()), max(float(_cb.std()), 1.0)
                    live_contrast = _sd
                    _mot = None
                    if _crop_hist and all(h[0].shape == _cb.shape for h in _crop_hist):
                        # gain and offset of the lagged frame matched to now,
                        # so exposure hunting cancels -- then expressed as a
                        # FRACTION OF THE PATTERN'S OWN CONTRAST. The eye
                        # judges motion relative to the pattern: a strong
                        # geometry that shifts by a few levels a frame is
                        # still; "x camera noise" (0.1 level) called it
                        # moving 100x. Contrast is floored so a flat dish
                        # reads as noise, not as a blow-up.
                        _lev = min(float(np.mean(np.abs((_cb - _mu) - (_sd / hs) * (hb - hm))))
                                   for hb, hm, hs in _crop_hist)
                        _mot = _lev / max(_sd, 4.0)
                    _crop_hist.append((_cb, _mu, _sd))
                    # Slow morphing is invisible above: the lag window is about
                    # a second, and each frame is close to the one before it.
                    # So also compare with the pattern MORPH_SECONDS ago, the
                    # same way (off-rate filming comes back to itself within
                    # the block). Watching only: nothing steers from this. On
                    # 2026-11-12 it was tried as motion for the lock and the
                    # carrier and read a pattern FORMING (53-70%) as unstable,
                    # pushing the ceiling down each time. It is only taken
                    # across one unchanged drive: a step,
                    # a new frequency or a second sound in the water starts
                    # the comparison over (None until MORPH_SECONDS have
                    # passed), and the change it sees is the water's own.
                    _tm = time.time()
                    _drive = (float(driver.amp), float(driver.freq), bool(_mixed))
                    if _morph_hist and _morph_hist[-1][4] != _drive:
                        _morph_hist.clear()
                        live_morph = None
                    _morph_hist.append((_tm, _cb, _mu, _sd, _drive))
                    while _morph_hist and _tm - _morph_hist[0][0] > MORPH_SECONDS + 1.5:
                        _morph_hist.popleft()
                    _old = [h for h in _morph_hist
                            if _tm - h[0] >= MORPH_SECONDS and h[1].shape == _cb.shape]
                    if _old:
                        _old = _old[::max(1, len(_old) // 16)]
                        live_morph = min(float(np.mean(np.abs((_cb - _mu) - (_sd / h[3]) * (h[1] - h[2]))))
                                         for h in _old) / max(_sd, 4.0)
                    controller.morph = live_morph
                    # The divergence view's standing reading, for the carrier
                    # and the lock: a formed pattern that does not stand is
                    # moving, whatever the frame motion says.
                    # Definition = is there a pattern, from its own fine lines
                    # (pattern_lines.py, 2026-12-19). Never the vision's daisies:
                    # they read full patterns as 0.02-0.1 and rings as up to 0.95,
                    # and the carrier hunted for water it already had.
                    controller.answer_speed = cycle_view.speed
                    _ln = pat_lines.latest
                    if not _mixed and _ln is not None and _ln["hz"] == float(driver.freq) and time.monotonic() - _ln["t"] < 8.0:
                        controller.faraday = _ln["definition"]
                    else:                       # music in the water, or no look yet
                        controller.faraday = (physics.latest["definition"]
                                              if physics.latest is not None else None)
                    # Its symmetry over the last seconds at this drive: which of
                    # the still patterns is a mandala. Not while music plays.
                    controller.even = (None if _mixed else
                                       evenness.lately(float(driver.freq), float(driver.amp), time.monotonic()))
                    controller.flow_strength = (_div_reading.now[2] if _div_reading is not None
                                                and _div_reading.now is not None else None)
                    controller.standing = (_div_reading.now[1] if _div_reading is not None
                                           and _div_reading.now is not None else None)
                    if _mot is not None:
                        live_motion = _mot
                    if hasattr(controller, "sense"):
                        controller.sense(_act, _rec, _mot)   # the learner's teacher
                    if hasattr(controller, "sense_flow"):
                        _fc = getattr(display, "flow_check", None)
                        controller.flow_check = bool(_fc.get()) if _fc is not None else True
                        _fl = _dish_flow.step(_c)
                        if _fl is not None:
                            controller.sense_flow(*_fl)
                    _tn = time.time()
                    if rnet is not None and _tn - _rnet_print >= (5.0 if lean else 1.0):
                        _rnet_print = _tn
                        _mx = getattr(controller, "_last_motion_x", None)
                        print(f"  [reservoir] {time.strftime('%H:%M:%S')} amp={amp:.4f} "
                              f"activity={_act:.3f} recurrence={_rec:.3f} "
                              f"quality={_q:.4f}"
                              + (f"  motion={_mx * 100:.0f}%" if _mx is not None else "")
                              + (f"  change{MORPH_SECONDS:.0f}s={live_morph * 100:.0f}%" if live_morph is not None else "")
                              + f"   |  score={scorer.score:.4f}")
                        _web = organisation.latest
                        if _web is not None:
                            # Watching only: read after a run against amplitude and motion.
                            _pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"
                            print(f"  [WEB] amp={amp:.4f} web={100 * _web['web']:.1f}% "
                                  f"branched={_pc(_web['connected'])} junctions={_web['junction_count']} "
                                  f"kept1s={_pc(_web['lasting'])} return={_pc(_web['return_match'])} "
                                  f"floor={_web['floor']:.1f}{'' if _web['floor_measured'] else '(default)'}")

            # ── The Record dish switch: the physics crop, 5 a second, with the
            # drive beside every frame. For working out the readings from the
            # dish's own pictures; nothing reads these files back. ──
            if display.record_on.get() and live_rec is None:
                live_rec = FrameRecorder(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "recordings",
                    time.strftime("dish-%Y%m%d-%H%M%S")), res=FaradayReader.RES)
                live_rec_t = 0.0
                print(f"  [record] dish frames -> {live_rec.dir}")
            elif not display.record_on.get() and live_rec is not None:
                live_rec.close()
                live_rec = None
            if live_rec is not None and _pcrop is not None and time.time() - live_rec_t >= 0.2:
                live_rec_t = time.time()
                live_rec.write(_pcrop, t=live_rec_t, freq=state["freq"], amp=float(driver.amp),
                               phase=controller._phase, h1=(vis_n1 or 0),
                               score=scorer.score, locked=settled())

            # ── Record this frame, after the visual pass so h1 is current ──
            if recorder is not None:
                _fxr = orig_w / PW; _fyr = orig_h / PH
                recorder.write(
                    dish_crop(gray, cx_d * _fxr, cy_d * _fyr,
                              max(r_d * min(_fxr, _fyr), 8.0)),
                    t=time.time(), freq=state["freq"], amp=amp,
                    phase=controller._phase, h1=(vis_n1 or 0),
                    score=scorer.score, locked=settled())

            # Voice the current hypergraph topology. args.music is the strip's
            # Music checkbox: off, nothing decides anything. args.midi is Send
            # MIDI: harmony thinks without it (Water leads depends on that); the
            # other modes need somewhere to play, MIDI or the Internal synth.
            dl = stats.get("delaunay", {})
            energy = min(1.0, max(0.15, scorer.mean_persistence * 2.5))
            # Stamp each logged note with the current context.
            voicer.log_ctx = (f"{args.midi_mode}|freq={state['freq']:.0f}"
                              f"|amp={amp:.3f}|just={int(args.just)}"
                              f"|root={args.midi_tonic}|scale={args.loop_scale}"
                              f"|reg={dl.get('regularity', 0):.2f}"
                              f"|H1={stats.get('n1', 0)}")
            if not args.music or (not args.midi and voicer.synth is None
                                  and args.midi_mode != "harmony"):
                pass
            elif args.midi_mode == "oscillators":
                # PHYSICAL loop on a SINGLE steady carrier: the drive stays one
                # resonance frequency (Find Resonance, or the Frequency field at
                # top) — the finder keeps the sine there. The node oscillators
                # pull to consonance and become the music, and the network
                # modulates the carrier's AMPLITUDE around its resonance value.
                osc_field.max_osc = args.loop_voices
                osc_field.coupling = args.osc_coupling
                osc_field.music_transpose = args.osc_transpose
                feats = {"n1": stats.get("n1", 0),
                         "jitter": scorer.mean_jitter,
                         "regularity": dl.get("regularity", 0.0),
                         "energy": energy}
                osc_field.update(tracked_h0, feats, max(1e-3, dt_frame))
                if not lean:
                    # The oscillators modulate the carrier -- never while the
                    # learner owns the amplitude.
                    base = controller.best_amp if settled() else amp
                    driver.set_amp(float(np.clip(base * osc_field.amp_mod, 0.0, 1.0)))
            elif args.midi_mode == "harmony":
                # Neural harmonic voicer: an evolving reservoir picks consonant
                # chords, so a STILL standing wave still develops musically.
                harmonic.set_params(root=args.midi_tonic, mode=args.harmony,
                                    octaves=args.loop_octaves,
                                    max_voices=args.loop_voices,
                                    drift=args.harmony_drift,
                                    novelty=args.harmony_novelty,
                                    key_gravity=args.harmony_key_gravity,
                                    bpm=args.bpm,
                                    tempo_sense=args.harmony_tempo,
                                    motif=args.motif,
                                    motif_div=args.motif_div,
                                    motif_vary=args.motif_vary,
                                    emotion=args.emotion,
                                    emotion_blend=args.emotion_blend,
                                    emotion_secs=args.emotion_secs,
                                    plasticity=args.plasticity,
                                    codex_amt=args.codex)
                pts = dl.get("points")
                if pts is not None and len(pts):
                    cx_n = float(np.mean(pts[:, 0])); cy_n = float(np.mean(pts[:, 1]))
                else:
                    cx_n = cy_n = 0.5
                harmonic.update(
                    tracked_h1 if tracked_h1 else tracked_h0,
                    {"regularity": dl.get("regularity", 0.0),
                     "fold": geo_composer.fold,
                     "n1": stats.get("n1", 0),
                     "jitter": scorer.mean_jitter,
                     "energy": energy,
                     "cx": cx_n, "cy": cy_n,
                     "n_triangles": dl.get("n_triangles", 0)},
                    max(1e-3, dt_frame))
                # ── The water composes ──
                # The same pitch-class preference that picks the MIDI chord
                # picks which resonant modes to drive, so the pattern in the
                # dish and the notes coming out are two expressions of one
                # decision. The conductor gates itself on the settling time, so
                # asking every frame is safe — it changes when the water is
                # ready, not when the beat says so.
                if dish_conductor.enabled and not lean:
                    # "Water leads" retunes the drive; the learner owns it.
                    if dish_conductor.update(harmonic.last_pcs,
                                             max(1e-3, dt_frame),
                                             want_change=True):
                        state["freq"] = driver.freq
                        controller_freq = driver.freq
            elif args.midi_mode == "loops":
                # The β₁ cells conduct: each loop (circle) is a sustained voice.
                loop_conductor.update(tracked_h1, max(1e-3, dt_frame))
            elif args.midi_mode == "node":
                voicer.update_nodes(tracked_h0, tracked_h1)
            elif args.midi_mode == "chord":
                # Diatonic-grammar mode: the water picks a chord's *function*.
                composer.update(dl.get("regularity", 0.0),
                                dl.get("n_triangles", 0),
                                dl.get("points"),
                                stats.get("n1", 0), energy)
            else:
                # geo mode: the water's inscribed geometry IS the chord. Prefer
                # the dense geoCanvas vertices (match the visible hypergraph);
                # fall back to the Delaunay H0 cloud when cripser is absent.
                if tracked_h0:
                    verts = [(t["sx"], t["sy"], t.get("normP", 0.5))
                             for t in tracked_h0]
                else:
                    pts = dl.get("points")
                    verts = ([(float(p[0]), float(p[1]), 1.0) for p in pts]
                             if pts is not None and len(pts) else [])
                geo_composer.update(verts, dl.get("regularity", 0.0),
                                    dl.get("n_triangles", 0), energy)

            # Leaving oscillators mode → release its notes (the carrier drive
            # returns to the finder's control automatically).
            if args.midi_mode != "oscillators" and osc_field.held:
                osc_field.all_off()

            if new_tda:
                if not second.active:
                    hg_mem.observe(state["freq"], amp, scorer.score,
                                   stats.get("delaunay", {}), stats.get("n1", 0))
                # Offered every frame; the tuner ignores it unless it is inside
                # a sampling window, so settle frames never reach a class.
                if tuner is not None:
                    tuner.sample(stats)
                if word_tuner is not None:
                    word_tuner.sample(stats)
                if pulse is not None:
                    pulse.sample(stats)
            if not second.active and settled() and not controller.not_found and not lock_recorded:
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
            if args.auto and voicer is not None \
                    and not second.active \
                    and not dish_conductor.enabled and not music_leads \
                    and tuner is None and word_tuner is None and pulse is None \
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
            if display.returns_on.get():
                _side = min(PW, PH)
                _ret = cycle_view.render(_side)
                _ret_img = Image.new("RGB", (PW, PH), (18, 18, 30))
                if _ret is not None:
                    _ret_img.paste(Image.fromarray(_ret), ((PW - _side) // 2, (PH - _side) // 2))
                ImageDraw.Draw(_ret_img).text((6, 4), cycle_view.status() or "",
                                              fill=(200, 205, 225), font=_hg_font(11))
                display._set_img(display.lbl_mask, _ret_img)
            elif display.web_on.get() and web_crop is not None:
                # The crop is square: fit it in the panel at its own shape
                # (it was stretched to the camera's 16:9 into an oval).
                _side = min(PW, PH)
                _web_img = Image.new("RGB", (PW, PH), (18, 18, 30))
                _web_img.paste(Image.fromarray(organisation.render(web_crop)).resize(
                    (_side, _side), Image.Resampling.NEAREST), ((PW - _side) // 2, (PH - _side) // 2))
                display._set_img(display.lbl_mask, _web_img)
            display._organisation.set(
                analysis.status() if (analysis.latest is not None or analysis.error is not None)
                else mode_view.status(float(driver.freq)))
            display._kinds.set(kinds_view.status())
            display._relations.set(relations.status())
            # The dish's divergence (the Masked panel's Flow view), every
            # frame whether the view is on or not: the [DIV] readings are
            # taken from it. Shown only while the Flow switch is on.
            if HAVE_FLOW_VIEW:
                _fxv = orig_w / PW
                _side = max(int(2 * r_d * _fxv), 16)
                _fcrop = cv2.getRectSubPix(gray, (_side, _side), (cx_d * _fxv, cy_d * _fxv))
                if _flow_reader is None:
                    _flow_reader = FlowReader(size=160, window_s=1.0)
                _flow_reader.update(_fcrop, max(dt_frame, 1e-3))
                _div_reading.update(_flow_reader.div, t0)
                if display.flow_on.get():
                    display.show_flow(render_flow_panel(disp, _flow_reader, cx_d, cy_d, r_d,
                                                        arrows=display.flow_arrows.get()))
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
                # The green line is what has been measured and proved, not where
                # the search is heading. Strategies with no such idea show theirs.
                _proved = getattr(controller, "confirmed_best", False)
                display.show_chart(render_stability_chart(
                    controller.results, controller.current_amp,
                    scorer.score,
                    controller.best_amp if _proved is False else (_proved[0] if _proved else None),
                    controller.best_score, controller.found, PW, PH,
                    not_found=controller.not_found))
                t_chart = now

            if now - t_hg >= HG_DT:
                display.show_ranking(render_freq_ranking(
                    hg_mem, state["freq"], PW, display.rank_h))
                t_hg = now

            if lean and hasattr(controller, "panel_state") and (
                    now - t_panel >= HG_DT
                    or (now - t_panel >= PANEL_DT and frame_spare > panel_cost)):
                _pt = time.perf_counter()
                _st = controller.panel_state()
                _st["divergence"] = _div_reading.now if _div_reading is not None else None
                if _st.get("kind") == "slime":
                    display.show_hypergraph(render_slime_panel(_st, PW, PW))
                else:
                    panel_img, panel_st = render_learner_panel(_st, PW, PW), _st
                    if panel_st.get("motion_x") is None:
                        display.show_hypergraph(panel_img)
                t_panel = now
                panel_rate.mark(time.time())
                panel_cost += 0.2 * (time.perf_counter() - _pt - panel_cost)

            # The bars move every frame, over the slower panel behind them. They
            # read the same things the learner reads; it still decides on answers.
            _live = controller.live_teacher(scorer.score) \
                if panel_img is not None and panel_st.get("motion_x") is not None \
                and hasattr(controller, "live_teacher") else None
            if _live is not None:
                _note = _live[3]
                if features_now is not None:
                    _note += f"   features {features_now:.0f}" + (
                        f" (silent {features_silent:.0f})" if features_silent is not None else "")
                display.show_hypergraph(live_learner_panel(panel_img, _live[:3] + (_note,), panel_st))
                bars_rate.mark(time.time())

            # Neural readout strip — the random recurrent net's live inference.
            # (Drawn in lean mode too: it is the harmony network's own panel,
            # not the hypergraph canvas, and it costs one small image.)
            # With no harmony it is one line of text, so once is enough.
            _neural_on = args.midi_mode == "harmony"
            if display.water_neurons.visible:
                pass
            elif _neural_on:
                if now - t_neural >= NEURAL_DT:
                    display.show_neural(render_neural_panel(harmonic, display.neural_w, display.neural_h))
                    t_neural = now
            elif now - t_neural >= 0.25:
                # Without the harmony network this panel shows the vision
                # (live_fit.py): the camera, the water's redraw from the
                # equation it fitted, and the equation, four times a second.
                display.show_neural(render_vision_panel(vision, display.neural_w, display.neural_h))
                t_neural = now

            # The website draws these graphs itself from the numbers (no pictures):
            # a snapshot once a second, written out by Display._publish_panels.
            if now - t_web >= 1.0:
                t_web = now
                try:
                    display._web = web_snapshot(controller, scorer, stats, smooth if new_tda or display._web is None else None, tda_mask,
                                                hg_mem, state["freq"], _live, panel_st, vision,
                                                old=display._web,
                                                neurons=getattr(display, "water_neurons", None), relations=relations)
                except Exception as _e:
                    if not display._web_err:
                        print(f"  [WEB] graphs: {_e}")
                    display._web_err = True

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
            midi_str = ""
            if args.music and (args.midi_mode == "harmony" or voicer.synth is not None
                               or (args.midi and voicer.enabled)):
                if args.midi_mode == "oscillators":
                    midi_str = (f"  ♪ {len(osc_field.held)} osc  "
                                f"consonance={osc_field.consonance:.2f}  "
                                f"amp×{osc_field.amp_mod:.2f}")
                elif args.midi_mode == "harmony":
                    mo = ""
                    if harmonic.motif_on and harmonic.motif.melody:
                        mel = " ".join(_NOTE_NAMES[x] for x in harmonic.motif.melody)
                        mo = (f"  |  {'THEME' if harmonic.motif.recalled else 'var'} "
                              f"{mel}")
                    em = ""
                    if harmonic.emotion.enabled:
                        e = harmonic.emotion
                        em = (f"  [{e.section_name} v{e.valence:+.2f} "
                              f"a{e.arousal:.2f}"
                              + (f" {e.cadence}!" if e.cadence else "") + "]")
                    cx = ""
                    if harmonic.codex is not None and harmonic.codex.n_states:
                        c = harmonic.codex
                        cx = (f"  [codex {c.n_states} forms/"
                              f"{c.n_transitions} paths"
                              + (f" {harmonic._morph_id}" if harmonic._morph_id
                                 else "")
                              + (f" recall {harmonic.codex_recall:.2f}"
                                 if harmonic.codex_recall > 0 else "")
                              + (f" ΔW {harmonic.net.weight_drift:.3f}"
                                 if harmonic.net.plasticity > 0 else "") + "]")
                    dw = ""
                    if dish_conductor.enabled:
                        dw = (f"  [WATER LEADS {dish_conductor.label} "
                              f"#{dish_conductor.changes}]")
                    elif music_leads:
                        _dn = controller.dial_note
                        dw = (f"  [WATER LEADS {controller_freq:.0f}Hz"
                              + (f" + {_dn:.0f}Hz ask +{(controller.dial_target or 0) * 100:.0f}% "
                                 f"{controller.dial_phase}" if _dn else " (finding the hold)")
                              + f" t{harmony_ask.tension or 0.0:.2f} #{harmony_ask.changes}]")
                    midi_str = (f"  ♪ {harmonic.label}  "
                                f"{harmonic.sounding}v  "
                                f"{harmonic.bpm:.0f}bpm{em}{dw}{cx}{mo}")
                elif args.midi_mode == "loops":
                    midi_str = f"  ♪ {loop_conductor.sounding} loop-voices"
                elif args.midi_mode == "geo":
                    midi_str = (f"  ♪ {geo_composer.label} "
                                f"E={geo_composer.evenness:.2f} "
                                f"n={geo_composer.fold}")
                elif args.midi_mode == "chord":
                    midi_str = (f"  ♪ {composer.roman} "
                                f"(tens={composer.tension_target:.2f})")
                else:
                    midi_str = f"  ♪ {len(voicer._active)} voices"
            _proved = getattr(controller, "confirmed_best", False)
            _best_str = (f"{controller.best_amp:.3f}" if _proved is False
                         else f"{_proved[0]:.3f}" if _proved else "none confirmed")
            display.set_status(
                f"{cur_freq:.0f}Hz  amp={amp:.3f}  [{state_str}]  "
                f"H0={stats.get('n0',0)}  H1={stats.get('n1',0)}  "
                f"reg={del_r:.3f}  life={scorer.mean_lifespan:.3f}  "
                f"jit={scorer.mean_jitter:.1f}  "
                f"score={scorer.score:.4f}  best={_best_str}"
                f"{midi_str}")

            # Dedicated MIDI readout in the top bar, so it's obvious whether MIDI
            # is live and what notes are going out.
            if voicer.synth is None:
                synth_status = "Synth off"
            elif not args.music:
                synth_status = "Synth enabled, but Music is off"
            elif args.midi_mode in ("chord", "geo", "node"):
                synth_status = "This mode only plays MIDI. Choose loops or harmony for the internal synth."
            elif ear.into_water and music_dialing:
                phase = controller.dial_phase
                reason = {"WAIT": "waiting for the carrier to hold; music muted",
                          "BASE": "measuring carrier alone; music muted",
                          "PROBE": "playing one test note; other music muted"}.get(phase, phase)
                synth_status = (f"Tuning {controller.dial_note:.1f} Hz: {reason}"
                                f" | test amplitude {controller.dial_note_amp:.4f}")
            elif ear.into_water and float(getattr(driver, "amp", 0.0)) <= 1e-6:
                synth_status = "Carrier stopped: music output muted. Start Find Resonance."
            elif ear.into_water:
                synth_status = (f"Synth: {len(ear.sounding)} voices | music output peak "
                                f"{getattr(driver, 'music_peak', 0.0):.4f}"
                                + (f" | {len(music_levels)} notes calibrated" if music_tuned else " | manual amplitude"))
            else:
                synth_status = f"Synth: {len(ear.sounding)} voices on {ear.device_name}"
            display._synth_status.set(synth_status)
            _ear_str = "  + Internal" if voicer.synth is not None else ""
            if voicer.synth is not None and voicer.synth.into_water:
                _ear_str = (f"  + INTO THE WATER music {getattr(driver, 'music_peak', 0.0):.3f}"
                            f" / output {getattr(driver, 'out_peak', 0.0):.3f}"
                            + (f"  tuning {controller.dial_note:.1f}Hz {controller.dial_phase}"
                               f" +{(controller.dial_target or 0) * 100:.0f}%" if music_dialing
                               else f"  {ear.tuned_sounding} tuned notes" if music_tuned
                               else "  by hand"))
            elif voicer.synth is not None and voicer.synth.virtual_output:
                _ear_str += " (software output: is the water's output in it?)"
            if not args.midi:
                display.set_midi_status("MIDI: off (--no-midi)" + _ear_str)
            elif not HAVE_MIDI:
                display.set_midi_status("MIDI: mido not installed" + _ear_str)
            elif not voicer.enabled:
                display.set_midi_status("MIDI: no port — see console" + _ear_str)
            else:
                if args.midi_mode == "oscillators":
                    cur = list(osc_field.held.values())
                elif args.midi_mode == "loops":
                    cur = list(loop_conductor._active.values())
                elif args.midi_mode == "harmony":
                    cur = list(harmonic._active.values())
                elif args.midi_mode == "geo":
                    cur = geo_composer.current_notes
                elif args.midi_mode == "chord":
                    cur = composer.current_notes
                else:
                    cur = [n for (n, _c) in voicer._active.values()]
                # Cap the note list rather than letting the whole line get
                # truncated, so the mode and Just/MPE flag never fall off the
                # end when a lot of voices are sounding.
                shown = sorted(cur)[:8]
                names = (" ".join(_NOTE_NAMES[int(n) % 12] for n in shown)
                         + ("+" if len(cur) > len(shown) else "")) if cur else "—"
                mpe = " · Just" if voicer.just else ""
                display.set_midi_status(
                    f"MIDI ▶ {args.midi_mode} · {len(cur)}♪ {names}{mpe}{_ear_str}")

            _wall = time.time()
            frame_rate.mark(_wall)
            _shot = stats.get("captured_t")
            display._monitor.set(
                f"Monitoring {frame_rate.rate(_wall):4.1f} fps"
                + (f"  |  motion {live_motion * 100:3.0f}%" if live_motion is not None else "")
                + (f"  |  change over {MORPH_SECONDS:.0f} s {live_morph * 100:3.0f}%" if live_morph is not None else "")
                + f"  |  topology {topo_rate.rate(_wall):4.1f}/s"
                + (f", latest {_wall - _shot:4.2f} s old" if _shot else "")
                + (f"  |  bars {bars_rate.rate(_wall):4.1f}/s  |  panel {panel_rate.rate(_wall):4.1f}/s"
                   if lean else ""))

            # Keep running so user can see the stable pattern or change freq
            spent = time.perf_counter() - t0
            remaining = (1.0 / 30.0) - spent
            frame_spare = remaining
            if remaining > 0.001:
                time.sleep(remaining)

    except KeyboardInterrupt:
        print("\n  Interrupted.")
    finally:
        driver.stop()
        relations.close()
        if control is not None:
            control.close()
        composer.all_off()
        geo_composer.all_off()
        loop_conductor.all_off()
        osc_field.all_off()
        harmonic.all_off()
        voicer.close()
        ear.stop()
        worker.stop()
        cap.release()
        if amp_log is not None:
            amp_log.close()
        if recorder is not None:
            recorder.close()
        if live_rec is not None:
            live_rec.close()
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

    if pulse is not None and pulse.steps:
        print(f"\n{'='*74}")
        print("  PULSE PROBE -- the dish as a reservoir")
        print(f"{'='*74}")
        print(dish_time.format_report(pulse, max_lag=args.pulse_lag))
        try:
            pulse.save(args.pulse_out)
            print(f"\n    full result -> {args.pulse_out}")
        except Exception as e:
            print(f"    [!] could not write {args.pulse_out}: {e}")
        print(f"{'='*74}\n")

    if word_tuner is not None and any(st.cand.n_samples()
                                      for st in word_tuner.states):
        print(f"\n{'='*74}")
        print("  HELLO WORLD -- a word written into water and read back")
        print(f"{'='*74}")
        print(dish_word.format_report(word_tuner))
        try:
            word_tuner.save(args.hello_out)
            print(f"\n    full result -> {args.hello_out}")
        except Exception as e:
            print(f"    [!] could not write {args.hello_out}: {e}")
        print(f"{'='*74}\n")

    # ── Bit tuner results. Printed before the hypergraph summary because it
    # is the answer to the question that was asked, and a 40-minute run should
    # not bury it under a frequency table.
    if tuner is not None and any(c.n_samples() for c in tuner.cands):
        print(f"\n{'='*74}")
        print("  BIT TUNE -- which pair of frequencies can hold a 1 and a 0")
        print(f"{'='*74}")
        for c in tuner.cands:
            print(f"    {c.freq:>6.1f}Hz  amp {c.amp if c.amp else 0:.3f}  "
                  f"{len(c.visits)} visits, {c.n_samples()} frames")
        print()
        print(bit_tuner.format_ranking(tuner, n=8))
        best = tuner.ranking(1)
        if best:
            b = best[0]
            ch = b["best"]
            print(f"\n  RECOMMENDATION")
            print(f"    0  ->  {b['zero_hz']:.1f} Hz at amp {b['zero_amp']:.3f}")
            print(f"    1  ->  {b['one_hz']:.1f} Hz at amp {b['one_amp']:.3f}")
            print(f"    read {ch['channel']}, decide 1 when it exceeds "
                  f"{ch['threshold']:.3g}")
            print(f"    d' = {ch['d_prime']:.2f}  ->  expected bit error "
                  f"{ch['ber']*100:.2f}%")
            if ch["d_prime"] < 2.0:
                print("    [!] d' below 2 is not a usable bit -- more than 16% "
                      "of reads will be wrong. Try further-apart candidates, "
                      "or a longer dwell to cut frame noise.")
        # Where the variance lives decides whether the threshold can be burned
        # in once or has to be recalibrated every session.
        dr = [d for d in tuner.drift_report() if d["channel"] == "n1"]
        if dr:
            worst = max(dr, key=lambda d: d["drift_share"])
            print(f"\n    drift: at {worst['freq']:.0f}Hz, "
                  f"{worst['drift_share']*100:.0f}% of H1 variance is BETWEEN "
                  f"visits, not within them.")
            if worst["drift_share"] > 0.5:
                print("           the rig moves between runs -- recalibrate the "
                      "threshold each session rather than hard-coding it.")
        try:
            tuner.save(args.bit_out)
            print(f"\n    full result -> {args.bit_out}")
        except Exception as e:
            print(f"    [!] could not write {args.bit_out}: {e}")
        print(f"{'='*74}\n")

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

    p.add_argument("--autostart", action="store_true",
                   help="Start the carrier search immediately (default: wait for Find Resonance)")
    p.add_argument("--freq", type=float, default=120.0,
                   help="Drive frequency in Hz (default 120)")
    p.add_argument("--cam", type=int, default=None,
                   help="Camera index (omit for picker)")

    n = p.add_argument_group("Untrained detector")
    n.add_argument("--no-reservoir", dest="reservoir", action="store_false",
                   help="Turn OFF the untrained reservoir detector. On by\n"
                        "default: it costs 0.06 ms a frame, measures only,\n"
                        "and never touches the drive.")
    n.set_defaults(reservoir=True)

    r = p.add_argument_group("Recording")
    r.add_argument("--barcode-log", default=None,
                   help="Opt in to a full barcode JSONL file. Off by default.")
    r.add_argument("--second-tone-log", default=None,
                   help="Opt in to a second-tone JSONL file. Off by default.")
    r.add_argument("--control-port", type=int, default=8775,      # 8765 is taken by a Claude app helper (2026-12-09)
                   help="Remote control for programs on this Mac (rig.py): 127.0.0.1\n"
                        "only, token in ~/.cymagic/control.json. 0 turns it off.")
    r.add_argument("--console-log", default="~/Downloads/cymagic_finder.log",
                   help="What the app prints, also written to this file. Small:\n"
                        "overwritten each launch (default %(default)s).\n"
                        "Use --console-log '' to turn it off.")
    r.add_argument("--record", type=str, default=None, metavar="DIR",
                   help="Dump every dish frame + the finder's per-frame\n"
                        "numbers to DIR (frames.u8 + frames.csv). Appends,\n"
                        "so repeated runs build one dataset. ~1 GB/hour.")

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
    a.add_argument("--slime", action="store_true",
                   help="Slime mold instead of the network: a body of tubes over\n"
                        "the amplitude axis, each thickening when the water feeds\n"
                        "it there (a still, fully formed pattern) and thinning\n"
                        "when it does not. The drive sits where the body is\n"
                        "thick. No gradient; the body persists in --body.")
    a.add_argument("--body", type=str, default=None,
                   help="Where --slime keeps its body, per frequency. Default\n"
                        "~/Downloads/cymagic_slime_body.json.")
    a.add_argument("--saved-memory", action=argparse.BooleanOptionalAction, default=False,
                   help="Let the tuner read and write its saved map, dish map,\n"
                        "codex, weights and note dials. Off by default: it uses\n"
                        "this visit's physical results only, and the files stay\n"
                        "as they are.")
    a.add_argument("--map", type=str, default=None,
                   help="Persistent resonance map (JSONL of every settled\n"
                        "answer) used by --nudge. Default\n"
                        "~/Downloads/cymagic_resonance_map.jsonl.")
    a.add_argument("--policy", type=str, default=None,
                   help="Where --nudge keeps its learned weights. Default\n"
                        "~/Downloads/cymagic_nudge_policy.npz.")
    a.add_argument("--lattice", action="store_true",
                   help="Let the cripser lattice network JUDGE stillness for the\n"
                        "learner (which cells stayed, which tubes between them\n"
                        "held). Off: it is measured and logged only, and image\n"
                        "activity judges.")
    a.add_argument("--note-dials", type=str, default=None,
                   help="Where the dial remembers each note's effect on each held "
                        "wave (level -> extra motion). Default "
                        "~/Downloads/cymagic_note_dials.json.")
    a.add_argument("--geometry-log", type=str, default=None,
                   help="Where the dish-size readout logs one row per answer:\n"
                        "cells, their spacing, the mask radius, the Faraday\n"
                        "wavelength and the radius they imply. Appended across\n"
                        "sessions. Off by default; supply a path to enable.")
    a.add_argument("--depth-mm", type=float, default=None,
                   help="Water depth for the Faraday wavelength (mm). Default:\n"
                        "deep water, within a few percent at 45 Hz and up for\n"
                        "anything past ~3 mm.")
    a.add_argument("--dish-map", type=str, default=None,
                   help="Where the learner keeps its map of the dish: the food\n"
                        "at each amplitude, per frequency, refined by every\n"
                        "answer. Default ~/Downloads/cymagic_dish_map.json.")
    a.add_argument("--amp-codex", type=str, default=None,
                   help="Where --nudge keeps its amplitude codex: one remembered\n"
                        "number per frequency (the balanced amplitude, as a\n"
                        "running average), held once the answers agree. Default\n"
                        "~/Downloads/cymagic_amp_codex.json. (The harmony\n"
                        "codex of --codex-file is a different thing.)")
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
    p.add_argument("--audio-block", type=int, default=4096,
                   help="Audio block size in frames (default 4096 = 93 ms at\n"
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
    a.add_argument("--scan-musical", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Search a JUST-INTONATION LATTICE instead of a linear\n"
                        "sweep. Auto Scan steps through frequencies that are in\n"
                        "simple ratios (3:2, 5:4, 4:3 ...) with the tonic, and\n"
                        "Auto-learn only proposes those too — so every resonance\n"
                        "found is in tune with every other one and the profile\n"
                        "becomes a playable scale. Narrower than a linear sweep:\n"
                        "a strong mode between grid points will be missed, so\n"
                        "survey an unfamiliar dish linearly first.")
    a.add_argument("--scan-tonic", type=float, default=0.0,
                   help="Hz the musical lattice is built on (default 0 = use the\n"
                        "dish's own strongest measured mode, so the scale sits\n"
                        "on a frequency this water already likes).")
    a.add_argument("--scan-dwell", type=float, default=4.0,
                   help="Seconds to hold a locked result on screen before\n"
                        "Auto Scan hops to the next frequency (default 4)")
    a.add_argument("--locks", type=str, default=None,
                   help="CSV every lock is APPENDED to as it happens, so a\n"
                        "sweep survives closing the app (default locks.csv;\n"
                        "locks_geometry_v1.csv with --score-mode geometry)")
    a.add_argument("--dish", type=str, default="",
                   help="Label written into the locks CSV, e.g. big/med/small\n"
                        "or a diameter in inches — keeps dish sweeps apart")
    a.add_argument("--log-curve", type=str, default=None,
                   help="Write a CSV of amp,H1,score,phase each frame to this\n"
                        "path — use it to see exactly where the pattern is.")

    m = p.add_argument_group("Hypergraph MIDI")
    m.add_argument("--music", action=argparse.BooleanOptionalAction, default=False,
                   help="Run the music at all. ON by default. --no-music stops\n"
                        "the harmony thinking and Water leads asking; --no-midi\n"
                        "only stops notes leaving on the MIDI port.")
    m.add_argument("--internal", action=argparse.BooleanOptionalAction, default=False,
                   help="Play the music on the built-in synth, as well as MIDI,\n"
                        "into the water unless --ear-device says otherwise. The\n"
                        "learner tunes each note to the perturb %. OFF by default.")
    m.add_argument("--ear-device", type=str, default=None,
                   help="A separate output to monitor the synth on instead of\n"
                        "the water, by name fragment. Naming the drive's own\n"
                        "output means the water.")
    m.add_argument("--ear-volume", type=float, default=0.25,
                   help="The music's amp when set by hand, in the carrier's\n"
                        "units (default 0.25).")
    m.add_argument("--midi", action=argparse.BooleanOptionalAction, default=False,
                   help="Voice the live hypergraph out a virtual MIDI port —\n"
                        "each H0 peak becomes a sustained note (pitch from its\n"
                        "position, velocity from persistence), H1 loops a lower\n"
                        "drone. Connect a synth/DAW to the port to hear it.\n"
                        "ON by default (so right-click/double-click run makes\n"
                        "MIDI); pass --no-midi to disable.")
    m.add_argument("--midi-port", type=str, default=HypergraphVoicer.VIRTUAL,
                   help="Where to send MIDI. If the name matches an EXISTING\n"
                        "output port it connects straight to it — use this for a\n"
                        "hardware interface (e.g. \"AudioBox USB 96\" feeding a\n"
                        "DIN synth), which cannot subscribe to a virtual port.\n"
                        "Anything else is created as a virtual port for DAWs and\n"
                        "soft synths to subscribe to (the default). Also a live\n"
                        "dropdown in the MUSIC strip, labelled Out.")
    m.add_argument("--dish-lead", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="WATER LEADS. Compose by retuning the dish itself: the\n"
                        "harmony picks which measured resonant modes to drive,\n"
                        "so a chord change re-forms the standing wave instead of\n"
                        "just changing notes over it. Modes are 28-120 Hz, which\n"
                        "IS the bass register, so driving them sounds the chord\n"
                        "as well as forming it. Takes the carrier over from the\n"
                        "finder: Auto Scan and Auto-learn are suspended while it\n"
                        "runs. Needs a measured rig profile. harmony mode only.\n"
                        "With the Learn strategy the harmony ASKS instead: the\n"
                        "chord's root becomes the carrier (held by the learner at\n"
                        "its goal, one per dwell), the interval it wants most is\n"
                        "dialed in beside it, and the chord's tension sets how\n"
                        "much that note may perturb the wave (up to the perturb\n"
                        "entry). Modes come from the dish map.")
    m.add_argument("--dish-voices", type=int, default=2,
                   help="How many resonant modes to drive at once when the water\n"
                        "leads (default 2 — a physical interval). Their patterns\n"
                        "superpose in the dish; amplitudes are shared so the sum\n"
                        "cannot clip.")
    m.add_argument("--dish-settle", type=float, default=6.0,
                   help="Seconds a driven pattern is held before it may change\n"
                        "(default 6). This is physics, not taste: water needs\n"
                        "seconds to give up one standing wave and build the\n"
                        "next, so this is a floor on harmonic rhythm.")
    m.add_argument("--plasticity", type=float, default=0.25,
                   help="harmony mode: how fast the recurrent network rewrites\n"
                        "its OWN weights as it plays, 0..1 (default 0.25).\n"
                        "Connections between units that fire together\n"
                        "strengthen, and what is sounding feeds back in as\n"
                        "input, so the network responds to itself as well as to\n"
                        "the water. 0 = frozen random weights (the original\n"
                        "untrained reservoir, restored exactly).")
    m.add_argument("--codex", type=float, default=0.4,
                   help="harmony mode: how much the morphological codex steers\n"
                        "the harmony, 0..1 (default 0.4). The codex is a census\n"
                        "of the dish's FORMS: what each one has sounded like,\n"
                        "and what tends to follow it. 0 = ignore it (it still\n"
                        "records). See --codex-file.")
    m.add_argument("--codex-file", type=str, default=None,
                   help="Where the codex is kept (default\n"
                        "~/Downloads/cymagic_morph_codex.json). It accumulates\n"
                        "across sessions, so a dish that has been run before\n"
                        "starts already knowing its own vocabulary.")
    m.add_argument("--harmony-drift", type=float, default=0.35,
                   help="harmony mode: how fast the reservoir's internal state\n"
                        "evolves, 0..1 (default 0.35). 0 = nearly locked to the\n"
                        "water, 1 = restless. This is what keeps a STILL standing\n"
                        "wave developing instead of repeating one chord.")
    m.add_argument("--harmony-novelty", type=float, default=0.5,
                   help="harmony mode: how hard it avoids pitch classes it just\n"
                        "played, 0..1 (default 0.5) — the anti-repetition term.")
    m.add_argument("--emotion", action=argparse.BooleanOptionalAction, default=True,
                   help="harmony mode: emotional narrative arc. Valence/arousal\n"
                        "(the circumplex model) drive mode, tempo, register and\n"
                        "density, with cadences closing each section. ON by\n"
                        "default.")
    m.add_argument("--emotion-blend", type=float, default=0.5,
                   help="0 = the WATER sets the mood (regularity->valence,\n"
                        "agitation->arousal); 1 = follow the composed arc\n"
                        "(settle, build, peak, resolve). Default 0.5.")
    m.add_argument("--emotion-secs", type=float, default=45.0,
                   help="Seconds per section of the arc (default 45, so a full\n"
                        "four-section story runs about three minutes).")
    m.add_argument("--motif", action=argparse.BooleanOptionalAction, default=True,
                   help="harmony mode: melodic layer over the chord bed. The\n"
                        "standing wave's node constellation spells a phrase whose\n"
                        "alphabet is the live chord (so it is in tune by\n"
                        "construction); returning cymatic states bring their\n"
                        "themes back. ON by default.")
    m.add_argument("--motif-len", type=int, default=8,
                   help="motif: notes per phrase (default 8).")
    m.add_argument("--motif-div", type=float, default=2.0,
                   help="Notes (beats) per chord (default 2, so an 8-note phrase\n"
                        "arcs over four chords). With --bpm setting the note\n"
                        "rate, this is what sets how long a chord lasts:\n"
                        "chord seconds = 60 / bpm * this.")
    m.add_argument("--motif-vary", type=float, default=0.35,
                   help="motif: how far the reservoir mutates the theme between\n"
                        "statements, 0..1 (default 0.35).")
    m.add_argument("--motif-recall", type=float, default=0.25,
                   help="motif: how close a cymatic state must be to a\n"
                        "remembered one to bring its theme back (default 0.25;\n"
                        "higher = recalls more readily).")
    m.add_argument("--harmony-tempo", type=float, default=0.5,
                   help="harmony mode: how much the water's motion sets the\n"
                        "tempo, -1..1 (default 0.5). Positive = a STILL dish runs\n"
                        "fast and churn slows down; negative = the inverse;\n"
                        "0 = fixed clock. The swing is symmetric around --bpm,\n"
                        "so the AVERAGE tempo stays the BPM you asked for; at\n"
                        "1.0 it reaches 2.2x either way.")
    m.add_argument("--harmony-key-gravity", type=float, default=0.4,
                   help="harmony mode: 0 = free modulation through all 12 roots,\n"
                        "1 = stays in the key set by --harmony (default 0.4).")
    m.add_argument("--midi-mode",
                   choices=["loops", "harmony", "oscillators", "geo", "chord",
                            "node"],
                   default="loops",
                   help="loops = the β₁ cells (the circles in the hypergraph)\n"
                        "conduct: each enclosed loop holds a sustained voice\n"
                        "(default). harmony = neural harmonic voicer: an untrained\n"
                        "reservoir with evolving state picks consonant chords, so a\n"
                        "STILL standing wave keeps developing instead of repeating\n"
                        "the same notes. oscillators = PHYSICAL loop on a single steady\n"
                        "carrier (the resonance freq): nodes are coupled oscillators\n"
                        "that pull each other to consonance (message passing = the\n"
                        "music) while the network modulates the carrier's amplitude.\n"
                        "geo = inscribed shape is the chord. chord = diatonic\n"
                        "grammar. node = one note per vertex.")
    m.add_argument("--osc-coupling", type=float, default=0.25,
                   help="oscillators mode: how hard neighbours pull each other's\n"
                        "frequency toward consonance (default 0.25).")
    m.add_argument("--osc-transpose", type=int, default=24,
                   help="oscillators mode: semitones to transpose the drive-band\n"
                        "tones up into the audible register (default 24).")
    m.add_argument("--just", action=argparse.BooleanOptionalAction, default=True,
                   help="Just intonation over MPE: each voice on its own member\n"
                        "channel (2..16) with pitch bend for pure ratios. Put the\n"
                        "synth in MPE mode. ON by default; --no-just = one channel,\n"
                        "equal temperament.")
    m.add_argument("--bend-range", type=float, default=48.0,
                   help="MPE member-channel pitch-bend range in semitones — must\n"
                        "match the synth (Animoog Z default 48).")
    m.add_argument("--loop-scale", choices=sorted(HypergraphVoicer.SCALES.keys()),
                   default="minor",
                   help="loops mode: scale the cells arpeggiate through (default\n"
                        "minor).")
    m.add_argument("--loop-octaves", type=int, default=3,
                   help="loops mode: octaves the centre->rim radius spans (default 3).")
    m.add_argument("--loop-voices", type=int, default=12,
                   help="loops mode: max simultaneous cell voices (default 12).")
    m.add_argument("--midi-log", type=str, default=None,
                   help="Opt in to a note-event CSV file. Off by default.")
    m.add_argument("--geo-circle", choices=["fifths", "chromatic"],
                   default="fifths",
                   help="geo mode: which circle dish-angle maps onto. fifths =\n"
                        "'rotate the star', neighbours a 5th apart (consonant,\n"
                        "tonal; default). chromatic = neighbours a half-step apart\n"
                        "(dissonant, literal note circle).")
    m.add_argument("--geo-symmetry-thresh", type=float, default=0.75,
                   help="geo mode: shape evenness (0..1) above which a shape is\n"
                        "'liminal' and resolves toward a triad (default 0.75).")
    m.add_argument("--geo-comma", action="store_true",
                   help="geo mode: micro-detune notes along the fifths spiral\n"
                        "(Pythagorean comma) via pitch bend. Off by default.")
    m.add_argument("--harmony", choices=sorted(HarmonyGrammar.MODES.keys()),
                   default="minor",
                   help="Key/mode for chord mode (default minor). The water moves\n"
                        "within this — theory keeps it coherent.")
    m.add_argument("--midi-tonic", type=int, default=45,
                   help="Tonic MIDI note for chord mode (default 45 = A2).")
    m.add_argument("--midi-register", type=int, default=60,
                   help="Register centre chords voice around (default 60 = C4).")
    m.add_argument("--bpm", type=float, default=72.0,
                   help="MASTER TEMPO, in beats (melody notes) per minute\n"
                        "(default 72; 3..240). Everything derives from this:\n"
                        "one beat = one melody note, a chord lasts --motif-div\n"
                        "beats, note hold is a fraction of a beat, and it is\n"
                        "the step clock of chord/geo modes too. Water and the\n"
                        "emotional arc swing around it symmetrically, so this\n"
                        "is the average tempo, not a floor.")
    m.add_argument("--midi-responsiveness", type=float, default=0.6,
                   help="How hard mesh regularity swings harmonic tension,\n"
                        "0..1 (default 0.6; 0 = ignore the water).")
    m.add_argument("--midi-scale", type=str, default="minor_pentatonic",
                   choices=sorted(HypergraphVoicer.SCALES.keys()),
                   help="Scale the notes are quantized to (default\n"
                        "minor_pentatonic — always consonant).")
    m.add_argument("--midi-root", type=int, default=48,
                   help="Root MIDI note of the H0 layer (default 48 = C3).")
    m.add_argument("--midi-octaves", type=int, default=3,
                   help="How many octaves the dish spans top-to-bottom (default 3).")
    m.add_argument("--midi-channel", type=int, default=1,
                   help="MIDI channel 1-16 for the H0 layer; H1 uses the next\n"
                        "channel (default 1 -> H0 ch1, H1 ch2).")
    m.add_argument("--midi-max-voices", type=int, default=10,
                   help="Max simultaneous notes per layer (default 10).")

    lrn = p.add_argument_group("Analog neural cymatic computer (auto-learn)")
    lrn.add_argument("--auto", action=argparse.BooleanOptionalAction, default=False,
                     help="Autonomously map the dish: the explorer picks a\n"
                          "frequency, seeds the amplitude search from the learned\n"
                          "physics so it locks fast, records the standing wave,\n"
                          "holds it for the dwell (music plays), then moves on —\n"
                          "predict, test, refine across the whole band.")
    lrn.add_argument("--profile", type=str, default=None,
                     help="Persistent rig-profile JSON (freq->resonant amp/score).\n"
                          "Default ~/Downloads/cymagic_rig_profile.json. Improves\n"
                          "across sessions.")
    lrn.add_argument("--explore-dwell", type=float, default=6.0,
                     help="Seconds to hold each mapped resonance so the music\n"
                          "plays before moving on (default 6).")
    lrn.add_argument("--explore-lo", type=float, default=28.0,
                     help="Low end of the frequency band to map (default 28 Hz).")
    lrn.add_argument("--explore-hi", type=float, default=120.0,
                     help="High end of the frequency band to map (default 120 Hz).")

    bt = p.add_argument_group(
        "Bit tuner -- which two frequencies can hold a 1 and a 0")
    bt.add_argument("--bit-tune", action="store_true",
                    help="A/B candidate frequencies and report which PAIR the "
                         "camera can actually tell apart. Unlike a sweep, each "
                         "candidate is visited several times, so the spread "
                         "BETWEEN visits (the thing that made 42Hz read H1=178 "
                         "once and 126 six minutes later) is measured rather "
                         "than assumed away.")
    bt.add_argument("--bit-freqs", type=str, default="",
                    help="comma-separated candidates. Default: the strongest "
                         "locks already in --locks.")
    bt.add_argument("--bit-n", type=int, default=6,
                    help="how many candidates to take from locks.csv (default 6)")
    bt.add_argument("--bit-visits", type=int, default=3,
                    help="times to revisit each candidate. Revisiting is what "
                         "measures drift; one long dwell cannot (default 3)")
    bt.add_argument("--bit-dwell", type=float, default=8.0,
                    help="seconds of sampling per visit (default 8)")
    bt.add_argument("--bit-settle", type=float, default=3.0,
                    help="seconds discarded after each lock, while the water is "
                         "still rearranging (default 3)")
    bt.add_argument("--bit-out", type=str, default="bits.json",
                    help="where to write the full result (default bits.json)")

    hw = p.add_argument_group(
        "Hello world -- write a word into the water and read it back")
    hw.add_argument("--hello", action="store_true",
                    help="Drive every subset of N modes as a CHORD and measure "
                         "what comes back. N oscillators give 2^N states held "
                         "as one superposed field and read in one camera frame "
                         "-- that is the parallelism, and it is why one "
                         "frequency per coordinate is the wrong shape. Reports "
                         "whether the register holds N bits, and whether the "
                         "input->output map has real interaction terms (XOR "
                         "available) or is merely additive (encoder only).")
    hw.add_argument("--hello-modes", type=str, default="",
                    help="comma-separated freqs, or freq:amp pairs. Default: "
                         "the strongest well-separated locks in --locks.")
    hw.add_argument("--hello-n", type=int, default=3,
                    help="how many modes -> 2^N states (default 3 = 8 states)")
    hw.add_argument("--hello-visits", type=int, default=3,
                    help="revisits per word, to measure between-visit drift")
    hw.add_argument("--hello-dwell", type=float, default=8.0,
                    help="seconds sampled per word (default 8)")
    hw.add_argument("--hello-settle", type=float, default=4.0,
                    help="seconds discarded after each chord change, while the "
                         "water rearranges (default 4 -- longer than the bit "
                         "tuner's, because a chord takes longer to settle than "
                         "a retune)")
    hw.add_argument("--hello-out", type=str, default="hello.json")

    pl = p.add_argument_group(
        "Pulse probe -- the dish as a reservoir, not a lookup table")
    pl.add_argument("--pulse", action="store_true",
                    help="Drive a clocked random pulse train and measure what "
                         "the water does with TIME: how fast a pattern forms "
                         "(bit rate), how long it persists (memory horizon), "
                         "how many past symbols a linear readout can recover "
                         "(memory capacity), and whether delayed XOR is "
                         "reachable -- with a control that must fail, since a "
                         "linear map of the input history cannot do XOR.")
    pl.add_argument("--pulse-mode", type=str, default="",
                    help="freq or freq:amp to pulse. Default: strongest lock.")
    pl.add_argument("--pulse-steps", type=int, default=200,
                    help="clock steps per pass (default 200)")
    pl.add_argument("--pulse-step", type=float, default=0.25,
                    help="seconds per step (default 0.25). Floored by the "
                         "camera frame rate and the audio block; the startup "
                         "check says if you have gone below either.")
    pl.add_argument("--pulse-repeats", type=int, default=2,
                    help="passes over the SAME sequence. 2+ is what tests the "
                         "echo state property -- whether the dish is "
                         "reproducible or merely varied (default 2)")
    pl.add_argument("--pulse-duty", type=float, default=1.0,
                    help="fraction of a step the drive is on. <1 makes a true "
                         "impulse and exposes the decay tail (default 1.0)")
    pl.add_argument("--pulse-rich", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="bin the persistence diagram into 32 extra features. "
                         "Memory capacity cannot exceed the feature count, so "
                         "the 5-scalar signature caps the dish at 5 steps "
                         "however rich the water is (default on)")
    pl.add_argument("--pulse-lag", type=int, default=10,
                    help="max lag for the memory-capacity curve (default 10)")
    pl.add_argument("--pulse-out", type=str, default="pulse.json")

    t = p.add_argument_group("TDA")
    t.add_argument("--score-mode", choices=("auto", "geometry", "legacy"), default="auto",
                   help="Auto (default) = legacy, for every strategy.\n"
                        "Geometry (opt-in) rewards persistent structure without\n"
                        "requiring oscillation or lattice uniformity, but on the\n"
                        "real dish it fell as patterns formed (lamp texture\n"
                        "outscores the waves). Geometry uses separate *_geometry_v1\n"
                        "default memory files; explicit paths are used as given\n"
                        "and should contain observations for the selected score.")
    t.add_argument("--sigma", type=float, default=4.0)
    t.add_argument("--min-persistence", type=float, default=0.001)
    t.add_argument("--tda-size", type=int, default=384)
    t.add_argument("--panel-fps", type=float, default=30.0,
                   help="The most often to redraw the learner's panel (default\n"
                        "30). It only uses time the frame has spare, so it never\n"
                        "slows the camera. Changes only the display.")
    t.add_argument("--score-window", type=int, default=20,
                   help="TDA updates the stability score is averaged over; the\n"
                        "learner waits this many per answer (was 30). Shorter is\n"
                        "faster and noisier. Default 20.")

    args = p.parse_args()
    if args.console_log:
        # The log is overwritten each launch: file the last run's first, in
        # runs/ beside the repo, named by when it last wrote (the last 50
        # kept), so any run can be read afterwards without anyone relaying it.
        _log = os.path.expanduser(args.console_log)
        try:
            if os.path.getsize(_log) > 0:
                import shutil, glob as _glob
                _runs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
                os.makedirs(_runs, exist_ok=True)
                _stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(os.path.getmtime(_log)))
                shutil.copy2(_log, os.path.join(_runs, f"finder_{_stamp}.log"))
                for _old in sorted(_glob.glob(os.path.join(_runs, "finder_*.log")))[:-50]:
                    os.remove(_old)
        except OSError:
            pass
        # Share one file handle so stdout/stderr cannot overwrite each other.
        sys.stdout = _Tee(sys.stdout, os.path.expanduser(args.console_log))
        sys.stderr = _Tee(sys.stderr, file=sys.stdout._f)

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
        # Flags on the command line preselect the dialog; the dialog decides.
        pre = ("slime" if args.slime else "learn" if args.nudge
               else "rules" if args.nudge_rules
               else "peak" if args.peak_seek else "ramp")
        if not (args.nudge or args.nudge_rules or args.peak_seek or args.slime):
            pre = "learn"                 # a plain double-click launch learns
        args.cam, args.backend, audio_pick, strat, amp_ceiling = pick_camera(
            args.audio_device, pre, amp_max_default=0.5)
        if audio_pick is not None:
            args.audio_device = audio_pick
            print(f"  Audio out : device [{audio_pick}] (picked in the start dialog)")
        args.nudge = strat == "learn"
        args.nudge_rules = strat == "rules"
        args.slime = strat == "slime"
        args.peak_seek = strat == "peak"
        if strat in ("learn", "rules", "slime"):
            args.amp_max = amp_ceiling
            print(f"  Ceiling   : amp {amp_ceiling:.2f} (splash point, from the start dialog)")
        print(f"  Strategy  : {dict(STRATEGIES)[strat]}")
    else:
        import platform
        args.backend = getattr(cv2, "CAP_MSMF", 0) if platform.system() == "Windows" else 0

    run(args)


class _Tee:
    """Everything printed also lands in a log file, so a run launched from
    Finder (no console to scroll back through) can still be read afterwards
    -- or watched live with `tail -f`."""
    def __init__(self, stream, path=None, file=None):
        self._s = stream
        try:
            self._f = file if file is not None else open(path, "w", buffering=1)
        except Exception:
            self._f = None
    def write(self, s):
        try: self._s.write(s)
        except Exception: pass
        if self._f:
            try: self._f.write(s)
            except Exception: pass
    def flush(self):
        try: self._s.flush()
        except Exception: pass
        if self._f:
            try: self._f.flush()
            except Exception: pass
    def __getattr__(self, name):
        return getattr(self._s, name)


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
            with open(path, "w") as fh:
                fh.write(f"\n{'=' * 70}\n{datetime.datetime.now().isoformat()}\n"
                         f"{'=' * 70}\n{txt}\n")
        except Exception:
            path = "(could not write log)"
        try:
            import tkinter.messagebox as _mb
            _r = tk.Tk(); _r.withdraw()
            _mb.showerror("cymAGIc crashed",
                          f"{txt.strip().splitlines()[-1]}\n\n"
                          f"Latest traceback saved to:\n{path}")
            _r.destroy()
        except Exception:
            pass
        raise
