"""The built-in synth, offline: no audio device is opened or needed.

Renders through EarSynth.render and measures the samples: pitch, fractional
tuning, click-free edges, release, the limiter, voice stealing, Panic. Then
checks the wiring: the voicer fans out to it, MIDI output is unchanged by it,
Send off leaves it playing, and it refuses the drive's output.

    python3 harness/ear_synth_test.py
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "build"))
sys.path.insert(0, os.path.join(HERE, ".."))
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg

SR = 44100
results = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    results.append(bool(ok))


def synth(**k):
    return hg.EarSynth(samplerate=SR, **k)


def render(s, seconds, block=512):
    return np.concatenate([s.render(block) for _ in range(int(seconds * SR / block))])


def peak_hz(x):
    """Strongest frequency, refined by parabolic interpolation on the log peak."""
    w = np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-12
    i = int(np.argmax(w))
    a, b, c = np.log(w[i - 1]), np.log(w[i]), np.log(w[i + 1])
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * SR / len(x)


def cents(f, ref):
    return 1200 * np.log2(f / ref)


print("pitch")
for note, hz in ((69.0, 440.0), (60.0, 261.626), (45.0, 110.0)):
    s = synth(); s.voice_on("a", note, 100)
    f = peak_hz(render(s, 1.0)[4410:])
    check(f"note {note:g} sounds at {hz:g} Hz", abs(cents(f, hz)) < 0.5, f"{f:.3f} Hz")
s = synth(); s.voice_on("a", 69.5, 100)                 # a fractional note is exact
f = peak_hz(render(s, 1.0)[4410:])
check("note 69.5 is exact, no rounding", abs(cents(f, 440 * 2 ** (0.5 / 12))) < 0.5, f"{f:.3f} Hz")
just = hg._just_note_float(76, 69)                      # a just fifth above A4
s = synth(); s.voice_on("a", just, 100)
f = peak_hz(render(s, 1.0)[4410:])
check("a just fifth is 3:2", abs(cents(f, 660.0)) < 0.5, f"{f:.3f} Hz vs 660")

print("edges")
s = synth(); s.voice_on("a", 69.0, 127)
on = render(s, 0.5)
step = float(np.abs(np.diff(on)).max())
sine_step = s.volume * 2 * np.pi * 3 * 440 / SR   # the waveform's own limit
check("attack has no click", step <= sine_step, f"step {step:.4f} <= {sine_step:.4f}")
check("the first sample starts near zero", abs(on[0]) < 0.01, f"{on[0]:.4f}")
s.voice_off("a")
off = render(s, s.RELEASE_S * 0.5)
step = float(np.abs(np.diff(off)).max())
check("release has no click", step <= sine_step, f"step {step:.4f}")
tail = render(s, s.RELEASE_S)
check("release fades to silence", abs(tail[-200:]).max() < 1e-4, f"{abs(tail[-200:]).max():.1e}")
check("a released voice is dropped", s.sounding == [] and s._voices == [])
s = synth(); s.voice_on("a", 69.0, 127); render(s, 0.2)
s.voice_on("a", 72.0, 127)                              # same key, new note
x = render(s, 0.1)
check("re-sounding a key has no click", np.abs(np.diff(x)).max() <= 2 * sine_step,
      f"step {np.abs(np.diff(x)).max():.4f}")
render(s, s.RELEASE_S)
check("re-sounding a key leaves one note", len(s.sounding) == 1, f"{len(s.sounding)} voices")

print("mixing")
s = synth(volume=0.5)
for i in range(40):
    s.voice_on(("v", i), 36 + i, 127)
x = render(s, 1.0)
check("forty loud voices stay under the volume", np.abs(x).max() <= 0.5, f"peak {np.abs(x).max():.4f}")
check("the voice count is capped", len(s._voices) <= s.MAX_VOICES, f"{len(s._voices)} voices")
s = synth(volume=0.5)
s.voice_on("a", 69.0, 127)
x = render(s, 0.5)[4410:]
check("one full note reaches the amp it was given", 0.35 < np.abs(x).max() <= 0.5, f"peak {np.abs(x).max():.4f}")
s = synth(); s.voice_on("a", 127.0, 127)
x = render(s, 1.0)[4410:]
w = np.abs(np.fft.rfft(x * np.hanning(len(x))))
fund = np.argmax(w)
check("a top note skips harmonics past Nyquist",
      abs(fund * SR / len(x) - s.note_hz(127)) < 5 and w[:fund // 2].max() < 0.01 * w[fund],
      f"{fund * SR / len(x):.0f} Hz")

print("panic")
s = synth()
for i in range(10):
    s.voice_on(("v", i), 50 + i, 110)
render(s, 0.2)
s.all_off()
x = render(s, s.PANIC_S * 2)
check("all_off is silent within the panic fade", abs(x[-100:]).max() < 1e-4 and s.sounding == [],
      f"{abs(x[-100:]).max():.1e}")
check("all_off still fades, not cuts", np.abs(np.diff(x)).max() < 0.1,
      f"step {np.abs(np.diff(x)).max():.4f}")

print("the voicer")
v = hg.HypergraphVoicer(enabled=False)
s = v.synth = synth()
check("no port, synth on: can_sound", v.can_sound)
v.voice_on(("k", 1), 60.5, 100)
check("the synth gets the unrounded note", abs(s._voices[0].hz - s.note_hz(60.5)) < 1e-9)
v.voice_off(("k", 1))
check("voice_off releases it", s._voices[0].target == 0)
v.voice_on(("k", 2), 60.0, 100); v.all_off_now()
check("Panic reaches the synth", all(o.target == 0 for o in s._voices))
v = hg.HypergraphVoicer(enabled=False)
check("no port, no synth: cannot sound", not v.can_sound)


def stream(with_synth, just):
    v = hg.HypergraphVoicer(enabled=False)
    v.enabled, v.out, v.just = True, headless_tk.FakeMidiOut(), just
    if with_synth:
        v.synth = synth()
    h = hg.HarmonicVoicer(v, bpm=72.0)
    rng = np.random.default_rng(3)
    nodes = [{"sx": rng.uniform(.1, .9), "sy": rng.uniform(.1, .9),
              "persistence": rng.uniform(.05, .4), "life": 1, "age": 5} for _ in range(14)]
    for i in range(900):
        for t in nodes:
            t["sx"] = float(np.clip(t["sx"] + rng.normal(0, .003), 0, 1))
            t["sy"] = float(np.clip(t["sy"] + rng.normal(0, .003), 0, 1))
        h.update(nodes, {"regularity": .7 + .2 * np.sin(i / 90), "fold": 6, "n1": 12,
                         "jitter": 3.0, "energy": .5, "n_triangles": 20}, 1 / 30)
        if v.synth is not None:
            v.synth.render(512)
    return [str(m) for m in v.out.sent], v
for just in (True, False):
    a, _ = stream(False, just)
    b, vb = stream(True, just)
    check(f"MIDI unchanged by the synth (just={just})", a == b and len(a) > 50, f"{len(a)} messages")
    held = {k for k in vb._voice_note}
    heard = {o.key for o in vb.synth._voices if o.target > 0}
    check(f"the synth holds exactly what MIDI holds (just={just})", held == heard,
          f"{len(heard)} voices")

v = hg.HypergraphVoicer(enabled=False)
v.enabled, v.out = True, headless_tk.FakeMidiOut()
v.synth = s = synth()
v.voice_on(("k", 1), 60.0, 100)
v.midi_all_off()
sent = [str(m) for m in v.out.sent]
check("Send off silences the port", any("note_off" in m for m in sent)
      and sum("control_change" in m for m in sent) == 16)
check("Send off leaves the synth playing", s._voices[0].target > 0)

print("the output")
DEVICES = [(0, "AudioBox USB 96", 44100, 2), (1, "MacBook Pro Speakers", 48000, 2),
           (2, "External Headphones", 48000, 2)]
hg.EarSynth.outputs = staticmethod(lambda: DEVICES)
opened = []


class FakeStream:
    def __init__(self, **k):
        opened.append(k)
    def start(self): pass
    def stop(self): pass
    def close(self): pass


hg.sd.OutputStream = FakeStream


def driver(amp=0.25, freq=60.0, index=0):
    d = hg.SineDriver(freq=freq, amp=amp, samplerate=SR, blocksize=4096)
    d._amp_cur = float(amp)
    d.output_index = lambda: index
    return d


s = hg.EarSynth(driver=driver())
check("the menu's other outputs leave out the coil's", s.choices() == [d[1] for d in DEVICES[1:]])
check("the default is the water, on no stream of its own",
      s.open("") is None and s.into_water and s.driver.music is s and not opened)
check("the drive's output by name means the mixer, never a second stream",
      hg.EarSynth(driver=driver()).open("AudioBox") is None and not opened)
s = hg.EarSynth(driver=driver())
check("an unknown output: refused", s.open("nope") is not None and not opened)
s = hg.EarSynth(driver=driver(index=None))
err = s.open("Headphones")
check("unknown drive output: a separate stream is not risked", err and not opened, err)
s = hg.EarSynth(driver=driver(), volume=0.5)
s.open("Water")
err = s.open("Headphones")
check("another output opens and leaves the water",
      err is None and len(opened) == 1 and opened[0]["device"] == 2
      and s.samplerate == 48000 and not s.into_water and s.driver.music is None,
      f"device {opened[0]['device'] if opened else None}")
s.open("Headphones")
check("opening it again keeps the stream", len(opened) == 1)
check("a real output is not flagged as software", not s.virtual_output)
hg.EarSynth.outputs = staticmethod(lambda: DEVICES + [(3, "Multi-Output Device", 44100, 2)])
s.open("Multi-Output")
check("a software output is flagged", s.virtual_output)
hg.EarSynth.outputs = staticmethod(lambda: DEVICES)
s.open("Headphones")
s.voice_on("a", 69.0, 100)
out = np.zeros((512, 1), dtype=np.float32)
s._callback(out, 512, None, None)
check("the callback fills the buffer", np.abs(out).max() > 0)
s.open("Water")
check("back to the water, the stream is gone", s.into_water and s._stream is None)

print("one mixer: the real drive callback, with the music in it")
N = 4096


def pull(d, seconds):
    """The drive's callback, as CoreAudio would call it."""
    bufs = []
    for _ in range(int(seconds * SR / N)):
        b = np.zeros((N, 1), dtype=np.float32)
        d._callback(b, N, None, None)
        bufs.append(b[:, 0].copy())
    return np.concatenate(bufs)


def in_water(amp, volume=0.5, voices=30, velocity=127):
    d = driver(amp)
    e = hg.EarSynth(driver=d, volume=volume)
    e.open("Water")
    for i in range(voices):
        e.voice_on(("v", i), 40 + i, velocity)
    e.set_water(True)
    pull(d, 0.5)
    return d, e


def tone(x, hz):
    """Amplitude of one frequency in x."""
    t = np.arange(len(x)) / SR
    return 2 * abs(np.mean(x * np.exp(-2j * np.pi * hz * t)))


# The moves that overshot full scale when these were two separate streams.
for name, start, end in (("a retune gliding 0.99 -> 0.26", 0.99, 0.26),
                         ("a climb 0.80 -> 1.00", 0.80, 1.0),
                         ("steady at 0.85", 0.85, 0.85)):
    d, e = in_water(start, volume=1.0)
    x = pull(d, 1.0)
    d.set_amp(end)
    x = np.concatenate([x, pull(d, 2.0)])
    limit = max(hg.SineDriver.MAX_SUM, max(start, end) + 1e-3)
    check(f"{name}: never past the drive's own ceiling", np.abs(x).max() <= min(limit, 1.0) + 1e-3
          and d.clips == 0, f"peak {np.abs(x).max():.3f}, clips {d.clips}")

d, e = in_water(0.25, volume=0.5, voices=1, velocity=100)
d.freq = 60.0
quiet = driver(0.25)
pull(quiet, 0.5)
x = pull(d, 2.0)
check("the note really is in the output", tone(x, e.note_hz(40)) > 0.01,
      f"{tone(x, e.note_hz(40)):.3f} at {e.note_hz(40):.1f} Hz")
check("the carrier is untouched by it", abs(tone(x, 60.0) - tone(pull(quiet, 2.0), 60.0)) < 0.002,
      f"{tone(x, 60.0):.4f}")
check("the output reports what it rendered", d.music_peak > 0 and d.out_peak > 0.25,
      f"music {d.music_peak:.3f}, output {d.out_peak:.3f}")
check("no click at the carrier's edge: self-check clean", d.clips == 0)

d, e = in_water(0.25, volume=0.5)
x = pull(d, 1.0)
check("a chord stays under the amp", d.music_peak <= 0.5 + 1e-6, f"music {d.music_peak:.3f}")
for carrier in (0.05, 0.4):
    d, e = in_water(carrier, volume=0.3, voices=1)
    pull(d, 0.5)
    check(f"the amp is by hand: 0.30 asked, carrier {carrier}", 0.2 < d.music_peak <= 0.3 + 1e-6,
          f"music {d.music_peak:.3f}")
d, e = in_water(0.7, volume=0.85, voices=1)
pull(d, 0.5)
check("only what the carrier leaves free", d.out_peak <= hg.SineDriver.MAX_SUM + 1e-3,
      f"output {d.out_peak:.3f}, music {d.music_peak:.3f}")
d, e = in_water(0.25, volume=0.5)
d.set_amp(0.0)
pull(d, 1.0)
x = pull(d, 0.5)
check("Stop silences the music with the carrier", np.abs(x).max() < 1e-6, f"{np.abs(x).max():.1e}")

d, e = in_water(0.25, volume=0.5)
pull(d, 0.5)
e.set_water(False)
pull(d, 0.2)
x = pull(d, 0.5)
pure = driver(0.25)
check("gated off: only the carrier is left", np.abs(x).max() <= 0.25 + 1e-3 and d.music_peak == 0,
      f"peak {np.abs(x).max():.3f}")
e.all_off()
pull(d, 0.1)
check("gated off, voices are still dropped", e.sounding == [] and e._voices == [])

print("the learner holds while the music plays")
sys.path.insert(0, os.path.join(HERE, ".."))
import nudge_controller as nc
check("off by default", nc.NeuralNudger.music_in_water is False)
d = nc.NoteDial(hg.EarSynth.TUNED_MAX)
check("the dial can take a note past the carrier", d.cap() > 1.0, f"cap {d.cap():.2f}")
check("a saved dial reloads", nc.NoteDial(hg.EarSynth.TUNED_MAX, d.save_dict()).cap() == d.cap())

print("each note at its own level")


def tuned(levels, notes, amp=0.25):
    d = driver(amp)
    e = hg.EarSynth(driver=d)
    e.open("Water")
    e.levels = levels
    for i, n in enumerate(notes):
        e.voice_on(("v", i), n, 127)
    e.set_water(True)
    pull(d, 0.5)
    return d, e


low, high = hg.EarSynth.note_hz(40), hg.EarSynth.note_hz(60)
lv = {round(low, 1): 0.02, round(high, 1): 0.20}
d, e = tuned(lv, [40, 60])
x = pull(d, 2.0)
a, b = tone(x, low), tone(x, high)
check("two notes come out at their own levels", abs(b / a - 10.0) < 0.5, f"{a:.4f} vs {b:.4f}, ratio {b / a:.2f}")
check("together they share by sqrt(n)", abs(b - 0.20 / np.sqrt(2)) < 0.01, f"{b:.4f}")
d, e = tuned(lv, [60])
x = pull(d, 2.0)
check("one alone gets its whole level", abs(tone(x, high) - 0.20) < 0.01, f"{tone(x, high):.4f}")
d, e = tuned(lv, [40, 60, 73])
x = pull(d, 2.0)
check("pure in the water: no harmonics", tone(x, 2 * high) < 2e-3, f"{tone(x, 2 * high):.5f}")
check("an untuned note stays out of the water", tone(x, e.note_hz(73)) < 1e-3,
      f"{tone(x, e.note_hz(73)):.5f}")
check("it is the next to tune", abs(e.next_untuned() - e.note_hz(73)) < 1e-9)
check("the tuned ones do not count it", e.tuned_sounding == 2)
d, e = tuned({}, [40, 60])
x = pull(d, 1.0)
check("nothing tuned: only the carrier", d.music_peak == 0 and np.abs(x).max() <= 0.25 + 1e-3)
check("loudest first", abs(e.next_untuned() - e.note_hz(40)) < 1e-9)
d, e = tuned({round(hg.EarSynth.note_hz(40 + i), 1): 0.8 for i in range(12)}, list(range(40, 52)), amp=0.6)
x = pull(d, 1.0)
check("tuned levels still fit under the ceiling", np.abs(x).max() <= hg.SineDriver.MAX_SUM + 1e-3
      and d.clips == 0, f"peak {np.abs(x).max():.3f}")
d, e = tuned(None, [60], amp=0.25)
e.volume = 0.3
pull(d, 0.5)
check("by hand: one amp for every note", 0.2 < d.music_peak <= 0.3 + 1e-6, f"music {d.music_peak:.3f}")

print("a gentle dial asks whether a sag was the note")


def dial_on(definition, motion=lambda lv: 0.02 + 0.3 * lv, answers=120, carrier=0.2):
    """Run the real dial logic against a dish given as definition(level, answer)."""
    n = nc.NeuralNudger.__new__(nc.NeuralNudger)
    n._dial, n._dial_store, n.note_dials_path, n.verbose = None, {}, None, False
    n.freq, n.current_amp, n._sense, n._hold, n.on_peak = 60.0, carrier, [], {"amp": carrier}, False
    n._peak_streak = 0
    n._apply = lambda *a: None
    n.begin_dial(330.0, 0.15, lambda f, a: None, 0.85, level_max=3.0, gentle=True)
    seen, levels = set(), []
    for i in range(answers):
        d = n._dial
        lv = d["level"]
        levels.append(lv)
        n._teacher = lambda resp, i=i, lv=lv: (definition(lv, i), 0.9)
        n._last_motion_x = motion(lv)
        seen.add(d["phase"])
        if n._on_dial_answer(float(i), 0.5) is False:
            n._hold = {"amp": carrier}     # the learner found it again
        if d["phase"] in ("DIALED", "CAPPED"):
            break
    return n, n._dial, seen, levels


weak = lambda lv: 0.02 + 0.1 * lv          # never reaches the 15% before the collapse
n, d, seen, lv = dial_on(lambda level, i: 1.0 if level < 0.5 else 0.3, motion=weak)
check("a real collapse: found, recovered, landed under it",
      d["phase"] == "CAPPED" and "CHECK" in seen and d["level"] < 0.5 and d["dial"].ceiling >= 0.5,
      f"level {d['level']:.2f}, ceiling {d['dial'].ceiling:.2f}")
check("it hit the collapse once", sum(1 for x in lv if x >= 0.5) <= 3, f"{sum(1 for x in lv if x >= 0.5)} answers there")

# The rig, 2026-11-04: definition swinging far below the baseline at a level that
# cannot matter. This used to pin the note at the floor and land it near silent.
n, d, seen, lv = dial_on(lambda level, i: 1.0 if i < 4 else (0.1 if 12 <= i < 40 else 1.0))
check("a note that reaches its target before any harm lands there",
      dial_on(lambda level, i: 1.0)[1]["phase"] == "DIALED")
check("the pattern going by itself does not cap the note", d["dial"].ceiling >= 2.9,
      f"ceiling {d['dial'].ceiling:.2f}, phases {sorted(seen)}")
check("the note is not left at the floor", max(lv) > 0.3, f"reached {max(lv):.2f}")
check("the learner is asked to find the pattern", "WAIT" in seen)

n, d, seen, lv = dial_on(lambda level, i: 1.0 if i < 4 else 0.7)
check("the water settling lower: new baseline, carries on, no ceiling",
      d["dial"].ceiling >= 2.9 and abs(d["base_d"] - 0.7) < 1e-9 and max(lv) > 0.3,
      f"baseline def {d['base_d']:.2f}, reached {max(lv):.2f}")
n, d, seen, lv = dial_on(lambda level, i: 1.0 if i % 2 else 0.93)
check("a small wobble is not a sag", "CHECK" not in seen, f"phases {sorted(seen)}")
n, d, seen, lv = dial_on(lambda level, i: 1.0, motion=lambda lv: 0.02, answers=200)
check("a note the water ignores: climbs to the top and lands", d["phase"] == "CAPPED" and max(lv) > 2.5,
      f"{d['phase']} at {d['level']:.2f}")

print("a note lands only against the water alone, read beside it")
# The rig's carrier: 10-26% motion answer to answer, whatever the note does.
for seed in range(1, 21):
    r = np.random.default_rng(seed)
    n, d, seen, lv = dial_on(lambda level, i: 1.0, motion=lambda lv: 0.18 + r.uniform(-0.08, 0.08), answers=400)
    check(f"wandering carrier, a note with no effect (seed {seed}): never proven",
          d["phase"] != "DIALED", f"{d['phase']} at level {d['level']:.2f}, tried CONFIRM: {'CONFIRM' in seen}")
for seed in (1, 2, 3):
    r = np.random.default_rng(seed)
    n, d, seen, lv = dial_on(lambda level, i: 1.0, answers=400,
                             motion=lambda lv: 0.18 + r.uniform(-0.04, 0.04) + (0.25 if lv >= 0.5 else 0.0))
    check(f"a note with a real effect above 0.5 (seed {seed}): found there, not before",
          d["phase"] == "DIALED" and d["level"] >= 0.5, f"{d['phase']} at level {d['level']:.2f}")
n, d, seen, lv = dial_on(lambda level, i: 1.0)
check("the note comes back at its level after proving", d["level"] > 0 and n.dial_note_amp > 0,
      f"level {d['level']:.2f}, amp {n.dial_note_amp:.3f}")
check("the carrier-only reference is what it proved against", "CONFIRM" in seen)

print("definition does not punish stillness")
n = nc.NeuralNudger.__new__(nc.NeuralNudger)
n._baseline_score, n.scale = 0.0, 1.0
check("no count yet: the score alone, as before", abs(n._definition(0.13) - 0.52) < 1e-9)
n.pattern_features, n.silent_features = 63.0, 14.0
check("the rig's answer 23: still, 63 features, score fell: still a pattern", n._definition(0.13) == 1.0)
n.pattern_features = 14.0
check("silent dish: no help from the count", abs(n._definition(0.0)) < 1e-9)
n.pattern_features = 28.0
check("twice silent: still no evidence", abs(n._definition(0.0)) < 1e-9)
n.pattern_features = 33.0
check("in between: in between", 0.0 < n._definition(0.0) < 1.0, f"{n._definition(0.0):.2f}")
n.pattern_features = 14.0
check("it never lowers what the score says", abs(n._definition(0.2) - 0.8) < 1e-9)
n.pattern_features, n.silent_features = 63.0, None
check("no silent reading: cannot vouch", abs(n._definition(0.13) - 0.52) < 1e-9)

print("the lock on the rig's own answers")


def lock_on(features):
    """Hold 0.105 through the still stretch from the rig's log, answers 21-23 and on."""
    n = nc.NeuralNudger.__new__(nc.NeuralNudger)
    n._baseline_score, n.scale, n.verbose = 0.0, 1.0, False
    n.pattern_features, n.silent_features = (65.0, 14.0) if features else (None, None)
    n.current_amp, n._fixed_lock, n._hold, n._a, n.on_peak, n._resolved, n._nudges = 0.105, None, None, 0.0, False, False, 0
    n.dishmap = nc.DishMap(0.0, 1.0)
    n._apply = lambda *a: None
    n._map_target = None
    kept, t = [], 0.0
    for score_def, motion in ((1.0, .06), (.88, .05), (.52, .03), (.45, .03), (.31, .02), (.25, .03), (.28, .02), (.22, .03)):
        n._last_motion_x = motion
        teach = (n._definition(score_def * 0.25), n._stillness_of(motion))
        t += 6.0
        kept.append(bool(n._keep_fixed_pattern(t, teach)))
    return n, kept


n, kept = lock_on(False)
check("score alone: a still pattern cannot hold the lock (the bug)", not all(kept) and n._fixed_lock is None, str(kept))
n, kept = lock_on(True)
check("with the features: it confirms and locks, and stays", all(kept) and n._fixed_lock["locked"], str(kept[-1]))

print("a remembered amplitude is approached from below")
n = nc.NeuralNudger.__new__(nc.NeuralNudger)
n.amp_lock_min = 0.06
check("the rig's stale 0.450 at 75 Hz starts at 0.27", abs(n._from_below(0.45) - 0.27) < 1e-9)
check("never under the floor", n._from_below(0.05) == 0.06)


def climb(dish, remembered=0.45, answers=60):
    """The real climb against a dish given as amp -> (definition, motion)."""
    n = nc.NeuralNudger.__new__(nc.NeuralNudger)
    n.amp_lock_min, n.amp_max, n.verbose, n._a = 0.06, 1.0, False, 0.0
    n.current_amp = n._from_below(remembered)
    n._apply = lambda a, t: setattr(n, "current_amp", float(a))
    trail = []
    for i in range(answers):
        de, mo = dish(n.current_amp)
        n._last_motion_x = mo
        if not n._climb_step(float(i), (de, n._stillness_of(mo))):
            break
        trail.append(n.current_amp)
        if n._climb is None:
            break
    return n, trail


# Faint below 0.14, a still pattern to 0.19, moving above: the rig at 75 Hz.
rig = lambda a: (0.2 if a < 0.14 else 1.0, 0.01 if a < 0.19 else 0.30)
n, trail = climb(rig, remembered=0.25)
check("faint and still is not where it stops", trail[0] > 0.15, f"{n.current_amp:.3f}")
check("it stops at the last still level, under the moving edge", 0.17 < n.current_amp < 0.19, f"{n.current_amp:.3f} via {len(trail)} answers")
check("and then the climb is over", n._climb is None)
n, trail = climb(lambda a: (1.0, 0.30), remembered=0.45)
check("moving from the very start: gives the drive back, does not climb", n._climb is None and not trail, f"{trail}")
n, trail = climb(lambda a: (0.2, 0.01), remembered=0.25)
check("no pattern anywhere: stops past the memory", n._climb is None and n.current_amp <= 0.25 * 1.3 * 1.08 + 1e-9, f"{n.current_amp:.3f}")
n, trail = climb(lambda a: (1.0 if a < 0.2 else 0.1, 0.01), remembered=0.25)
check("a pattern that falls apart going up: back to the last good", n.current_amp < 0.2, f"{n.current_amp:.3f}")

print("the feature count")
check("nothing: zero", hg._strong_features(np.empty((0, 7))) == 0)
bars = np.array([[0, .1, .5, 0, 0, 0, 0], [0, .1, .11, 0, 0, 0, 0], [1, .2, .23, 0, 0, 0, 0]])
check("only features clear of the noise count", hg._strong_features(bars) == 2)

print("the live bars")
n = nc.NeuralNudger.__new__(nc.NeuralNudger)
n._baseline_score, n.scale, n._sense = 0.0, 1.0, []
n.flow_check, n._flow, n._last_flow = True, [], None
check("no reading yet: nothing shown", n.live_teacher(0.5) is None)
n._sense = [(0.0, 0.0, 0.5)] * 20 + [(0.0, 0.0, 0.04)] * 5
before = list(n._sense)
live = n.live_teacher(0.2)
check("it reads the latest frames, not the old ones", abs(live[2] - 0.04) < 1e-9, f"motion {live[2]:.3f}")
check("still under the still mark", live[1] == 1.0, live[3])
n._last_flow = (0.9, 8.0, 0.1, 0.5, "travelling")
live = n.live_teacher(0.2)
check("a travelling pattern is not shown as still", live[1] == 0.1, live[3])
check("a verdict with no fresh frames says it is old", live[3] == "flow travelling (old)")
patch = np.ones((4, 4, 2))
n._flow = [(patch, np.full((4, 4), np.hypot(1, 1))) for _ in range(12)]
live = n.live_teacher(0.2)
check("with frames it judges now: straight-line drift is travelling", live[1] < 0.5 and "old" not in live[3], live[3])
n._flow = []
n.flow_check = False
n._last_flow = (0.9, 8.0, 0.1, 0.5, "travelling")
live = n.live_teacher(0.2)
check("flow check off: motion alone, and it says so", live[1] == 1.0 and live[3] == "flow off")
n.flow_check, n._last_flow = True, None
check("definition is on the learner's own scale", abs(live[0] - 0.8) < 1e-9, f"{live[0]:.2f}")
check("reading it changes nothing", n._sense == before and n.scale == 1.0 and n._baseline_score == 0.0)
for x in (0.0, 0.08, 0.2, 0.4, 0.8):
    want = 1.0 - max(0.0, min(1.0, (x - n.STILL_X) / (n.MOVING_X - n.STILL_X))) if x <= n.MOVING_X else 0.1 * n.MOVING_X / x
    check(f"stillness at motion {x} is what the learner's answer uses", n._stillness_of(x) == want)
from PIL import Image
st = {"moving_x": 0.4, "still_x": 0.08, "noise": 0.002}
base = Image.new("RGB", (420, 420), (200, 0, 0))
img = hg.live_learner_panel(base, (0.9, 0.5, 0.1, "flow standing"), st)
a0, a1 = np.asarray(base), np.asarray(img)
check("the bars redraw only their own strip", (a0[:hg._LEARNER_BARS_Y] == a1[:hg._LEARNER_BARS_Y]).all()
      and (a0[hg._LEARNER_BARS_Y + hg._LEARNER_BARS_H:] == a1[hg._LEARNER_BARS_Y + hg._LEARNER_BARS_H:]).all())
check("the panel behind is left alone", (a0 == 200 * (a0 > 0)).all())
import time as _t
t = _t.perf_counter()
for _ in range(50):
    hg.live_learner_panel(base, (0.9, 0.5, 0.1, "flow standing"), st)
check("cheap enough for every frame", (_t.perf_counter() - t) / 50 < 0.005, f"{(_t.perf_counter() - t) / 50 * 1000:.2f} ms")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
