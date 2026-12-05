"""The built-in synth inside the real run(): no window, no MIDI server, no audio
device. A fake stream pulls samples the way CoreAudio would and keeps them.
Plays the music into the water through a real SineDriver's callback, lets the
real learner tune each note on the fake dish, and switches things live.

    python3 harness/ear_run_test.py
"""
import os, runpy, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build"), os.path.join(HERE, "..")]
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
ports = headless_tk.fake_midi(hg)

DEVICES = [(0, "AudioBox USB 96", 44100, 2), (1, "External Headphones", 48000, 2)]
hg.EarSynth.outputs = staticmethod(lambda: DEVICES)
captured = []


class FakeStream:
    def __init__(self, callback=None, blocksize=512, samplerate=48000, **k):
        self.cb, self.n, self.sr = callback, blocksize, samplerate
        self.on = False
    def start(self):
        self.on = True
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        while self.on:
            buf = np.zeros((self.n, 1), dtype=np.float32)
            self.cb(buf, self.n, None, None)
            captured.append(buf[:, 0].copy())
            time.sleep(self.n / self.sr)
    def stop(self):
        self.on = False
    def close(self):
        pass


hg.sd.OutputStream = FakeStream
RealDriver = hg.SineDriver
results = []

# Watch the real learner: every answer, and every answer it files in the map.
import nudge_controller as nc
spy = {"learner": None, "answers": 0, "filed": 0}
_on_answer = nc.NeuralNudger._on_answer
def _spy_answer(self, now):
    spy["learner"] = self
    if self.music_in_water:
        spy["answers"] += 1
    return _on_answer(self, now)
nc.NeuralNudger._on_answer = _spy_answer
_update = nc.DishMap.update
def _spy_update(self, *a, **k):
    spy["filed"] += 1
    return _update(self, *a, **k)
nc.DishMap.update = _spy_update


def check(name, ok, detail=""):
    print(f"CHECK {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    results.append(bool(ok))


def level(seconds=8.0):
    """Peak of what the synth renders over the next few seconds."""
    start = len(captured)
    time.sleep(seconds)
    new = captured[start:]
    return float(max((np.abs(b).max() for b in new), default=0.0))


def midi_ons(seconds=8.0):
    count = lambda: sum(1 for p in ports for m in p.sent if m.type == "note_on")
    a = count()
    time.sleep(seconds)
    return count() - a


def response(f):
    return 1.0 + 0.5 * np.sin(f / 30.0)


def script():
    time.sleep(20)
    d = hg._display_ref
    ear = d._ear
    def set_var(var, val):
        var.set(val)
        d._apply_music()
    # The harness's FakeDriver has no callback: a real one stands in, pulled by
    # a fake stream the way CoreAudio would. The fake dish collapses when a
    # note passes 0.55 x carrier; this makes each frequency move it differently,
    # with the peaks and dips of a real dish rather than a smooth slope.
    real = RealDriver(freq=60.0, amp=0.25, samplerate=48000, blocksize=4096)
    real._amp_cur = 0.25
    real.output_index = lambda: 0
    ear.driver = real
    Fake = hg.SineDriver
    _note = Fake.set_note
    heard = {}
    def set_note(self, f, a):
        s = response(f) if f else 1.0
        heard.setdefault(round(f, 1) if f else 0, []).append(a)
        _note(self, f, a * s)
    Fake.set_note = set_note
    FakeStream(callback=real._callback, blocksize=4096, samplerate=48000).start()
    check("off by default: nothing mixed in", real.music is None and not ear.into_water)
    set_var(d._m_dish, False)     # Water leads would want the dial back
    set_var(d._m_internal, True)
    check("Internal with nothing picked: the water", d._m_internal.get() and ear.into_water
          and real.music is ear and ear._stream is None)
    time.sleep(2)
    learner = spy["learner"]
    check("the dial takes one note, a real frequency", learner.dial_note not in (None, 0.0),
          f"{learner.dial_note}")
    check("alone: the music waits while it is on the dial", real.music_on is False)
    first = learner.dial_note
    a0 = spy["filed"]
    # The water loses the pattern on its own, partway up the climb. As on the rig,
    # definition falls with the note far too small to have done it.
    deadline = time.time() + 120
    while time.time() < deadline and not (learner._dial and learner._dial["level"] >= 0.08):
        time.sleep(0.5)
    Cap = hg.cv2.VideoCapture
    level_fn = Cap.level
    climbed = learner._dial["level"] if learner._dial else None
    phases = set()
    Cap.level = lambda self, amp: 0.08
    t_end = time.time() + 45
    while time.time() < t_end:
        phases.add(learner.dial_phase)
        time.sleep(0.5)
    Cap.level = level_fn
    dial = learner._dial["dial"] if learner._dial else None
    check("the pattern going by itself is not blamed on the note",
          "CHECK" in phases and dial is not None and dial.ceiling >= dial.level_max - 1e-9,
          f"climbed to {climbed}, phases {sorted(str(x) for x in phases)}, ceiling {dial.ceiling if dial else None}")
    check("it did not land the note on that", round(first, 1) not in (ear.levels or {}))
    deadline = time.time() + 420
    while time.time() < deadline and len(ear.levels or {}) < 2:
        time.sleep(1)
    lv = dict(ear.levels or {})
    check("at least two notes tuned", len(lv) >= 2, f"{lv}")
    check("the note on the dial never changed mid-way", round(first, 1) in lv,
          f"{first:.1f} in {sorted(lv)}")
    if len(lv) >= 2:
        hz = sorted(lv, key=response)
        weak, strong = hz[0], hz[-1]
        check("the note the water answers less was given more: each has its own level",
              lv[weak] > lv[strong] * 1.1 or response(weak) > 0.95 * response(strong),
              ", ".join(f"{f}Hz amp {lv[f]:.3f} (response {response(f):.2f})" for f in hz))
    set_var(d._m_music, False)
    time.sleep(2)
    check("Music off: only the carrier, dial ended", real.music_peak == 0 and learner.dial_note is None,
          f"music {real.music_peak:.5f}")
    set_var(d._m_music, True)
    time.sleep(1)
    d.ear_by_hand.set(True)
    d._m_ear_level.set(0.1)
    time.sleep(3)
    check("by hand: the slider has every note, the dial lets go",
          abs(ear.volume - 0.1) < 1e-9 and ear.levels is None and learner.dial_note is None
          and learner.music_in_water and real.music_peak > 0, f"music {real.music_peak:.3f}")
    b = spy["answers"]
    f0 = spy["filed"]
    time.sleep(15)
    check("by hand: nothing filed while it plays", spy["filed"] == f0 and spy["answers"] > b,
          f"{spy['answers'] - b} answers, {spy['filed'] - f0} filed")
    d.ear_by_hand.set(False)
    d._m_ear.set("Headphones")
    d._apply_music()
    time.sleep(2)
    check("a separate output: out of the water, learner free",
          not ear.into_water and real.music is None and not learner.music_in_water
          and learner.dial_note is None)
    set_var(d._m_internal, False)
    n = spy["filed"]
    time.sleep(30)
    check("the learner files again once the music has gone", spy["filed"] > n,
          f"{spy['filed'] - n} filed")


threading.Thread(target=script, daemon=True).start()
sys.argv = [os.path.join(HERE, "lead_harness.py"), "570", "600", "15"]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"\nCHECKS {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
