"""Focused ownership checks; no camera, audio device or simulated-time waits."""
import ast
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from second_tone import SecondTone

# Run the actual controller answer entry, with sentinels for forbidden paths.
tree = ast.parse((ROOT / "nudge_controller.py").read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NeuralNudger")
entry = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_on_answer")
ns = {"np": np}
exec(compile(ast.Module(body=[entry], type_ignores=[]), "nudge_controller.py", "exec"), ns)


class Controller:
    STILL_X = 0.08
    ANSWER_FRAMES = 20
    amp_min, amp_max = 0.01, 0.85
    freq = 60.0
    current_amp = _target_amp = 0.15
    _fixed_lock = {"locked": True}
    _pre_score, _noise = 1.0, 0.01
    teach = (1.0, 1.0)
    _last_motion_x = 0.02
    morph = 0.33
    _on_answer = ns["_on_answer"]

    def _teacher(self, response):
        return self.teach

    def _apply(self, amp, now):
        self._target_amp = amp

    def live_teacher(self, score):      # read-only, the same as the bars
        return 0.5, 0.25, 0.125, ""

    def __getattr__(self, key):
        raise AssertionError("Reached carrier learning/back-off: " + key)


def run():
    rendered = []
    c = Controller()
    s = c.second_tone = SecondTone(lambda hz, amp: rendered.append((hz, amp)))
    s.start(c, 1.0, 0.01, 0)
    assert s.phase == "BASE"
    def answer(t):
        c._resp = [1.0] * 20
        c._sense = [(1, 1, c._last_motion_x)] * 20
        c._on_answer(t)
    for t in (4, 8, 12, 16):
        answer(t)
    assert s.phase == "RAMP" and rendered[-1] == (1.0, 0.0005)
    frozen = s.reference.copy()
    # Sweep is elapsed-time driven: no completed answers needed to rise.
    s.tick(31)  # halfway through the 30 second sweep, begun at 16
    assert abs(s.level - (0.0005 * 0.01) ** 0.5) < 1e-12
    s.reading = {"barcode": [[1, 0.1, 0.3]], "nodes": []}
    s.observe(31)
    assert s.samples[-1]["sample_kind"] == "topology_frame"
    assert s.samples[-1]["transient"]
    s.hold(31)
    held = s.level
    s.tick(100)
    s.observe(100)
    assert s.level == held and s.samples[-1]["hold_seconds"] == 69
    assert not s.samples[-1]["transient"]

    # Even severe mixed-response motion and definition loss cannot reach the
    # carrier map, codex or motion back-off (missing attributes are sentinels).
    c.teach, c._last_motion_x = (0.0, 0.0), 0.8
    for t in range(20, 100, 4):
        answer(t)
        assert c._target_amp == 0.15
    assert s.reference == frozen and s.level <= 0.01
    s.phase = "HOLD"
    held = s.level
    answer(104)
    assert s.level == held
    s.stop(105)
    assert rendered[-1] == (None, 0.0)
    # Recovered carrier: no change, fresh reference, ready for the next tone.
    c.teach, c._last_motion_x = (1.0, 1.0), 0.02
    for t in (108, 112, 116, 120):
        answer(t)
    assert s.phase == "READY" and s.carrier_amp == 0.15
    assert not s.active    # the synth and dial work again after a passed check
    # Stop before any tone played: the carrier is never touched, whatever it reads.
    s.start(c, 2.0, 0.01, 121)
    assert s.phase == "BASE" and s.frequency == 2.0
    s.stop(122)
    assert s.phase == "OFF" and s.carrier_amp == 0.15
    s.start(c, 2.0, 0.01, 123)
    for t in (124, 125, 126, 127):
        answer(t)
    assert s.phase == "RAMP"
    s.stop(128)
    # Three bad answers straight after the tone, the water still settling: no change.
    c.teach, c._last_motion_x = (1.0, 0.0), 0.5
    for t in (129, 130, 131, 132):
        answer(t)
    assert s.carrier_amp == 0.15 and s.corrections == 0
    for t in range(136, 260, 4):
        answer(t)
    assert s.phase == "NEEDS CHECK"
    assert s.corrections == 3 and 0.135 <= s.carrier_amp < 0.15
    c.freq = 75
    assert not s.answer(c, 200, 1)
    assert not s.active and rendered[-1] == (None, 0.0)
    s.start(c, float("nan"), 0.01, 201)
    assert not s.active
    # A delayed frame lands exactly at the ceiling; answer timing is irrelevant.
    c.freq = 60
    s.start(c, 1, 0.05, 300, seconds_to_limit=10)
    for t in (301, 302, 303, 304):
        c.teach, c._last_motion_x = (1.0, 1.0), 0.02
        answer(t)
    s.tick(400)
    assert s.phase == "HOLD" and s.level == 0.05
    s.cancel("test complete")
    s.start(c, 1, 0.05, 401, seconds_to_limit=0)
    assert not s.active
    # Existing audio path accepts an actual 1 Hz partial, no MIDI conversion.
    app = ast.parse((ROOT / "build/cymatic_resonance_finder_hypergraph.py").read_text())
    driver = next(n for n in app.body if isinstance(n, ast.ClassDef) and n.name == "SineDriver")
    method = next(n for n in driver.body if isinstance(n, ast.FunctionDef) and n.name == "set_note")
    dn = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "driver", "exec"), dn)
    import threading
    d = SimpleNamespace(_lock=threading.Lock(), _partials={}, amp=0.15, MAX_SUM=0.85)
    dn["set_note"](d, 1.0, 0.0005)
    assert d._partials[1.0][0] == 0.0005
    # Exercise the finder's actual command dispatch without running its camera
    # loop. This catches UI/ownership wiring errors as well as module errors.
    run_node = next(n for n in app.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    assignments = {}
    for node in ast.walk(run_node):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            assignments[node.targets[0].id] = node
    begin = assignments["_busy"].lineno
    end = assignments["music_in_water"].lineno
    source = (ROOT / "build/cymatic_resonance_finder_hypergraph.py").read_text().splitlines()
    import textwrap
    block = textwrap.dedent("\n".join(source[begin - 1:end - 1]))
    class Var:
        def __init__(self, value): self.value = value
        def get(self): return self.value
        def set(self, value): self.value = value
    display = SimpleNamespace(manual_hold=Var(False), dial_on=Var(False),
                              second_command="tune", second_hz=Var("1"),
                              second_limit=Var("0.01"), second_seconds=Var("30"), second_status=Var(""))
    c._dial = None
    ear = SimpleNamespace(into_water=False)
    scope = dict(np=np, time=SimpleNamespace(time=lambda: 250), tuner=None,
                 word_tuner=None, pulse=None, sweep=None, display=display, second=s,
                 lean=True, controller=c, driver=d, music_dialing=False,
                 voicer=SimpleNamespace(synth=None), ear=ear,
                 args=SimpleNamespace(music=False), new_tda=True,
                 pers=np.array([[1, 0.1, 0.3]]), tracked_h0=[], tracked_h1=[],
                 scorer=SimpleNamespace(mean_jitter=0.0, score=0.5))
    exec(compile(block, "finder command dispatch", "exec"), scope)
    assert s.phase == "BASE" and s.frequency == 1.0
    assert display.second_command is None
    assert s.reading["barcode"] == [[1.0, 0.1, 0.3]]
    assert s.reading["motion"] == 0.125 and s.reading["definition"] == 0.5
    assert s.reading["change_over_seconds"] == 0.33


def log_file():
    """Readings reach the file, and one bad value costs a row, not the run."""
    import json, os, tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tone.jsonl")
        s = SecondTone(lambda hz, amp: None, log_path=p)
        s._record({"time": 1.0, "motion": float("nan")})
        s._record({"time": 2.0, "motion": 0.1})
        rows = [json.loads(x) for x in open(p)]
        assert [r["time"] for r in rows] == [2.0]


with contextlib.redirect_stdout(io.StringIO()):
    run()
    log_file()
print("PASS: carrier frozen through mixed answers; gap recovery/corrections bounded; 1 Hz reaches driver")
