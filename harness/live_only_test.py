"""Saved memory off: nothing from disk or an earlier frequency steers the tuner.
Uses temp files only; no devices."""
import hashlib, json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nudge_controller import Codex, NeuralNudger, ResonanceMap

tmp = tempfile.mkdtemp()
paths = {n: os.path.join(tmp, n) for n in ('map.jsonl', 'dish.json', 'codex.json', 'policy.npz')}
with open(paths['map.jsonl'], 'w') as fh:
    fh.write(json.dumps({'t': 1.0, 'freq': 75.0, 'amp': 0.3, 'score': 2.69}) + '\n')
open(paths['dish.json'], 'w').write('{}')
open(paths['codex.json'], 'w').write('{}')
open(paths['policy.npz'], 'w').write('')
def digests():
    return {n: hashlib.md5(open(p, 'rb').read()).hexdigest() for n, p in paths.items()}
before = digests()

# With memory on, the saved best still sets the bar: this is what off removes.
on = NeuralNudger(freq=75.0, memory=ResonanceMap(paths['map.jsonl']))
assert on.scale > 2, on.scale

# run() builds it like this when --saved-memory is off.
c = NeuralNudger(freq=75.0, memory=ResonanceMap(None), codex=Codex(None), live_only=True)
assert c.scale == 1.0 and len(c.memory) == 0
# A loud score and notes from 75 Hz must not follow it to the next frequency.
c.scale = 2.15
c.memory.add(1.0, 75.0, 0.3, 2.69)
c.codex.update(75.0, 0.3, 1.0)
c._map_store['75.0'] = {'goal': {'amp': 0.3, 'worth': 1.0}}
c.set_freq(80.0)
assert c.scale == 1.0 and len(c.memory) == 0 and c.codex.get(75.0) is None and not c._map_store
assert c.dishmap.best_known() is None
# Coming back to the same frequency starts fresh as well.
c.set_freq(75.0)
assert c.dishmap.best_known() is None and c.dishmap.goal is None
c._baseline_score = 0.03
c._base_sense = []
c._start_search(0.0)
assert abs(c._target_amp - c.amp_lock_min) < 1e-9 or abs(c.current_amp - c.amp_lock_min) < 1e-9, \
    'no memory: the search starts from the floor'
c.policy.save(); c._save_map(); c.codex.save()
assert digests() == before, 'saved files must be untouched'

src = (ROOT / 'build/cymatic_resonance_finder_hypergraph.py').read_text()
assert '"--saved-memory", action=argparse.BooleanOptionalAction, default=False' in src
assert 'policy_path = codex_path = dish_map_path = note_dials_path = None' in src
assert 'not getattr(controller, "live_only", False)' in src
print('PASS: saved memory off; bar and notes reset per frequency; files untouched')
