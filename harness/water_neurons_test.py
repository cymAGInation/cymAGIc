"""Exercise camera signal behavior without camera/audio hardware."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from water_neurons import WaterNeurons

v = WaterNeurons(model_readout=True)
flat = np.full((128, 128), 80, np.uint8)
for n in range(10):
    v.update(flat, 64, 64, 60, n*.1)
assert not v.events and not v.activity.any(), 'still, flat water remains quiet'
v.update(flat+30, 64, 64, 60, 1.)
assert not v.events, 'uniform light shift does not spike'
y, x = np.indices(flat.shape)
pattern = np.clip(110 + 70*np.sin(x*.55)*np.cos(y*.4), 0, 255).astype('uint8')
v.update(pattern, 64, 64, 60, 1.1)
assert v.events and max(v.activity) > .1, 'texture and local changes drive activity'
for n in range(12, 32):
    v.update(pattern, 64, 64, 60, n*.1)
assert max(v.flash) < .01 and max(v.activity) > .1, 'still texture remains lit without flashing'
v.update(pattern, 60, 64, 55, 3.3)
assert not v.events, 'moving mask starts a new baseline'
v.toggle()
assert not v.visible
v.toggle()
assert v.visible
v.render(420, 170, 3.3)
print('water neurons: signal, illumination, decay, mask and toggle checks passed')
