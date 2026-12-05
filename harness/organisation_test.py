"""Fast measurement checks, no devices, recordings, or real-time waits.

Synthetic checks establish semantics, not accuracy on real water.
"""
from pathlib import Path
import sys
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organisation import OrganisationObserver, trace_web

flat = np.full((160, 160), 50, np.uint8)
rings = flat.copy()
for radius in (18, 35, 52):
    cv2.circle(rings, (80, 80), radius, 200, 2)
web = rings.copy()
for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
    cv2.line(web, (80, 80), (int(80 + 55 * np.cos(a)), int(80 + 55 * np.sin(a))), 200, 2)

assert trace_web(flat)['coverage'] == 0 and trace_web(flat)['web'] == 0
assert trace_web(rings)['connected'] < .05, 'lasting rings are not a branched web'
assert trace_web(web)['connected'] > .9
observer = OrganisationObserver()
for i in range(15):
    observer.update(web, i * .21, .2, 60)
assert observer.latest['lasting'] > .99, 'a perfectly still web must register'

# At a fixed amplitude, changed geometry must lower similarity even though
# the image on either side can be individually sharp and still.
changed = np.roll(web, 12, axis=0)
observer.update(changed, 3.15, .2, 60)
assert observer.latest['lasting'] < .8

# A-B-A comparison is unavailable until the returned command has dwelled;
# it measures similarity, not a hard-coded yes/no recovery label.
for i in range(7):
    observer.update(changed, 3.4 + i * .21, .25, 60)
observer.update(web, 5, .2, 60)
assert observer.latest['return_match'] is None
for i in range(1, 7):
    observer.update(changed, 5 + i * .21, .2, 60)
# Last observed state at A was 'changed', so that is what a return compares.
assert observer.latest['return_match'] > .99

observer.update(web, 6.5, .2, 75)
assert observer.latest['lasting'] is None and not observer.visits
observer.update(flat, 6.8, .2, 75, mixed=True)
for i in range(1, 15):
    observer.update(flat, 6.8 + i * .21, .2, 75, mixed=True)
assert observer.latest['lasting'] is None, 'empty traces cannot certify stability'
assert not observer.visits and observer.latest['return_match'] is None

# The silent dish sets the line floor: texture that is there with the tone off
# is not pattern, and the floor survives a frequency change but not a new view.
rng = np.random.default_rng(0)
texture = cv2.GaussianBlur(rng.normal(0, 60, (160, 160)).astype(np.float32), (0, 0), 2)
lamp = np.clip(90 + 2 * texture, 0, 255).astype(np.uint8)
seen = OrganisationObserver()
seen.update(lamp, 0, .2, (60, 1, 1, 1))
assert not seen.latest['floor_measured'] and seen.latest['coverage'] > .01, 'texture reads as lines before calibration'
for i in range(1, 8):
    seen.update(lamp, i * .21, 0., (60, 1, 1, 1))
seen.update(lamp, 2, .2, (75, 1, 1, 1))
assert seen.latest['floor_measured'] and seen.latest['coverage'] < .005, 'silent texture is not pattern'
lit = np.maximum(lamp, web)
seen.update(lit, 2.3, .2, (75, 1, 1, 1))
assert seen.latest['connected'] > .7 and seen.latest['web'] > .03, 'a web over the texture still registers'
seen.update(lamp, 2.6, .2, (75, 2, 1, 1))
assert not seen.latest['floor_measured'], 'a moved mask needs a fresh silent reading'

for i in range(300):
    observer.update(web, 10 + i * .21, .2 + .01 * (i // 6 % 2), 75)
assert len(observer.history) <= 16 and len(observer.visits) <= 24
print('Organisation checks passed: flat, rings, static web, change, returns, resets, bounded memory.')
