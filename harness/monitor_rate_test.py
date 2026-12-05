"""What the monitoring really does in the real run(), and what it costs the drive.

A real SineDriver's callback is pulled on a thread the way CoreAudio would, at
the rig's 4096-frame block, while the real loop, topology and panels run on the
fake dish. Compare panel rates with:

    LEAD_ARGS="--panel-fps 2" python3 harness/monitor_rate_test.py
    LEAD_ARGS="--panel-fps 30" python3 harness/monitor_rate_test.py
"""
import os, runpy, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build"), os.path.join(HERE, "..")]
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg
headless_tk.fake_midi(hg)

BLOCK, SR = 4096, 44100
real = hg.SineDriver(freq=60.0, amp=0.25, samplerate=SR, blocksize=BLOCK)
late, blocks, rates, samples = [], [0], [], []


def pull():
    per = BLOCK / SR
    due = time.perf_counter() + per
    while True:
        wait = due - per - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        real._callback(np.zeros((BLOCK, 1), dtype=np.float32), BLOCK, None, None)
        end = time.perf_counter()
        blocks[0] += 1
        late.append(end - (due - per))
        due = max(due, end) + per


def watch():
    # The fake camera synthesises every frame, far slower than reading a real
    # one, which would hide what the loop itself can do. Repeat one, at 30 fps.
    time.sleep(5)
    Cap = hg.cv2.VideoCapture
    make, frames, last = Cap.read, [], [time.perf_counter()]
    def read(self):
        if len(frames) < 8:
            frames.append(make(self)[1])
        wait = 1 / 30 - (time.perf_counter() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.perf_counter()
        return True, frames[int(last[0] * 30) % len(frames)]
    Cap.read = read
    time.sleep(10)
    late.clear(); blocks[0] = 0
    Learner = sys.modules["nudge_controller"].NeuralNudger
    seen = {}
    live = Learner.live_teacher
    def spy(self, score):
        r = live(self, score)
        if r is not None:
            seen[r] = seen.get(r, 0) + 1
            samples.append(r)
        return r
    Learner.live_teacher = spy
    while True:
        time.sleep(1)
        rates.append(hg._display_ref._monitor.get())


threading.Thread(target=pull, daemon=True).start()
threading.Thread(target=watch, daemon=True).start()
sys.argv = [os.path.join(HERE, "lead_harness.py"), sys.argv[1] if len(sys.argv) > 1 else "45", "600", "15"]
runpy.run_path(sys.argv[0], run_name="__main__")
x = np.array(late) * 1000
per = BLOCK / SR * 1000
print(f"RESULT {os.environ.get('LEAD_ARGS', '')}: drive {blocks[0]} blocks, {(x > per).sum()} late past {per:.0f} ms, "
      f"p50 {np.median(x):.1f} ms, p99 {np.percentile(x, 99):.1f} ms, max {x.max():.1f} ms")
for r in rates[-3:]:
    print("RESULT   " + r)
if samples:
    a = np.array([x[:3] for x in samples])
    notes = sorted({x[3] for x in samples})
    print(f"RESULT   bars: {len(a)} readings, {len(set(map(tuple, a)))} distinct; "
          f"definition {a[:, 0].min():.2f}-{a[:, 0].max():.2f}, motion {a[:, 2].min():.3f}-{a[:, 2].max():.3f}; {notes}")
