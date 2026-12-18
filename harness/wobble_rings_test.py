"""The carrier on rings that wobble (2026-12-17, 42.1 Hz on the live site).

Below the pattern's onset the water showed rings with 10-13% motion. The old
carrier took every small raise back "for motion" and sat at 0.118-0.124 for
many minutes; the pattern needs more drive. Here: rings that wobble below
ONSET, a still full pattern from ONSET, thrashing from MOVES. The carrier
must climb through the wobble, form the pattern, and not end up thrashing.

    python3 harness/wobble_rings_test.py [path/to/nudge_controller.py]
"""
import runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0]] + sys.argv[1:]
ot = runpy.run_path(str(ROOT / "harness" / "overshoot_test.py"), run_name="lib")
ONSET, DIES, MOVES = 0.160, 0.150, 0.215


class Water:
    def __init__(self):
        self.state, self.k = "rings", 0

    def answer(self, amp):
        self.k += 1
        if amp >= MOVES:
            self.state = "moving"
        elif amp >= ONSET:
            self.state = "good"
        elif amp < DIES or self.state != "good":
            self.state = "rings"
        if self.state == "rings":           # rings: def 0.22-0.43, wobbling 8-13%
            return 0.22 + 0.2 * ((self.k * 7) % 5) / 4, 0.9, 0.09 + 0.04 * ((self.k * 3) % 3) / 2
        if self.state == "good":
            return 0.88, 1.0, 0.02
        return 0.60, 0.3, 0.45


ot["Water"] = Water
ot["run"].__globals__["Water"] = lambda kind: Water()
ot["run"].__globals__["MOVES"] = MOVES
trail, locked_at, state, over, tally = ot["run"]("x", answers=80, start=0.1184)
for i in range(0, len(trail), 8):
    print("   " + "  ".join(f"{a:.3f}{st}{mo:.2f}" for a, st, mo in trail[i:i + 8]))
formed = next((i for i, t in enumerate(trail) if t[1] == "g"), None)
ok = formed is not None and state == "good"
print(f"   -> pattern {'formed at answer %d' % formed if formed is not None else 'NEVER formed'}; ends {state} at {trail[-1][0]:.4f}"
      + (f"; locked at {locked_at[1]:.4f}" if locked_at else "; no lock"))
print("\nWOBBLE TEST:", "passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
