"""Animate rough dish images rebuilt from the logged barcodes alone.

No camera frames exist (none are saved), so this is the barcode's own picture
of the water: each H0 bar is a dark basin at its birth pixel, each H1 bar a
bright spot where its loop closes in, strength = persistence, size from the
birth-death distance. Positions are the finder's intensity-matched estimates.

    python3 harness/barcode_animation.py [log] [out.gif] [--session SUFFIX]
        [--max-frames N] [--fps F]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def read_rows(path, session=None, tail_bytes=60_000_000):
    """Rows from the end of the log (the file is >1 GB), oldest first."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - tail_bytes))
        data = fh.read().decode("utf-8", "ignore").split("\n")
    rows = []
    for line in data[1:]:
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if session and not r["session"].endswith(session):
            continue
        rows.append(r)
    return rows


def render(r, size=180, gain=2.5):
    m = r["capture"]["mask"]
    cy, cx, rad = m["cy"], m["cx"], m["radius"]
    scale = size / (2 * rad)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size))
    for d, b, de, br, bc, dr, dc in r["bars"]:
        if br == 0 and bc == 0:          # border loop pinned at the corner
            continue
        life = de - b
        s = min(6.0, max(2.5, 0.5 * np.hypot(br - dr, bc - dc))) * scale
        y, x, sign = ((br, bc, -1) if d == 0 else (dr, dc, +1))
        y, x = (y - cy + rad) * scale, (x - cx + rad) * scale
        img += sign * life * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
    # Fixed contrast (not per-frame normalised) so brightness changes are real.
    img = np.clip(0.5 + gain * img, 0, 1)
    inside = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 <= (size / 2) ** 2
    img[~inside] = 0.12
    return (img * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?",
                    default=os.path.expanduser("~/Downloads/cymagic_barcodes.jsonl"))
    ap.add_argument("out", nargs="?", default="barcode_reconstruction.gif")
    ap.add_argument("--session", default="0-7834")
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--fps", type=float, default=12.0)
    a = ap.parse_args()

    rows = read_rows(a.log, a.session)
    if not rows:
        raise SystemExit("no rows for that session in the tail of the log")
    step = max(1, len(rows) // a.max_frames)
    frames = []
    t0 = rows[0]["capture"]["time"]
    for r in rows[::step][:a.max_frames]:
        c = r["capture"]
        im = Image.fromarray(render(r)).resize((360, 360), Image.BILINEAR)
        canvas = Image.new("L", (360, 392), 0)
        canvas.paste(im, (0, 0))
        n1 = sum(1 for b in r["bars"] if b[0] == 1)
        ImageDraw.Draw(canvas).text(
            (6, 366),
            f"{c.get('frequency_hz', 0):.0f} Hz  amp {c.get('command_amplitude') or 0:.2f}"
            f"  {c.get('controller_phase', '')}  t={c['time'] - t0:5.1f}s"
            f"  bars {len(r['bars'])} (H1 {n1})", fill=230)
        frames.append(canvas)
    frames[0].save(a.out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / a.fps), loop=0)
    span = rows[-1]["capture"]["time"] - t0
    print(f"{len(frames)} frames from {len(rows)} rows (every {step}th), "
          f"{span:.0f}s of dish time -> {a.out}")


if __name__ == "__main__":
    main()
