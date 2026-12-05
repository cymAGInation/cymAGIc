#!/usr/bin/env python3
"""Optical flow on the dish — a first look.

Dense flow (OpenCV DIS) inside the dish circle, split into what the camera
can actually tell apart:

  spin       net rotation about the dish centre, rad/s, counter-clockwise +
  breathe    net radial motion, 1/s, outward +
  coherence  how much of the motion survives averaging over a window, 0…1.
             The surface oscillates far faster than the camera, so the
             caustics strobe; that aliased jitter points every which way and
             cancels. Real drift — rotation, breathing, streaming cells —
             doesn't. Shimmer reads near 0, drift near 1.

Views (key v):
  drift       arrows of the window-averaged flow — the motion that persists
  instant     arrows of this frame's flow, shimmer and all
  curl        where the averaged flow turns: red ccw, blue cw (vortex cells)
  divergence  where it spreads: red outward, blue inward
  coherence   the 0…1 map, per place

Drag on the left (camera) pane to set the dish circle: press at the centre,
drag to the edge. Keys: v view · [ ] window · - = radius · r reset · s save · q quit

  python3 flow_view.py --cam 0
  python3 flow_view.py --video clip.mp4
"""

import argparse
import math
import os
import time
from collections import deque

import cv2
import numpy as np


class FlowReader:
    """Dense flow inside the dish, in dish radii per second.

    `update` takes a square grayscale crop of the dish (the circle inscribed
    in it) and the seconds since the previous crop."""

    def __init__(self, size=256, window_s=1.0):
        self.size = size
        self.window_s = window_s
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self.x = (xx - c) / (size / 2.0)
        self.y = (c - yy) / (size / 2.0)          # y up, so ccw is positive
        self.r = np.hypot(self.x, self.y)
        self.mask = self.r < 0.95
        self.inner = self.r < 0.92                # derivatives need a neighbour on each side
        self.fit = self.mask & (self.r > 0.12)    # the centre only adds noise to spin
        self.reset()

    def reset(self):
        self.prev = None
        self.v_now = None
        self.avg = None
        self.avg_speed = None
        self.curl = None
        self.div = None
        self.coh_map = None

    def _rates(self, field):
        m = self.fit
        x, y = self.x[m], self.y[m]
        vx, vy = field[..., 0][m], field[..., 1][m]
        r2 = np.sum(x * x + y * y)
        # Least-squares fit of a rigid turn v = ω(−y, x) and a uniform
        # swelling v = k(x, y).
        spin = float(np.sum(x * vy - y * vx) / r2)
        breathe = float(np.sum(x * vx + y * vy) / r2)
        return spin, breathe

    def update(self, gray, dt):
        g = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.prev is None or dt <= 0:
            self.prev = g
            return None
        f = self.dis.calc(self.prev, g, None)
        self.prev = g

        # px/frame with image y down → dish radii/s with y up.
        k = 1.0 / (self.size / 2.0) / dt
        v = np.empty_like(f)
        v[..., 0] = f[..., 0] * k
        v[..., 1] = -f[..., 1] * k
        v[~self.mask] = 0
        speed = np.hypot(v[..., 0], v[..., 1])
        self.v_now = v

        a = 1.0 - math.exp(-dt / max(self.window_s, 1e-3))
        if self.avg is None:
            self._sum = np.zeros_like(v)
            self._sum_speed = np.zeros_like(speed)
            self._weight = 0.0
        self._sum += a * (v - self._sum)
        self._sum_speed += a * (speed - self._sum_speed)
        # The averages start from zero; dividing by the weight gathered so
        # far removes that warm-up lag, so the first second reads true.
        self._weight += a * (1.0 - self._weight)
        self.avg = self._sum / self._weight
        self.avg_speed = self._sum_speed / self._weight

        avg_mag = np.hypot(self.avg[..., 0], self.avg[..., 1])
        mean_speed = float(np.mean(self.avg_speed[self.mask]))
        coherence = float(np.mean(avg_mag[self.mask]) / mean_speed) if mean_speed > 0 else 0.0
        self.coh_map = avg_mag / (self.avg_speed + 0.05 * mean_speed + 1e-9)

        # Curl and divergence of the averaged field. The blur is normalised
        # by the blurred mask, so the zeros outside the dish don't drag the
        # field down at the wall and draw a false ring there. Rows run
        # downward, so d/dy (y up) is −d/drow.
        m = self.mask.astype(np.float32)
        wm = cv2.GaussianBlur(m, (0, 0), 2.0) + 1e-6
        sm = cv2.GaussianBlur(self.avg, (0, 0), 2.0) / wm[..., None]
        h = 2.0 / self.size
        dvx_drow, dvx_dx = np.gradient(sm[..., 0], h)
        dvy_drow, dvy_dx = np.gradient(sm[..., 1], h)
        self.curl = (dvy_dx + dvx_drow) * self.inner
        self.div = (dvx_dx - dvy_drow) * self.inner

        spin, breathe = self._rates(self.avg)
        spin_now, breathe_now = self._rates(v)
        return {
            "spin": spin, "breathe": breathe,
            "spin_now": spin_now, "breathe_now": breathe_now,
            "coherence": coherence,
            "speed": float(np.mean(speed[self.mask])),
        }


# ── display ──────────────────────────────────────────────────────────────────

VIEWS = ["drift", "instant", "curl", "divergence", "coherence"]
D = 480          # side of the flow pane
STRIP_H = 110


def _signed_overlay(base_gray, field, mask):
    vals = field[mask]
    scale = float(np.percentile(np.abs(vals), 98)) if vals.size else 0.0
    scale = scale if scale > 0 else 1.0
    n = np.clip(field / scale, -1, 1)
    col = np.zeros(field.shape + (3,), np.float32)
    col[..., 2] = np.clip(n, 0, 1)        # red: positive
    col[..., 0] = np.clip(-n, 0, 1)       # blue: negative
    col[~mask] = 0
    col = cv2.resize((col * 255).astype(np.uint8), (D, D), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(base_gray, 0.45, col, 0.85, 0), scale


def _arrows(img, field, mask, size, colour):
    step = 16
    s = D / size
    mags = np.hypot(field[..., 0], field[..., 1])[mask]
    p95 = float(np.percentile(mags, 95)) if mags.size else 0.0
    if p95 <= 0:
        return 0.0
    gain = step * s * 1.2 / p95
    for i in range(step // 2, size, step):
        for j in range(step // 2, size, step):
            if not mask[i, j]:
                continue
            vx, vy = field[i, j]
            x0, y0 = j * s, i * s
            x1, y1 = x0 + vx * gain, y0 - vy * gain
            cv2.arrowedLine(img, (int(x0), int(y0)), (int(x1), int(y1)),
                            colour, 1, cv2.LINE_AA, tipLength=0.3)
    return p95


def _strip(hist, width):
    img = np.zeros((STRIP_H, width, 3), np.uint8)
    if len(hist) < 2:
        return img
    arr = np.array(hist)
    mid = STRIP_H // 2
    cv2.line(img, (0, mid), (width, mid), (60, 60, 60), 1)
    lim = max(float(np.max(np.abs(arr[:, :2]))), 1e-3)
    xs = np.linspace(0, width - 1, len(arr)).astype(int)

    def poly(ys, colour):
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, colour, 1, cv2.LINE_AA)

    poly(mid - arr[:, 0] / lim * (mid - 6), (0, 210, 255))        # spin
    poly(mid - arr[:, 1] / lim * (mid - 6), (120, 220, 120))      # breathe
    poly((STRIP_H - 4) - arr[:, 2] * (STRIP_H - 8), (235, 235, 235))  # coherence
    cv2.putText(img, f"spin (yellow)  breathe (green)  +/-{lim:.3g}     coherence (white) 0-1", (6, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--video", type=str, default=None, help="read a video file instead")
    ap.add_argument("--circle", type=str, default=None,
                    help="cx,cy,r in camera pixels — printed whenever you set one")
    ap.add_argument("--window", type=float, default=1.0,
                    help="averaging window in seconds (default 1)")
    ap.add_argument("--size", type=int, default=256,
                    help="flow resolution across the dish (default 256)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video) if args.video else cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video or f'camera {args.cam}'}")
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    file_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if args.video else None

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("first read failed")
    fh, fw = frame.shape[:2]
    if args.circle:
        cx, cy, cr = (float(t) for t in args.circle.split(","))
    else:
        cx, cy, cr = fw / 2, fh / 2, min(fw, fh) / 2 * 0.9
    circle = [cx, cy, cr]

    reader = FlowReader(size=args.size, window_s=args.window)
    left_s = D / fh
    left_w = int(fw * left_s)
    drag = {"on": False}

    def announce():
        print(f"circle: --circle {circle[0]:.0f},{circle[1]:.0f},{circle[2]:.0f}")

    def on_mouse(ev, x, y, flags, _):
        if x >= left_w or y >= D:
            return
        fx, fy = x / left_s, y / left_s
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag["on"] = True
            circle[0], circle[1] = fx, fy
        elif ev == cv2.EVENT_MOUSEMOVE and drag["on"]:
            circle[2] = max(8.0, math.hypot(fx - circle[0], fy - circle[1]))
        elif ev == cv2.EVENT_LBUTTONUP and drag["on"]:
            drag["on"] = False
            reader.reset()
            announce()

    win = "dish flow"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    view = 0
    hist = deque(maxlen=600)
    last_t = time.monotonic()
    fps = 0.0
    stats = None
    while True:
        if args.video:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                reader.reset()
                continue
            dt = file_dt
        else:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            dt, last_t = now - last_t, now
        fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps

        side = int(round(2 * circle[2]))
        crop = cv2.getRectSubPix(frame, (side, side), (circle[0], circle[1]))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if not drag["on"]:
            s = reader.update(gray, dt)
            if s is not None:
                stats = s
                hist.append((s["spin"], s["breathe"], s["coherence"]))

        # left: the camera, with the circle
        left = cv2.resize(frame, (left_w, D))
        cv2.circle(left, (int(circle[0] * left_s), int(circle[1] * left_s)),
                   int(circle[2] * left_s), (0, 220, 255), 1, cv2.LINE_AA)

        # right: the dish, with the chosen view
        base = cv2.cvtColor(cv2.resize(gray, (D, D)), cv2.COLOR_GRAY2BGR)
        name = VIEWS[view]
        note = ""
        right = base.copy()
        if reader.avg is not None and reader.curl is not None:
            if name == "drift":
                p = _arrows(right, reader.avg, reader.mask, reader.size, (0, 220, 255))
                note = f"arrow p95 = {p:.3g} radii/s"
            elif name == "instant":
                p = _arrows(right, reader.v_now, reader.mask, reader.size, (255, 220, 0))
                note = f"arrow p95 = {p:.3g} radii/s"
            elif name == "curl":
                right, sc = _signed_overlay(base, reader.curl, reader.mask)
                note = f"red ccw / blue cw   +/-{sc:.3g} /s"
            elif name == "divergence":
                right, sc = _signed_overlay(base, reader.div, reader.mask)
                note = f"red out / blue in   +/-{sc:.3g} /s"
            else:
                c = np.clip(reader.coh_map, 0, 1)
                c[~reader.mask] = 0
                cm = cv2.applyColorMap(cv2.resize((c * 255).astype(np.uint8), (D, D)),
                                       cv2.COLORMAP_VIRIDIS)
                right = cv2.addWeighted(base, 0.35, cm, 0.8, 0)
                note = "dark = shimmer, bright = drift"

        lines = [f"{name}   (v)   window {reader.window_s:g}s   {fps:4.1f} fps"]
        if stats:
            lines += [
                f"spin     {stats['spin']:+.3f} rad/s  ({stats['spin'] * 60 / (2 * math.pi):+.2f} rpm)",
                f"breathe  {stats['breathe']:+.3f} /s",
                f"coherence {stats['coherence']:.2f}   speed {stats['speed']:.3f} radii/s",
            ]
        if note:
            lines.append(note)
        for i, t in enumerate(lines):
            cv2.putText(right, t, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(right, t, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (240, 240, 240), 1, cv2.LINE_AA)

        top = np.hstack([left, right])
        out = np.vstack([top, _strip(hist, top.shape[1])])
        cv2.imshow(win, out)

        wait = max(1, int(1000 * file_dt)) if args.video else 1
        key = cv2.waitKey(wait) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("v"):
            view = (view + 1) % len(VIEWS)
        elif key == ord("["):
            reader.window_s = max(0.25, reader.window_s / 2)
        elif key == ord("]"):
            reader.window_s = min(16.0, reader.window_s * 2)
        elif key == ord("r"):
            reader.reset()
            hist.clear()
        elif key in (ord("-"), ord("=")):
            circle[2] = max(8.0, circle[2] * (0.97 if key == ord("-") else 1.03))
            reader.reset()
            announce()
        elif key == ord("s"):
            os.makedirs("flow_snapshots", exist_ok=True)
            path = time.strftime("flow_snapshots/flow_%Y%m%d_%H%M%S.png")
            cv2.imwrite(path, out)
            print("saved", path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
