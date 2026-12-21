"""Camera-driven neuron metaphor. Read-only: never changes drive or controller.

Nodes sample fixed dish regions. Contrast lights nodes; local frame differences
trigger flashes. Lines show nearby coactivity, not fitted neural connections.
"""
import math
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw


class WaterNeurons:
    def __init__(self, model_readout=False):
        self.model_readout = model_readout
        self.visible = True
        self.points = [(0., 0.)] + [
            (r * math.cos(a), r * math.sin(a))
            for r, n in ((.32, 8), (.64, 16), (.86, 24))
            for a in np.arange(n) * (2 * math.pi / n)]
        p = np.asarray(self.points)
        self.edges = [(i, j) for i in range(len(p)) for j in range(i)
                      if np.linalg.norm(p[i] - p[j]) < .36
                      or ((i+j) % 17 == 0 and np.linalg.norm(p[i]-p[j]) < 1.3)]
        self.activity = np.zeros(len(p))
        self.flash = self.activity.copy()
        self.last_spike = np.full(len(p), -100.)
        self.events = deque()
        self.previous = None
        self.key = None
        self.last = None
        self.rendered = -100.

    def toggle(self, _event=None):
        if self.model_readout:
            self.visible = not self.visible

    def update(self, gray, cx, cy, radius, now):
        key = (gray.shape, round(cx, 1), round(cy, 1), round(radius, 1))
        side = 96
        # Sampling in normalized dish coordinates keeps node positions stable.
        axis = np.linspace(-1, 1, side, dtype=np.float32)
        x, y = np.meshgrid(axis, axis)
        crop = cv2.remap(np.asarray(gray, dtype=np.float32) / 255.,
                         (cx + x * radius).astype(np.float32),
                         (cy + y * radius).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        reset = key != self.key or self.last is None or now - self.last > 1.
        dt = max(0., now - self.last) if self.last is not None else 0.
        if reset:
            self.previous = crop.copy()
            self.activity[:] = 0
            self.flash[:] = 0
            self.events.clear()
            self.last_spike[:] = -100.
        # Reject a global illumination shift before computing change.
        delta = crop - self.previous
        delta -= np.median(delta[x*x + y*y < .9**2])
        alpha = 1 - math.exp(-dt / .18)
        self.flash *= math.exp(-dt / .35)
        for i, (px, py) in enumerate(self.points):
            patch = (x-px)**2 + (y-py)**2 < .12**2
            contrast = float(np.std(crop[patch]))
            change = float(np.mean(np.abs(delta[patch])))
            value = min(1., max(0., contrast - .005) / .12)
            self.activity[i] += alpha * (value - self.activity[i])
            if not reset and change > .025 and now - self.last_spike[i] > .25:
                self.flash[i] = min(1., change / .08)
                self.last_spike[i] = now
                self.events.append((now, i))
        while self.events and now - self.events[0][0] > 6:
            self.events.popleft()
        self.previous, self.key, self.last = crop, key, now

    def render(self, w, h, now):
        im = Image.new('RGB', (w, h), '#080e19')
        d = ImageDraw.Draw(im)
        d.text((9, 6), 'WATER / LIVE NETWORK', fill='#c8e6f4')
        # Layered schematic of measured regional signals, not a trained MLP.
        groups = np.array_split(np.arange(len(self.points)), 12)
        contrast = np.array([self.activity[g].mean() for g in groups])
        change = np.array([self.flash[g].mean() for g in groups])
        output = np.array([self.activity.mean(), self.flash.mean(),
                           np.mean(self.flash > .1)])
        values = [contrast, change, output]
        colors = [(65, 190, 255), (135, 110, 255), (55, 240, 190)]
        xs = [w*.13, w*.51, w*.87]
        top, bottom = 39, h-37
        positions = [[(xs[k], float(y)) for y in np.linspace(top, bottom, len(v))]
                     for k, v in enumerate(values)]
        for k, title in enumerate(('CONTRAST', 'CHANGES', 'READOUT')):
            d.text((int(xs[k])-25, 23), title, fill='#839eb7')
        # Schematic links emphasize simultaneous measurements. They do not
        # imply that contrast causes a change or that learned weights exist.
        for layer in range(2):
            for i, a in enumerate(positions[layer]):
                for j, b in enumerate(positions[layer+1]):
                    strength = min(values[layer][i], values[layer+1][j])
                    color = (int(23+50*strength), int(39+100*strength), int(65+125*strength))
                    d.line((a, b), fill=color)
                    # Animate only following measured changes.
                    event = self.last_spike[groups[i % len(groups)]].max()
                    age = now-event
                    if 0 <= age < .4 and strength > .04:
                        u = age/.4
                        xx, yy = a[0]*(1-u)+b[0]*u, a[1]*(1-u)+b[1]*u
                        d.ellipse((xx-1, yy-1, xx+1, yy+1), fill='#b9ffea')
        for layer, nodes in enumerate(positions):
            base = colors[layer]
            for i, (x, y) in enumerate(nodes):
                a = min(1., float(values[layer][i]))
                r = 3.0 if layer < 2 else 6.0
                if a > .15:
                    rr = r+2+a*3
                    d.ellipse((x-rr, y-rr, x+rr, y+rr),
                              outline=tuple(int(c*(.2+.4*a)) for c in base))
                d.ellipse((x-r, y-r, x+r, y+r),
                          fill=tuple(int(c*(.25+.75*a)) for c in base), outline=base)
                if layer == 2:
                    label = ('texture', 'change', 'active')[i]
                    d.text((x-17, y+9), label, fill='#9cb4c9')
        d.text((9, h-24), 'Camera signals / schematic connections', fill='#839eb7')
        d.text((9, h-12), 'Click for model readout' if self.model_readout else 'Live regional activity',
               fill='#526e86')
        self.rendered = now
        return im
