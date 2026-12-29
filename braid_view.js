// Draws live_weaver.py's ropes in the browser (WebGL2). Used by the weaver's own page and made to
// lie over the website's video:
//
//   const layer = new BraidView({ box: element, url: 'braid', delay: () => seconds, on: head => {} });
//   layer.start(); layer.stop();
//
// It puts two canvases in `box` (one weave melts into the next). A braid keeps its points from one
// message to the next, so between messages every point simply glides to its new place.
"use strict";
(() => {
const VERT = `#version 300 es
in vec2 at; in vec2 out_; in vec4 body; in vec3 along;   // body: half width, height, hue, colour; along: side, arc, loop length
uniform float side, px, fit; out vec4 b; out vec3 a; out float rim;
void main() { rim = max(1.1, 1.0 / px); b = body; a = along;
  vec2 p = ((at + out_ * along.x * (body.x + rim)) / side * 2.0 - 1.0) * fit;
  gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;
const FRAG = `#version 300 es
precision highp float; in vec4 b; in vec3 a; in float rim; uniform float t, laid, px, beat; out vec4 o;
vec3 tone(float h, float s) { return mix(vec3(1.0), clamp(abs(fract(h + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0), s); }
void main() {
  float where = a.y / a.z; if (where > laid) discard;
  float across = a.x * (b.x + rim), d = abs(across);
  if (d > b.x) { o = vec4(0.012, 0.014, 0.03, 1.0); gl_FragDepth = 0.5 - 0.5 * (b.y * 0.7 - 0.2); return; }
  float x = clamp(across / b.x, -1.0, 1.0), round_ = sqrt(max(0.0, 1.0 - x * x));
  float light = sqrt(max(0.0, 1.0 - (x + 0.25) * (x + 0.25))) * 0.7 + 0.3;
  float strands = 1.0 - 0.16 * smoothstep(1.4, 3.0, px * b.x) * (0.5 + 0.5 * cos(a.y * 2.42 / max(b.x, 1.0) + x * 2.6));
  vec3 c = tone(b.z, b.w) * light * strands * (0.62 + 0.19 * (b.y + 1.0)) + max(light - 0.9, 0.0) * 2.6;
  float many = max(1.0, floor(a.z / beat)), run = fract(where * many - t * 0.11);         // light running along the loop
  c += (0.55 * tone(b.z, b.w * 0.5) + 0.25) * exp(-pow((run - 0.5) * a.z / many / (beat * 0.05), 2.0)) * light;
  c += vec3(1.0) * smoothstep(0.012, 0.0, laid - where) * step(laid, 0.999);              // the end being laid down
  o = vec4(c, 1.0); gl_FragDepth = 0.5 - 0.5 * (b.y * 0.7 + 0.2 * round_); }`;

class Sheet {                                      // one weave on one canvas
  constructor(canvas) {
    this.canvas = canvas; canvas.style.opacity = 0; this.count = 0; this.fit = 1;
    const gl = this.gl = canvas.getContext('webgl2', { alpha: true, antialias: true, premultipliedAlpha: true });
    if (!gl) throw new Error('no WebGL2');
    const make = (kind, src) => { const s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, make(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p); gl.enable(gl.DEPTH_TEST);
    this.u = Object.fromEntries(['side', 'px', 't', 'laid', 'fit', 'beat'].map(k => [k, gl.getUniformLocation(p, k)]));
    this.places = gl.createBuffer(); this.looks = gl.createBuffer(); this.order = gl.createBuffer();
    const wire = (buffer, parts) => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); const step = 4 * parts.reduce((n, q) => n + q[1], 0); let from = 0;
      for (const [k, n] of parts) { const i = gl.getAttribLocation(p, k); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, step, from); from += 4 * n; } };
    wire(this.places, [['at', 2], ['out_', 2]]); wire(this.looks, [['body', 4], ['along', 3]]);
  }
  load(w) {                                        // w: head {side, lengths, points}, xy (px of side), half, high, hue, sat, step?
    const { head, half, high, hue, sat } = w, many = head.points + head.lengths.length;
    const L = new Float32Array(many * 14), I = new Uint32Array(head.points * 6);
    this.head = head; this.side = head.side; this.xy = Float32Array.from(w.xy); this.to = this.xy; this.V = new Float32Array(many * 8); this.still = false;
    let v = 0, i = 0, first = 0, base = 0;
    for (const n of head.lengths) {
      const arc = new Float32Array(n + 1);
      for (let k = 1; k <= n; k++) { const a = 2 * (first + k - 1), b = 2 * (first + k % n); arc[k] = arc[k - 1] + Math.hypot(w.xy[b] - w.xy[a], w.xy[b + 1] - w.xy[a + 1]); }
      for (let k = 0; k <= n; k++) {               // the last point is the first again: the loop closes
        const j = first + k % n;
        for (const s of [-1, 1]) { L.set([half[j], high[j], hue[j], sat[j], s, arc[k], arc[n] || 1], v); v += 7; }
        if (k < n) { const q = base + 2 * k; I.set([q, q + 1, q + 2, q + 1, q + 3, q + 2], i); i += 6; }
      }
      first += n; base += 2 * (n + 1);
    }
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.looks); gl.bufferData(gl.ARRAY_BUFFER, L, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.order); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
    this.count = I.length; this._place();
  }
  move(xy) { if (this.xy && xy.length === this.xy.length) { this.to = xy; this.still = false; } }
  glide(dt) {                                      // every point part of the way to where it should be
    if (this.still || this.to === this.xy) return;
    const k = 1 - Math.exp(-dt / .22), a = this.xy, b = this.to; let far = 0;
    for (let i = 0; i < a.length; i++) { const d = b[i] - a[i]; a[i] += k * d; if (d > far || -d > far) far = Math.abs(d); }
    this.still = far < .02; this._place();
  }
  _place() {
    const a = this.xy, V = this.V; let v = 0, first = 0;
    for (const n of this.head.lengths) {
      for (let k = 0; k <= n; k++) {
        const j = 2 * (first + k % n), p = 2 * (first + (k + n - 1) % n), q = 2 * (first + (k + 1) % n);
        let dx = a[q] - a[p], dy = a[q + 1] - a[p + 1]; const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
        for (let s = 0; s < 2; s++) { V[v++] = a[j]; V[v++] = a[j + 1]; V[v++] = -dy; V[v++] = dx; }
      }
      first += n;
    }
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.places); gl.bufferData(gl.ARRAY_BUFFER, V, gl.DYNAMIC_DRAW);
  }
  draw(t, laid) {
    const gl = this.gl, c = this.canvas, size = Math.min(1600, Math.round(c.clientWidth * Math.min(window.devicePixelRatio || 1, 2)));
    if (size && c.width !== size) c.width = c.height = size;
    gl.viewport(0, 0, size, size); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count || !size) return;
    const u = this.u; gl.uniform1f(u.side, this.side); gl.uniform1f(u.px, size * this.fit / this.side); gl.uniform1f(u.fit, this.fit);
    gl.uniform1f(u.t, t); gl.uniform1f(u.laid, laid); gl.uniform1f(u.beat, .4 * this.side);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}

const read = buffer => {                           // both kinds of message, to one shape (see live_weaver.py)
  const size = new DataView(buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size))), n = head.points;
  let at = 4 + size; const take = (T, k) => { const a = new T(buffer, at, k); at += a.byteLength; return a; };
  const places = take(Uint16Array, 2 * n), scale = head.kind === 'braid' ? head.side / 65535 : 1 / head.places, xy = Float32Array.from(places, v => v * scale);
  const half = Float32Array.from(take(Uint8Array, n), v => v / 40), high = Float32Array.from(take(Uint8Array, n), v => v / 127.5 - 1);
  if (head.kind !== 'braid') return { head, xy, half, high, hue: Float32Array.from(take(Uint8Array, n), v => v / 255), sat: Float32Array.from(take(Uint8Array, n), v => v / 255) };
  const hue = new Float32Array(n), sat = new Float32Array(n).fill(.52); let i = 0;    // a rope's own colour; a long one goes once through the colours
  head.lengths.forEach((k, r) => { const long = k > .12 * n; for (let j = 0; j < k; j++) hue[i++] = (head.hues[r] + (long ? j / k : 0)) % 1; });
  return { head, xy, half, high, hue, sat };
};

const MELT = 800, LAY = 3000;
class BraidView {
  constructor({ box, url, delay = () => 0, on = () => {}, fit }) {
    Object.assign(this, { box, url, delay, on, fit });
    this.canvases = [0, 1].map(() => { const c = document.createElement('canvas'); c.className = 'braid'; c.setAttribute('aria-hidden', 'true'); box.appendChild(c); return c; });
    this.sheets = this.canvases.map(c => new Sheet(c));
    this.calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.top = 0; this.running = 0; this._clear();
  }
  _clear() { this.queue = []; this.weave = null; this.had = 0; this.came = this.laying = 0; this.old = null; for (const s of this.sheets) { s.count = 0; s.canvas.style.opacity = 0; } }
  start() { if (this.on_) return; this.on_ = true; const run = ++this.running; this._clear(); this._follow(run); let last = performance.now();
    const frame = now => { if (run !== this.running) return; this._frame(now, Math.min(.1, (now - last) / 1000)); last = now; requestAnimationFrame(frame); }; requestAnimationFrame(frame); }
  stop() { this.on_ = false; this.running++; if (this.ask) this.ask.abort(); this._clear(); }
  async _follow(run) {
    let n = 0; const nap = ms => new Promise(r => setTimeout(r, ms));
    while (run === this.running) {
      if (document.hidden) { await nap(400); continue; }                  // nobody looking: let the weaver rest
      try {
        this.ask = new AbortController(); const late = setTimeout(() => this.ask.abort(), 15000);
        const r = await fetch(this.url + '?after=' + n, { cache: 'no-store', signal: this.ask.signal });
        if (!r.ok) throw new Error(r.status);
        const data = await r.arrayBuffer(); clearTimeout(late);
        const next = +r.headers.get('X-Weave'); if (next === n || run !== this.running) continue; n = next;
        const w = read(data), since = w.head.at ? w.head.now - w.head.at : 0;
        this.queue.push([performance.now() + Math.max(0, 1000 * this.delay() - since), w]);
        if (this.queue.length > 90) this.queue.splice(0, 30);
      } catch (e) { if (run !== this.running) return; this.on({ trouble: "The weaver isn't answering. Trying again." }); n = 0; await nap(1500); }
    }
  }
  _show(w, now) {
    const { head } = w; this.on(head);
    if (!head.points) { this._clear(); return; }
    const s = this.sheets[this.top];
    if (head.kind === 'braid' && head.weave === this.weave && s.count && s.head.points === head.points) { s.move(w.xy); return; }
    this.top ^= 1; const up = this.sheets[this.top], under = this.sheets[this.top ^ 1];
    up.fit = this.fit != null ? this.fit : head.frame || 1; up.load(w); up.canvas.style.zIndex = 2; under.canvas.style.zIndex = 1;
    this.came = now; this.old = under.count ? under : null;
    const blooms = head.crossings > 60 && head.crossings > 2 * this.had;                 // a pattern has just come up
    if (blooms || !this.old) this.laying = this.calm ? 0 : now;
    this.weave = head.weave; this.had = head.crossings;
  }
  _frame(now, dt) {
    while (this.queue.length && this.queue[0][0] <= now) this._show(this.queue.shift()[1], now);
    const melt = this.calm ? 1 : Math.min(1, (now - this.came) / MELT), laid = this.laying ? Math.min(1, (now - this.laying) / LAY) : 1, t = this.calm ? 0 : now / 1000;
    const s = this.sheets[this.top]; if (!s.count) return;
    s.glide(dt); s.draw(t, laid * (2 - laid)); s.canvas.style.opacity = laid < 1 ? 1 : melt;
    if (this.old) { if (melt < 1 && laid >= 1) { this.old.draw(t, 1); this.old.canvas.style.opacity = 1; } else { this.old.canvas.style.opacity = 0; this.old.count = 0; this.old = null; } }
  }
}
window.BraidView = BraidView;
})();
