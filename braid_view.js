// Draws live_weaver.py's ropes in the browser (WebGL2). Used by the weaver's own page and made to
// lie over the website's video:
//
//   const layer = new BraidView({ box: element, url: 'braid', delay: () => seconds, on: head => {} });
//   layer.start(); layer.stop();
//
// For a small picture: `fat` (thicker ropes; from 1.5 up they also glow more evenly), `pace` (least ms between two messages) and `seen` (is
// anybody looking? if not it neither asks nor draws) may be numbers or functions that give them.
//
// It puts two canvases in `box`. A lace is woven from nothing each time: there the new one melts over the
// old. A braid is mended instead: every point has a name (live_weaver.py's `names`), so over a mend each
// keeps its place, speed, colour and light. New strands weave themselves in from where they are tied,
// over and under each other, and lost ones come undone the same way (Jeff, 12-29); and
// between messages every point simply glides to its new place. On top of that the ropes rock with the
// water: the weaver sends how each point's thread moves and lights up during one rock of the wave
// (sway.py), and it is played here over and over, ROCK seconds each.
"use strict";
(() => {
const PACE = 45, LONGEST = 4;                       // px a second a strand's end travels while it is woven in or comes undone; at most this many s for one
const TIP = .12, LOOSE = .8, RISE = .8, DYE = 2.5;  // s: from a strand's end to its full thickness; till it is pulled tight; for a band to come up over another or go down under it; for a colour to change
const VERT = `#version 300 es
in vec2 at; in vec2 out_; in vec2 lit;                                // lit: how bright its thread is now, the light running by
in vec4 body; in vec3 along; in vec3 dye0; in vec3 dye1; in vec3 grow;   // body: half width, height, its strands' twist, the height it had; along: side, arc, loop length; grow: when its end comes by, when it goes, whether it is a new strand
uniform float side, px, fit, fat, since, beat; out vec4 b; out vec3 a, dye; out float rim, glow, bead, tip;
void main() { rim = max(1.1, 1.0 / px); b = body; glow = clamp(lit.x, 0.0, 1.15); if (fat > 1.4) glow = 0.95 + 0.4 * (glow - 0.65);   // small: no rope may fade away
  float w = smoothstep(0.0, ${TIP.toFixed(2)}, since - grow.x) * smoothstep(0.0, ${TIP.toFixed(2)}, grow.y - since); tip = grow.z * (1.0 - smoothstep(0.1, 0.6, since - grow.x));
  if (beat > 0.0) b.x *= fat * (0.64 + 0.55 * glow) * w;
  else { b.x = mix(b.x, side / 150.0, 0.75) * fat * w; rim = max(fat > 1.4 ? 0.0 : rim, (fat > 1.4 ? 0.24 : 0.32) * b.x); }                          // a braid: even bands, and a clear gap beside the one on top
  rim *= min(1.0, 3.0 * w); b.y = mix(body.w, body.y, smoothstep(0.0, ${RISE.toFixed(2)}, since)); a = along; bead = lit.y;
  dye = mix(dye0, dye1, smoothstep(0.0, 1.0, since / ${DYE.toFixed(2)}));
  vec2 p = ((at + out_ * along.x * (b.x + rim)) / side * 2.0 - 1.0) * fit;
  gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;
const FRAG = `#version 300 es
precision highp float; in vec4 b; in vec3 a, dye; in float rim, glow, bead, tip; uniform float t, laid, px, beat, fat; out vec4 o;
void main() {
  float where = a.y / a.z; if (where > laid || px * b.x < 0.2) discard;
  float across = a.x * (b.x + rim), d = abs(across);
  float inside = clamp((b.x - d) * px + 0.5, 0.0, 1.0);                                       // its edge, softened over one pixel
  if (inside <= 0.0) { o = vec4(0.012, 0.014, 0.03, 1.0); gl_FragDepth = 0.5 - 0.5 * (b.y * 0.7 - 0.2); return; }
  float x = clamp(across / b.x, -1.0, 1.0), round_ = sqrt(max(0.0, 1.0 - x * x)), lean = x + 0.25, light = 1.0; vec3 c;
  if (beat > 0.0) {                                                                         // the lace: thin round cords
    light = sqrt(max(0.0, 1.0 - lean * lean)) * 0.7 + 0.3;
    float strands = 1.0 - 0.16 * smoothstep(1.4, 3.0, px * b.x) * (0.5 + 0.5 * cos(b.z + x * 2.6)), shine = 0.24 + 1.17 * glow;       // as bright as its thread is now
    c = dye * light * strands * (0.62 + 0.19 * (b.y + 1.0)) * shine + max(light - 0.9, 0.0) * 2.6 * min(shine, 1.0);
  } else {                                                                                  // the braid: flat bands with a line along both edges, as in Celtic knots (Jeff, 12-29)
    float soft = 1.0 / (px * b.x), at_ = abs(x), edge = smoothstep(0.60 - soft, 0.60 + soft, at_), groove = 1.0 - smoothstep(0.05, 0.05 + 1.6 * soft, abs(at_ - 0.60)); round_ = 0.0;
    c = mix(dye * 0.96, mix(dye, vec3(1.0), 0.45), edge) * (1.0 - 0.42 * groove * smoothstep(2.0, 4.0, px * b.x) * step(fat, 1.4));                 // tiny: no lines inside the bands, they only blur it
    c *= (0.50 + 0.72 * glow) * (0.62 + 0.38 * smoothstep(-0.95, 0.1, b.y));                // as bright as its thread is now; in shadow where it goes under
  }
  float run = bead;
  if (beat > 0.0) { float many = max(1.0, floor(a.z / beat)); run = exp(-pow((fract(where * many - t * 0.11) - 0.5) * a.z / many / (beat * 0.05), 2.0)); }
  c += (0.55 * mix(vec3(1.0), dye, 0.5) + 0.25) * run * light * (beat > 0.0 ? 1.0 : 0.4);                              // light running along the loop
  c += vec3(1.0) * smoothstep(0.012, 0.0, laid - where) * step(laid, 0.999);              // the end being laid down
  c += 0.45 * dye * tip * light;                                                     // the end of a strand that is being woven in
  c = min(c, 0.55 + 0.5 * c);                                                             // the brightest keep their colour
  o = vec4(mix(vec3(0.012, 0.014, 0.03), c, smoothstep(0.0, 0.8, px * b.x) * inside), 1.0); gl_FragDepth = 0.5 - 0.5 * (b.y * 0.7 + (d > b.x ? -0.2 : 0.2 * round_)); }`;     // thinner than a pixel: fainter

const WAVES = 13, CALM = .65, ROCK = 4;             // numbers per point (sway.py's read()), the light of a rope at rest, s
const PAD = 2;                                      // a piece that goes reaches this many points onto the rope it was tied to
const BEAT = 192, RUN = 21, SPOT = 9.6;             // the running lights: px between them, px a second, how long one is
const ease = (from, to, x) => { x = Math.min(1, Math.max(0, (x - from) / (to - from))); return x * x * (3 - 2 * x); };
const THIRD = [0, 2 / 3, 1 / 3], tone = (h, s, k) => 1 + s * (Math.min(1, Math.max(0, Math.abs(((h + THIRD[k]) % 1) * 6 - 3) - 1)) - 1);
const STATIC = [['body', 4], ['along', 3], ['dye0', 3], ['dye1', 3], ['grow', 3]], LIVE = [['at', 2], ['out_', 2], ['lit', 2]];
const wide = parts => parts.reduce((n, q) => n + q[1], 0);
const byName = new Int32Array(65536 * 6);           // where a named point was

class Sheet {                                      // the ropes on one canvas: closed loops, and pieces that are coming undone
  constructor(canvas) {
    this.canvas = canvas; canvas.style.opacity = 0; this.count = 0; this.fit = this.fat = 1;
    const gl = this.gl = canvas.getContext('webgl2', { alpha: true, antialias: true, premultipliedAlpha: true });
    if (!gl) throw new Error('no WebGL2');
    const make = (kind, src) => { const s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, make(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p); gl.enable(gl.DEPTH_TEST);
    this.u = Object.fromEntries(['side', 'px', 't', 'laid', 'fit', 'fat', 'beat', 'since'].map(k => [k, gl.getUniformLocation(p, k)]));
    this.places = gl.createBuffer(); this.looks = gl.createBuffer(); this.order = gl.createBuffer();
    const wire = (buffer, parts) => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); let from = 0;
      for (const [k, n] of parts) { const i = gl.getAttribLocation(p, k); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 4 * wide(parts), from); from += 4 * n; } };
    wire(this.places, LIVE); wire(this.looks, STATIC);
  }

  // w: head {side, lengths, points}, xy (px of side), half, high, hue, sat; and of a braid names, waves.
  // With `on` the ropes that lie here go on in it: whoever has the same name takes over where it was.
  load(w, on = false) {
    const N = w.head.points, was = on && this.names && w.names && this.count ? { ...this } : null, strips = [], next = new Int32Array(N);
    for (const n of w.head.lengths) { const first = strips.length ? strips[strips.length - 1].first + strips[strips.length - 1].n : 0; strips.push({ first, n, closed: true }); for (let k = 0; k < n; k++) next[first + k] = first + (k + 1) % n; }
    const { from, goes } = was ? this._leave(was, w, next, strips) : { from: new Int32Array(N).fill(-1), goes: [] }, M = from.length;   // from: each point's old number, or -1
    const F = k => new Float32Array(k * M), xy = F(2), to = F(2), speed = F(2), half = F(1), high = F(1), dye0 = F(3), dye1 = F(3), comes = F(1).fill(-9), goesAt = F(1).fill(1e4), fresh = F(1), had = F(1), names = new Int32Array(M);
    to.set(w.xy); half.set(w.half); high.set(w.high); if (w.names) names.set(w.names);
    for (let j = 0; j < N; j++) for (let d = 0; d < 3; d++) dye1[3 * j + d] = tone(w.hue[j], w.sat[j], d);
    const dyed = was ? ease(0, 1, was.since / DYE) : 1, risen = was ? ease(0, 1, was.since / RISE) : 1, way = new Int8Array(M).fill(1);
    for (let j = 0; j < M; j++) {
      const i = from[j], g = j < N ? j : goes[j - N];
      if (i < 0) { had[j] = high[j]; xy[2 * j] = to[2 * j]; xy[2 * j + 1] = to[2 * j + 1]; for (let d = 0; d < 3; d++) dye0[3 * j + d] = dye1[3 * j + d]; continue; }
      if (j >= N) { names[j] = was.names[i]; half[j] = was.half[i]; high[j] = was.high[i]; }
      for (let d = 0; d < 2; d++) { xy[2 * j + d] = was.xy[2 * i + d]; speed[2 * j + d] = was.speed[2 * i + d]; if (j >= N) to[2 * j + d] = g >= 0 ? to[2 * g + d] : was.to[2 * i + d]; }
      for (let d = 0; d < 3; d++) { dye0[3 * j + d] = was.dye0[3 * i + d] + (was.dye1[3 * i + d] - was.dye0[3 * i + d]) * dyed; if (j >= N) dye1[3 * j + d] = g >= 0 ? dye1[3 * g + d] : was.dye1[3 * i + d]; }
      comes[j] = was.comes[i] - was.since; goesAt[j] = Math.min(1e4, was.goesAt[i] - (j < N ? 0 : was.since)); fresh[j] = was.fresh[i]; had[j] = was.had[i] + (was.high[i] - was.had[i]) * risen;
    }
    if (was) for (const { first, n } of strips.filter(s => s.first < N)) {
      let last = 1;
      for (let q = 0; q < 2 * n; q++) {                                                          // which way it ran before (twice round: the first ones learn it from the last)
        const j = first + q % n, a = from[j], b = from[next[j]];
        if (a >= 0 && b >= 0) { if (was.next[a] === b) last = 1; else if (was.next[b] === a) last = -1; else if (q >= n) for (const e of [j, next[j]]) if (comes[e] < 0) { comes[e] = 0; fresh[e] = 0; } }     // else the link is new: it comes over the old piece that goes
        way[j] = last;
      }
    }
    if (was) this._times(strips, N, from, goes, next, to, comes, goesAt, fresh, w.head.side / 2);
    Object.assign(this, { head: w.head, side: w.head.side, points: N, total: M, strips, next, from, goes, way, xy, to, speed, half, high, dye0, dye1, comes, goesAt, fresh, had, names: w.names ? names : null, since: 0, still: false });
    this.over = goesAt.subarray(N).reduce((a, b) => Math.max(a, b), 0); this.tight = comes.reduce((a, b) => Math.max(a, b), 0) + LOOSE;
    this.shift = new Float32Array(2 * M);
    if (was) {                                                                                  // everything goes on from where it is seen
      const a = this._shape.call(was, was.xy, this), b = this._shape(xy);
      for (let j = 0; j < M; j++) if (from[j] >= 0) for (let d = 0; d < 2; d++) this.shift[2 * j + d] = a[2 * from[j] + d] - b[2 * j + d];
    }
    const off = Array.from({ length: N }, (_, j) => Math.hypot(to[2 * j] - xy[2 * j], to[2 * j + 1] - xy[2 * j + 1])).sort((a, b) => a - b);
    this.gentle = was ? Math.min(.7, Math.max(0, off[.9 * N | 0] - 3) / 14) : 0;                        // far to go: take longer over it
    this._sway(w, was); this._looks(was); this._lights(was); this._place();
  }
  // When each point of a new strand is woven in, and of a lost one comes undone: its end travels along it. It
  // starts from the tied end nearer to the middle of the dish, so the two strands of a thread go together.
  _times(strips, N, from, goes, next, to, comes, goesAt, fresh, c) {
    const off = j => Math.hypot(to[2 * j] - c, to[2 * j + 1] - c), step = (i, j) => Math.hypot(to[2 * i] - to[2 * j], to[2 * i + 1] - to[2 * j + 1]);
    const travel = (list, round) => {                                                             // s from its beginning to each point of a piece
      const n = list.length, way = [0]; for (let k = 1; k < n; k++) way.push(way[k - 1] + step(list[k - 1], list[k]));
      const far = way[n - 1], pace = Math.max(PACE, (round ? far / 2 : far) / LONGEST);
      if (round) { const k0 = list.reduce((b, j, k) => off(j) < off(list[b]) ? k : b, 0); return way.map(d => { d = Math.abs(d - way[k0]); return Math.min(d, far - d) / pace; }); }
      return way.map(d => (off(list[0]) <= off(list[n - 1]) ? d : far - d) / pace);
    };
    const prev = new Int32Array(N); for (let j = 0; j < N; j++) prev[next[j]] = j;
    for (const { first, n, closed } of strips) {
      if (first >= N) continue;
      const isNew = k => from[first + (k % n + n) % n] < 0; let start = 0; while (start < n && isNew(start)) start++;
      const set = (list, round) => travel(list, round).forEach((t, k) => { comes[list[k]] = t; fresh[list[k]] = 1; });
      if (start === n) { set(Array.from({ length: n }, (_, k) => first + k), true); continue; }
      for (let k = 1; k <= n; k++) if (isNew(start + k)) { const list = []; while (isNew(start + k)) list.push(first + (start + k++) % n); set(list, false); }
    }
    for (const { first, n, closed } of strips) {
      if (first < N || goesAt[first] < 1e3) continue;                                              // (it was coming undone already)
      const list = Array.from({ length: n }, (_, k) => first + k); let wait = 0;                    // what a new strand is to be tied to holds till that arrives
      for (const j of list) { const g = goes[j - N]; if (g >= 0) for (const e of [next[g], prev[g]]) if (from[e] < 0) wait = Math.max(wait, comes[e]); }
      const t = travel(list, closed), last = Math.max(...t); t.forEach((d, k) => goesAt[list[k]] = Math.max(wait + 2 * TIP, LOOSE) + last - d);
    }
  }
  // What of the old ropes has no place in the new ones: pieces that come undone, put after the new points.
  _leave(was, w, next, strips) {
    const N = w.head.points, from = Array(N), goes = [], here = new Int32Array(was.total).fill(-1);
    byName.fill(-1); for (let i = 0; i < was.points; i++) byName[was.names[i]] = i;
    for (let j = 0; j < N; j++) { from[j] = byName[w.names[j]]; if (from[j] >= 0) here[from[j]] = j; }
    byName.fill(-1); for (let j = 0; j < N; j++) byName[w.names[j]] = j;
    const piece = (list, closed) => { strips.push({ first: from.length, n: list.length, closed }); for (const i of list) { from.push(i); goes.push(byName[was.names[i]]); } };
    for (const { first, n, closed } of was.strips) {
      const all = Array.from({ length: n }, (_, k) => first + k);
      if (first >= was.points) { if (all.some(i => was.goesAt[i] > was.since)) piece(all, closed); continue; }                        // it was coming undone already
      const holds = all.map((i, k) => { const a = here[i], b = here[first + (k + 1) % n]; return a >= 0 && b >= 0 && (next[a] === b || next[b] === a); });   // from this point to the next
      const start = holds.indexOf(true);
      if (start < 0) { piece(all, true); continue; }
      for (let k = 0; k < n; k++) if (!holds[(start + k) % n]) {
        let e = k; while (!holds[(start + e) % n]) e++;                                           // the points k .. e, and a little of the ropes at both ends
        piece(Array.from({ length: e - k + 1 + 2 * PAD }, (_, q) => first + (start + k - PAD + q + n) % n), false); k = e;
      }
    }
    return { from: Int32Array.from(from), goes };
  }
  _sway(w, was) {
    const M = this.total, given = w.waves, old = was && was.waves;
    if (!w.head.sway && !old) { this.waves = this.sways = null; return; }
    const rest = new Float32Array(WAVES); rest[8] = CALM; const now = new Float32Array(WAVES * M), then = new Float32Array(WAVES * M);
    for (let j = 0; j < M; j++) {
      const k = WAVES * j, i = this.from[j], row = given && j < this.points && given[k + 8] === given[k + 8] ? given.subarray(k, k + WAVES) : old && w.head.sway && i >= 0 ? was.sways.subarray(WAVES * i, WAVES * (i + 1)) : rest;
      then.set(row, k); now.set(old && i >= 0 ? old.subarray(WAVES * i, WAVES * (i + 1)) : i < 0 && was ? row : rest, k);
    }
    this.waves = now; this.sways = then;
  }
  _looks(was) {                                        // what doesn't change till the next mend
    const { strips, half, high, had, from, way, dye0, dye1, comes, goesAt, fresh, to } = this, twist = this.twist = new Float32Array(this.total); let v = 0, i = 0, base = 0, verts = 0, links = 0;
    for (const s of strips) { verts += 2 * (s.n + s.closed); links += s.n - !s.closed; }
    const L = new Float32Array(verts * wide(STATIC)), I = new Uint32Array(links * 6);
    for (const s of strips) {
      const { first, n, closed } = s, arc = s.arc = new Float32Array(n + 1), living = first < this.points; let turn = 0;
      for (let k = 1; k <= n; k++) { const a = 2 * (first + k - 1), b = 2 * (first + (closed ? k % n : Math.min(k, n - 1))); arc[k] = arc[k - 1] + Math.hypot(to[b] - to[a], to[b + 1] - to[a + 1]); }
      for (let k = 0; k < n + closed; k++) {                                                      // (of a loop the last point is the first again)
        const j = first + k % n, twisted = k === n ? twist[first] : was && from[j] >= 0 ? way[j] * was.twist[from[j]] : null;
        if (k) turn += 2.42 * (arc[k] - arc[k - 1]) / Math.max(half[j] * this.fat, 1);
        if (twisted != null) turn = twisted + 2 * Math.PI * Math.round((turn - twisted) / 2 / Math.PI);           // the strands' twist goes on as it was
        if (k < n) twist[j] = turn;
        for (let side = -1; side < 2; side += 2) {
          L[v++] = half[j]; L[v++] = high[j]; L[v++] = turn; L[v++] = had[j]; L[v++] = side; L[v++] = living ? arc[k] : 0; L[v++] = living ? arc[n] || 1 : 1;
          for (let d = 0; d < 3; d++) L[v++] = dye0[3 * j + d]; for (let d = 0; d < 3; d++) L[v++] = dye1[3 * j + d]; L[v++] = comes[j]; L[v++] = goesAt[j]; L[v++] = fresh[j];
        }
        if (k < n - !closed) { const q = base + 2 * k; I[i++] = q; I[i++] = q + 1; I[i++] = q + 2; I[i++] = q + 1; I[i++] = q + 3; I[i++] = q + 2; }
      }
      base += 2 * (n + closed); if (living) this.alive = i;
    }
    this.V = new Float32Array(verts * wide(LIVE)); this.looked = this.fat;
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.looks); gl.bufferData(gl.ARRAY_BUFFER, L, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.order); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
    this.count = i;
  }
  _lights(was) {                                       // the lights that run along a braid's ropes: each stays where it was, and runs on
    this.beads = []; this.spot = new Float32Array(this.total); if (!this.names) return;
    const of = j => this.strips.find(s => j >= s.first && j < s.first + s.n);
    if (was) {
      const now = new Map(); for (let j = this.total - 1; j >= 0; j--) if (this.from[j] >= 0) now.set(this.from[j], j);
      for (const b of was.beads) {
        const k = place(b.strip.arc, b.at), n = b.strip.n; let j = null;
        for (let d = 0; d < 2 * 15 && j == null; d++) { const q = k + (d & 1 ? -1 : 1) * (d + 1 >> 1); if (b.strip.closed || (q >= 0 && q < n)) j = now.get(b.strip.first + (q + n) % n); if (j === undefined) j = null; }
        if (j == null) continue;
        const strip = of(j), run = this.way[j]; this.beads.push({ strip, at: strip.arc[j - strip.first], v: b.v * run, lit: b.lit, goal: j < this.points ? b.goal : 0 });
      }
    }
    for (const strip of this.strips) if (strip.first < this.points) {
      const far = strip.arc[strip.n], want = Math.max(1, Math.floor(far / BEAT)), mine = this.beads.filter(b => b.strip === strip && b.goal);
      if (!mine.length) { for (let q = 0; q < want; q++) this.beads.push({ strip, at: far * (q + .5) / want, v: RUN, lit: was ? 0 : 1, goal: 1 }); continue; }
      for (; mine.length !== want;) {
        mine.sort((a, b) => a.at - b.at); const gap = mine.map((b, q) => q + 1 < mine.length ? mine[q + 1].at - b.at : far - b.at + mine[0].at);
        if (mine.length < want) { const q = gap.indexOf(Math.max(...gap)), b = { strip, at: (mine[q].at + gap[q] / 2) % far, v: RUN, lit: 0, goal: 1 }; mine.push(b); this.beads.push(b); }
        else { const q = gap.indexOf(Math.min(...gap)); mine[q].goal = 0; mine.splice(q, 1); }
      }
    }
  }
  _run(dt) {
    const spot = this.spot; if (!this.names) return; spot.fill(0);
    this.beads = this.beads.filter(b => b.goal || b.lit > .01);
    for (const b of this.beads) {
      const { first, n, arc, closed } = b.strip, far = arc[n] || 1;
      b.v += (RUN - b.v) * Math.min(1, 1.5 * dt); b.lit += (b.goal - b.lit) * Math.min(1, 2 * dt); b.at += b.v * dt; b.at = closed ? (b.at % far + far) % far : Math.min(far, Math.max(0, b.at));
      const k = place(arc, b.at);
      for (const go of [1, -1]) for (let q = go > 0 ? 0 : 1; q < n / 2; q++) {
        const at = k + go * q; if (!closed && (at < 0 || at >= n)) break;
        let d = Math.abs(arc[(at % n + n) % n] - b.at); if (closed) d = Math.min(d, far - d); if (d > 2.6 * SPOT && q > 1) break;
        spot[first + (at % n + n) % n] += b.lit * Math.exp(-((d / SPOT) ** 2));
      }
    }
  }
  move(xy) { this.to.set(xy); this.goes.forEach((g, k) => { if (g >= 0) for (let d = 0; d < 2; d++) this.to[2 * (this.points + k) + d] = xy[2 * g + d]; }); this.still = false; }
  rock(waves) {                                        // how it sways from now on (null: it comes to rest)
    if (!waves && !this.waves) return;
    const rest = () => { const a = new Float32Array(WAVES * this.total); for (let i = 8; i < a.length; i += WAVES) a[i] = CALM; return a; };
    if (!this.waves) this.waves = rest();
    if (!waves) this.sways = rest(); else { if (!this.sways) this.sways = rest(); this.sways.set(waves); }
  }
  glide(dt, soft, angle, real = dt) {                  // every point on its way to where it should be, on a soft spring
    soft += this.gentle * (1 - ease(1, 3, this.since));
    this.since += real;                                // (however slow the frames come, a piece must not take longer to come or go)
    if (!this.still) {
      const a = this.xy, b = this.to, v = this.speed, steps = Math.ceil(dt / .02), h = dt / steps, w = 2 / soft; let far = 0;
      for (let k = 0; k < steps; k++) for (let i = 0; i < a.length; i++) { const d = b[i] - a[i]; v[i] += h * w * (w * d - 2 * v[i]); a[i] += h * v[i]; far = Math.max(far, Math.abs(d), Math.abs(v[i]) * soft); }
      this.still = far < .02;
    }
    if (this.waves) { const a = this.waves, b = this.sways, k = 1 - Math.exp(-dt / 1.2); for (let i = 0; i < a.length; i++) a[i] += k * (b[i] - a[i]); }
    if (this.fat !== this.looked) this._looks(null);
    this._run(dt); this._place(angle);
  }
  _place(angle) {
    const V = this.V, W = this.waves, n = this.total, spot = this.spot; let a = this.xy, v = 0, lit = null;
    if (W && angle != null) {
      const c = Math.cos(angle), s = Math.sin(angle), c2 = c * c - s * s, s2 = 2 * c * s;
      if (!this.now || this.now.length !== 2 * n) { this.now = new Float32Array(2 * n); this.lit = new Float32Array(n); }
      for (let i = 0, k = 0; i < n; i++, k += WAVES) {
        this.now[2 * i + 1] = a[2 * i + 1] + c * W[k] + s * W[k + 1] + c2 * W[k + 2] + s2 * W[k + 3];
        this.now[2 * i] = a[2 * i] + c * W[k + 4] + s * W[k + 5] + c2 * W[k + 6] + s2 * W[k + 7];
        this.lit[i] = W[k + 8] + c * W[k + 9] + s * W[k + 10] + c2 * W[k + 11] + s2 * W[k + 12];
      }
      a = this.now; lit = this.lit;
    }
    if (this.names) a = this._shape(a);
    for (const { first, n, closed } of this.strips) for (let k = 0; k < n + closed; k++) {
      const i = first + k % n, j = 2 * i, p = 2 * (first + (closed ? (k + n - 1) % n : Math.max(0, k - 1))), q = 2 * (first + (closed ? (k + 1) % n : Math.min(n - 1, k + 1))), l0 = lit ? lit[i] : CALM;
      let dx = a[q] - a[p], dy = a[q + 1] - a[p + 1]; const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
      for (let s = 0; s < 2; s++) { V[v++] = a[j]; V[v++] = a[j + 1]; V[v++] = -dy; V[v++] = dx; V[v++] = l0; V[v++] = spot[i]; }
    }
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.places); gl.bufferData(gl.ARRAY_BUFFER, V, gl.DYNAMIC_DRAW);
  }
  _shape(a, how = this) {                              // the points as they are seen: slack, rounded, and what is left of where they were seen before the mend
    if (this.since < Math.max(this.tight, this.over)) a = how._loosen.call(this, a);
    a = how._round.call(this, a); const left = 1 - ease(0, .9, this.since);
    if (left > 0) for (let i = 0; i < a.length; i++) a[i] += left * this.shift[i];
    return a;
  }
  _loosen(a) {                                         // a strand is laid in wide curves and pulled tight behind its end; one that comes undone slackens first
    const out = Float32Array.from(a), now = this.since, b = this.to, R = 5;
    for (const { first, n, closed } of this.strips) for (let k = 0; k < n; k++) {
      const i = first + k, slack = Math.max(this.fresh[i] ? 1 - Math.abs(now - this.comes[i]) / LOOSE : 0, first < this.points ? 0 : 1 - Math.abs(this.goesAt[i] - now) / LOOSE); if (slack <= 0) continue;
      if (!closed && (k < R || k >= n - R)) continue;
      const p = 2 * (first + (k + n - R) % n), q = 2 * (first + (k + R) % n), s = .45 * slack * slack * (3 - 2 * slack);
      for (let d = 0; d < 2; d++) out[2 * i + d] += s * (b[2 * i + d] - (b[p + d] + b[q + d]) / 2);
    }
    return out;
  }
  _round(a) {                                          // the bands run in round curves
    let from = a, to = new Float32Array(a.length);
    for (let pass = 0; pass < 6; pass++) {
      for (const { first, n, closed } of this.strips) for (let k = 0; k < n; k++) {
        const j = 2 * (first + k), p = closed ? 2 * (first + (k + n - 1) % n) : 2 * (first + Math.max(0, k - 1)), q = closed ? 2 * (first + (k + 1) % n) : 2 * (first + Math.min(n - 1, k + 1)), end = !closed && (k === 0 || k === n - 1);
        for (let d = 0; d < 2; d++) to[j + d] = end ? from[j + d] : (from[p + d] + 2 * from[j + d] + from[q + d]) / 4;
      }
      [from, to] = [to, from === a ? new Float32Array(a.length) : from];
    }
    return from;
  }
  draw(t, laid) {
    const gl = this.gl, c = this.canvas, size = Math.min(1600, Math.round(c.clientWidth * (c.clientWidth < 200 ? Math.min(4.5, 2 * (window.devicePixelRatio || 1)) : Math.min(window.devicePixelRatio || 1, 2.5))));
    if (size && c.width !== size) c.width = c.height = size;
    gl.viewport(0, 0, size, size); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count || !size) return;
    const u = this.u; gl.uniform1f(u.side, this.side); gl.uniform1f(u.px, size * this.fit / this.side); gl.uniform1f(u.fit, this.fit); gl.uniform1f(u.fat, this.fat); gl.uniform1f(u.since, this.since);
    gl.uniform1f(u.t, t); gl.uniform1f(u.laid, laid); gl.uniform1f(u.beat, this.names ? 0 : .4 * this.side);
    gl.drawElements(gl.TRIANGLES, this.since < this.over ? this.count : this.alive, gl.UNSIGNED_INT, 0);
  }
}
const place = (arc, at) => { let a = 0, b = arc.length - 2; while (a < b) { const m = a + b + 1 >> 1; if (arc[m] <= at) a = m; else b = m - 1; } return a; };   // the point at or just before `at`

const read = buffer => {                           // both kinds of message, to one shape (see live_weaver.py)
  const size = new DataView(buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size))), n = head.points;
  let at = 4 + size; const take = (T, k) => { const a = new T(at % T.BYTES_PER_ELEMENT ? buffer.slice(at, at + k * T.BYTES_PER_ELEMENT) : buffer, at % T.BYTES_PER_ELEMENT ? 0 : at, k); at += a.byteLength; return a; };
  const places = take(Uint16Array, 2 * n), scale = head.kind === 'braid' ? head.side / 65535 : 1 / head.places, xy = Float32Array.from(places, v => v * scale);
  const half = Float32Array.from(take(Uint8Array, n), v => v / 40), high = Float32Array.from(take(Uint8Array, n), v => v / 127.5 - 1);
  if (head.kind !== 'braid') return { head, xy, half, high, hue: Float32Array.from(take(Uint8Array, n), v => v / 255), sat: Float32Array.from(take(Uint8Array, n), v => v / 255) };
  let ways = null, names = null, waves = null, hue = new Float32Array(n); const sat = new Float32Array(n).fill(.52);
  if (head.names === 'new') {                                                             // last in the message, but needed first
    const end = buffer.byteLength - n; hue = Float32Array.from(new Uint8Array(buffer, end, n), v => v / 255);
    ways = new Uint16Array(buffer.slice(end - 4 * n / 11, end)); names = new Int32Array(n);
    for (let g = 0, i = 0; i < n; g += 2) for (let k = 0; k < 11; k++, i++) { const w = ways[g + (k > 5)], c = w & 32767; names[i] = 6 * (k ? c : Math.min(c, c ^ (w > c ? 3 : 2))) + (k > 5 ? k - 6 : 5 - k); }     // braid.py's points()
  } else if (!head.names) { let i = 0; head.lengths.forEach((k, r) => { const long = k > .12 * n; for (let j = 0; j < k; j++) hue[i++] = (head.hues[r] + (long ? j / k : 0)) % 1; }); }
  if (head.sway === 'new' || head.sway === 'some') {
    const fresh = head.sway === 'some' ? new Set(head.fresh) : null, few = i => !fresh || fresh.has(names[i] / 24 | 0); let many = 0; for (let i = 0; i < n; i++) many += few(i);
    const rows = take(Int8Array, WAVES * many); waves = new Float32Array(WAVES * n).fill(NaN);
    for (let i = 0, r = 0; i < n; i++) if (few(i)) for (let k = 0; k < WAVES; k++) waves[WAVES * i + k] = rows[r++] / (k < 8 ? 8 : 100);
  }
  return { head, xy, half, high, hue, sat, names, waves };
};

const MELT = 800, LAY = 3000;
class BraidView {
  constructor({ box, url, delay = () => 0, on = () => {}, fit, fat = 1, pace = 0, seen = true }) {
    const now = v => typeof v === 'function' ? v : () => v;
    Object.assign(this, { box, url, delay, on, fit, fat: now(fat), pace: now(pace), seen: now(seen) });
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
      if (document.hidden || !this.seen()) { await nap(300); continue; }                  // nobody looking: let the weaver rest
      try {
        if (this.again) { this.again = false; n = 0; }
        this.ask = new AbortController(); const late = setTimeout(() => this.ask.abort(), 15000);
        const r = await fetch(this.url + '?after=' + n, { cache: 'no-store', signal: this.ask.signal });
        if (!r.ok) throw new Error(r.status);
        const data = await r.arrayBuffer(); clearTimeout(late);
        const next = +r.headers.get('X-Weave'); if (next === n || run !== this.running) continue; n = next;
        const w = read(data), since = w.head.at ? w.head.now - w.head.at : 0;
        this.queue.push([performance.now() + Math.max(0, 1000 * this.delay() - since), w]);
        if (this.queue.length > 90) this.queue.splice(0, 30);
        for (const from = performance.now(); run === this.running && performance.now() - from < this.pace();) await nap(100);
      } catch (e) { if (run !== this.running) return; this.on({ trouble: "The weaver isn't answering. Trying again." }); n = 0; await nap(1500); }
    }
  }
  _show(w, now) {
    const { head } = w; this.on(head);
    if (!head.points) { this._clear(); return; }
    const s = this.sheets[this.top];
    if (head.kind === 'braid' && head.weave === this.weave && s.count && s.points === head.points) { s.move(w.xy); if (w.waves || !head.sway) s.rock(w.waves); return; }
    if (head.names === 'same') { this.again = true; return; }                             // a mend we have not seen: ask for all of it
    if (w.names && s.names && s.count) { s.load(w, !this.calm); this.weave = head.weave; this.had = head.crossings; return; }
    this.top ^= 1; const up = this.sheets[this.top], under = this.sheets[this.top ^ 1];
    up.fit = this.fit != null ? this.fit : head.frame || 1; up.fat = this.fat(); up.load(w); up.canvas.style.zIndex = 2; under.canvas.style.zIndex = 1;
    this.came = now; this.old = under.count ? under : null;
    const blooms = head.crossings > 60 && head.crossings > 2 * this.had;                 // a pattern has just come up
    if (blooms || !this.old) this.laying = this.calm ? 0 : now;
    this.weave = head.weave; this.had = head.crossings;
  }
  _frame(now, dt) {
    const real = Math.max(dt, Math.min(5, (now - (this.then || now)) / 1000)); this.then = now;
    if (!this.seen()) return;
    const wait = w => w.names && w.head.weave !== this.weave && this.laying && now - this.laying < LAY;       // no mending while it is being laid down
    while (this.queue.length && this.queue[0][0] <= now && !wait(this.queue[0][1])) this._show(this.queue.shift()[1], now);
    const melt = this.calm ? 1 : Math.min(1, (now - this.came) / MELT), laid = this.laying ? Math.min(1, (now - this.laying) / LAY) : 1, t = this.calm ? 0 : now / 1000;
    const s = this.sheets[this.top]; if (!s.count) return;
    for (const q of this.sheets) q.fat = this.fat();
    const turn = this.calm ? null : 2 * Math.PI * now / 1000 / ROCK;
    s.glide(dt, .22 + this.pace() / 2500, turn, real); if (this.old) this.old.glide(dt, .22, turn); s.draw(t, laid * (2 - laid)); s.canvas.style.opacity = laid < 1 ? 1 : melt;
    if (this.old) { if (melt < 1 && laid >= 1) { this.old.draw(t, 1); this.old.canvas.style.opacity = Math.min(1, 2 - 2 * melt); } else { this.old.canvas.style.opacity = 0; this.old.count = 0; this.old = null; } }
  }
}
window.BraidView = BraidView;
})();
