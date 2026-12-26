/**
 * The horizon: one arc, a different world for each idea. Canvas 2D, no dependencies.
 * Every scene is drawn in polar coordinates around a circle whose top is the horizon line:
 * at(r, a) is the point at radius r and angle a from the vertical. The expensive textures (cache blocks, ink cells,
 * the quantized planet) are painted once into sprites and only placed each frame.
 */
export type SceneId = 'paper' | 'kernels' | 'attention' | 'kv' | 'batching' | 'sampling' | 'quantization' | 'routing';
export interface Pointer { x: number; y: number; on: boolean; clicks: { x: number; y: number }[] }
export interface Frame { ctx: CanvasRenderingContext2D; w: number; h: number; t: number; dt: number; R: number; cx: number; cy: number; p: Pointer; ink: { ink: string; blue: string; faint: string; paper: string } }
type Draw = (f: Frame) => void;

const TAU = Math.PI * 2;
const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const mix = (a: number, b: number, u: number) => a + (b - a) * u;
export const ease = (u: number) => 1 - (1 - clamp(u)) ** 3;
const rand = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const hash = (i: number, j: number) => { const s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); };
const noise = (x: number, y: number) => {
  const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v);
  return mix(mix(hash(i, j), hash(i + 1, j), a), mix(hash(i, j + 1), hash(i + 1, j + 1), a), b);
};
const fbm = (x: number, y: number, n = 4) => { let s = 0, k = 0.5; for (let i = 0; i < n; i++) { s += k * noise(x, y); x = x * 2.03 + 11; y = y * 2.03 + 7; k /= 2; } return s; };

const at = (f: Frame, r: number, a: number) => [f.cx + r * Math.sin(a), f.cy - r * Math.cos(a)] as const;
const polar = (f: Frame, x: number, y: number) => ({ r: Math.hypot(x - f.cx, f.cy - y), a: Math.atan2(x - f.cx, f.cy - y) });
const span = (f: Frame) => Math.asin(Math.min(1, (f.w / 2 + 60) / f.R));
const arc = (f: Frame, r: number, a0: number, a1: number) => { f.ctx.beginPath(); f.ctx.arc(f.cx, f.cy, r, a0 - Math.PI / 2, a1 - Math.PI / 2); };

function sprite(w: number, h: number, paint: (c: CanvasRenderingContext2D) => void, scale = 2) {
  const cv = document.createElement('canvas');
  cv.width = Math.ceil(w * scale);
  cv.height = Math.ceil(h * scale);
  const c = cv.getContext('2d')!;
  c.scale(scale, scale);
  paint(c);
  return cv;
}
/** Place a sprite upright on the arc: its own up is away from the centre. */
function stamp(f: Frame, img: HTMLCanvasElement, r: number, a: number, w: number, h: number, alpha = 1, grow = 1) {
  if (alpha <= 0.004) return;
  const [x, y] = at(f, r, a), c = f.ctx;
  c.save();
  c.translate(x, y);
  c.rotate(a);
  c.scale(grow, grow);
  c.globalAlpha *= alpha;
  c.drawImage(img, -w / 2, -h / 2, w, h);
  c.restore();
}
/** A rectangle with slightly unsteady edges, as if drawn by hand. */
function wobble(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: () => number, amp: number) {
  const j = () => (r() - 0.5) * 2 * amp, pts: [number, number][] = [];
  const side = (x0: number, y0: number, x1: number, y1: number) => { for (let i = 0; i < 4; i++) pts.push([mix(x0, x1, i / 4) + j(), mix(y0, y1, i / 4) + j()]); };
  side(x, y, x + w, y); side(x + w, y, x + w, y + h); side(x + w, y + h, x, y + h); side(x, y + h, x, y);
  c.beginPath();
  pts.forEach((p, i) => { const q = pts[(i + 1) % pts.length]; const m: [number, number] = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; if (i === 0) c.moveTo(...m); else c.quadraticCurveTo(p[0], p[1], ...m); });
  c.quadraticCurveTo(pts[0][0], pts[0][1], (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2);
  c.closePath();
}
const glowSky = (f: Frame, rgb: string, a: number, reach = 190) => {
  const g = f.ctx.createRadialGradient(f.cx, f.cy, f.R - 6, f.cx, f.cy, f.R + reach);
  g.addColorStop(0, `rgba(${rgb},${a})`);
  g.addColorStop(0.35, `rgba(${rgb},${a * 0.28})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  // the sky only: everything outside the circle
  f.ctx.save();
  f.ctx.beginPath();
  f.ctx.rect(0, 0, f.w, f.h);
  f.ctx.arc(f.cx, f.cy, f.R - 1, 0, TAU, true);
  f.ctx.clip('evenodd');
  f.ctx.fillStyle = g;
  f.ctx.fillRect(0, 0, f.w, f.h);
  f.ctx.restore();
};
const fadeDown = (f: Frame, from = 0.72) => {
  const g = f.ctx.createLinearGradient(0, f.h * from, 0, f.h);
  g.addColorStop(0, 'rgba(3,4,7,0)');
  g.addColorStop(1, 'rgba(3,4,7,.8)');
  f.ctx.fillStyle = g;
  f.ctx.fillRect(0, 0, f.w, f.h);
};

/* ── Paper: a chip drawn in ink. Memory at both ends, cores between; each step fills the cores with ink. ── */
function paper(): Draw {
  let key = '', empty: HTMLCanvasElement[] = [], hatch: HTMLCanvasElement[] = [], blue: HTMLCanvasElement[] = [];
  const heat = new Map<number, number>();
  const CW = 45, CH = 35, PAD = 3, W = CW + PAD * 2, H = CH + PAD * 2;
  let born = -1;
  return (f) => {
    const { ctx: c, ink } = f;
    if (born < 0) born = f.t;
    if (key !== ink.ink + ink.blue) {
      key = ink.ink + ink.blue;
      const make = (seed: number, kind: 0 | 1 | 2) => sprite(W, H, (g) => {
        const r = rand(seed);
        wobble(g, PAD, PAD, CW, CH, r, 0.8);
        if (kind) {
          g.save();
          g.clip();
          if (kind === 2) { g.fillStyle = ink.blue; g.globalAlpha = 0.82; g.fillRect(0, 0, W, H); g.strokeStyle = ink.paper; g.globalAlpha = 0.2; g.lineWidth = 0.7; for (let i = -H; i < W; i += 2.6) { g.beginPath(); g.moveTo(i + r(), H); g.lineTo(i + H * 0.72 + r(), 0); g.stroke(); } }
          else { g.strokeStyle = ink.ink; g.globalAlpha = 0.42; g.lineWidth = 0.9; for (let y = 8; y < H; y += 5.4) { g.beginPath(); g.moveTo(0, y + r()); g.lineTo(W, y + r()); g.stroke(); } }
          g.restore();
        }
        wobble(g, PAD, PAD, CW, CH, rand(seed), 0.8);
        g.strokeStyle = ink.ink;
        g.globalAlpha = 0.72;
        g.lineWidth = 1.05;
        g.stroke();
      });
      empty = [1, 2, 3, 4].map((s) => make(s, 0));
      hatch = [5, 6, 7].map((s) => make(s, 1));
      blue = [1, 2, 3, 4].map((s) => make(s, 2));
    }
    const age = f.t - born, sweep = ease(age / 1.5) * (span(f) + 0.05);
    c.strokeStyle = ink.ink;
    c.lineWidth = 2;
    arc(f, f.R, -sweep, sweep);
    c.stroke();
    c.lineWidth = 1;
    c.globalAlpha = 0.6;
    c.setLineDash([6, 5]);
    arc(f, f.R - 14, -sweep, sweep);
    c.stroke();
    c.setLineDash([]);
    c.globalAlpha = 1;

    const pitch = 59 / (f.R - 40), n = Math.ceil(span(f) / pitch), rows = Math.ceil((f.h - (f.cy - f.R)) / 44) + 1;
    const chip = Math.min(8, Math.max(3, Math.floor(n * 0.72)));               // columns of cores on each side of the centre
    const CYCLE = 5.2, u = ((age - 1.8) % CYCLE) / CYCLE, step = Math.floor((age - 1.8) / CYCLE);
    const m = f.p.on ? polar(f, f.p.x, f.p.y) : null;
    for (let j = 0; j < rows; j++) {
      const r = f.R - 50 - j * 44;
      for (let i = -n; i <= n; i++) {
        const a = i * pitch, s = (((i * 7 + j * 3) % 4) + 4) % 4, d = Math.abs(i);
        const show = ease((age - 0.5 - d * 0.045 - j * 0.09) / 0.6);
        if (show <= 0) continue;
        const depth = clamp(1.12 - j * 0.13);
        if (d > chip) { stamp(f, hatch[s % 3], r, a, W, H, show * depth * 0.95); continue; }
        // weights arrive from both ends, the cores fill towards the middle, then they empty again
        const go = u - (1 - d / chip) * 0.3 - j * 0.018 - hash(i + step * 13, j) * 0.16;
        const work = age < 1.8 ? 0 : clamp(go * 16) * clamp((0.93 - u - hash(j, i) * 0.06) * 14) * (hash(i * 3 + step, j * 5) > 0.1 ? 1 : 0.25);
        const k = (i + 200) * 100 + j, near = m && Math.hypot((m.a - a) * r, m.r - r) < 62 ? 1 : 0;
        const w = mix(heat.get(k) ?? 0, near, 1 - Math.exp(-f.dt * (near ? 14 : 1.6)));
        heat.set(k, w);
        const fill = Math.max(work, w);
        stamp(f, empty[s], r, a, W, H, show * depth * (1 - fill * 0.4));
        stamp(f, blue[s], r, a, W, H, show * depth * fill);
      }
    }
  };
}

/* ── KV cache: one column per conversation. A block is added as it grows; when it ends, all its blocks are free again. ── */
function kv(): Draw {
  const W = 56, H = 40, G = 12, BW = W + G * 2, BH = H + G * 2;
  let lit: HTMLCanvasElement[] = [], dim: HTMLCanvasElement[] = [];
  interface Col { len: number; goal: number; cap: number; slots: number[]; wait: number; ending: number }
  const cols = new Map<number, Col>(), r = rand(42);
  const fresh = (i: number, first: boolean): Col => {
    const goal = Math.min(9, Math.round(5.6 + 2.2 * noise(i * 0.42 + 20, 3) + r() * 1.9));
    const len = first ? Math.max(4, goal - Math.floor(r() * 3)) : 0;
    return { len, goal, cap: Math.min(9, goal + 1), slots: Array.from({ length: 14 }, (_, k) => (k < len ? 1 : 0)), wait: r() * 1.4, ending: 0 };
  };
  const block = (seed: number, on: boolean) => sprite(BW, BH, (g) => {
    const q = rand(seed);
    wobble(g, G, G, W, H, q, 1.1);
    if (on) { g.save(); g.shadowColor = 'rgba(70,170,235,.75)'; g.shadowBlur = 20; g.fillStyle = '#123f63'; g.fill(); g.restore(); }
    g.save();
    g.clip();
    g.fillStyle = on ? '#1c5f90' : '#07141d';
    g.fillRect(0, 0, BW, BH);
    for (let x = G - 1; x < G + W + 1; x += 0.8) {                          // the fibres of the block
      const y0 = G + q() * H * 0.5, l = H * (0.25 + q() * 0.75), v = q();
      g.strokeStyle = on ? (v > 0.52 ? `rgba(148,218,255,${0.1 + v * 0.22})` : `rgba(6,30,54,${0.2 + v * 0.4})`) : `rgba(80,130,160,${v * 0.1})`;
      g.lineWidth = 0.9;
      g.beginPath();
      g.moveTo(x, y0);
      g.lineTo(x + (q() - 0.5) * 3, y0 + l);
      g.stroke();
    }
    const rim = g.createRadialGradient(BW / 2, BH / 2, H * 0.25, BW / 2, BH / 2, W * 0.62);
    rim.addColorStop(0, on ? 'rgba(10,50,86,.35)' : 'rgba(0,0,0,0)');
    rim.addColorStop(1, on ? 'rgba(120,214,255,.5)' : 'rgba(40,80,104,.16)');
    g.fillStyle = rim;
    g.fillRect(0, 0, BW, BH);
    g.restore();
    wobble(g, G + 0.6, G + 0.6, W - 1.2, H - 1.2, rand(seed), 1.1);
    g.strokeStyle = on ? '#8edcff' : 'rgba(74,118,142,.42)';
    g.lineWidth = on ? 1.7 : 1.1;
    g.stroke();
  });
  return (f) => {
    if (!lit.length) { lit = [11, 12, 13, 14, 15].map((s) => block(s, true)); dim = [11, 12, 13, 14, 15].map((s) => block(s, false)); }
    glowSky(f, '26,92,150', 0.2, 150);
    const base = f.R - 8.6 * 45, pitch = 67 / (f.R - 170), n = Math.ceil(span(f) / pitch);
    const m = f.p.on ? polar(f, f.p.x, f.p.y) : null, hot = m && m.r < f.R + 40 ? Math.round(m.a / pitch) : null;
    f.p.clicks.splice(0).forEach((q) => { const i = Math.round(polar(f, q.x, q.y).a / pitch), k = cols.get(i); if (k) k.ending = k.ending || 0.001; });
    for (let i = -n; i <= n; i++) {
      let k = cols.get(i);
      if (!k) cols.set(i, (k = fresh(i, true)));
      if (k.ending) {                                                      // the conversation is over: free the blocks, top first
        k.ending += f.dt;
        k.len = Math.min(k.len, Math.max(0, Math.ceil(k.len - f.dt * 0.001 - (k.ending > 0.055 ? 1 : 0))));
        if (k.ending > 0.055) k.ending = 0.001;
        if (k.len === 0) { const next = fresh(i, false); next.slots = k.slots; next.wait = 0.7 + r() * 0.9; cols.set(i, next); k = next; }
      } else if ((k.wait -= f.dt * (hot === i ? 2.6 : 1)) <= 0) {
        if (k.len < k.goal) { k.len++; k.wait = k.len < k.goal * 0.6 ? 0.14 + r() * 0.12 : 0.7 + r() * 1.1; }
        else k.ending = 0.001;
        if (k.len === k.goal) k.wait = 5 + r() * 14;
      }
      const a = i * pitch, seed = ((i % 5) + 5) % 5;
      for (let j = 0; j < Math.max(k.cap, Math.ceil(k.len)); j++) {
        const on = j < k.len ? 1 : 0, s = (k.slots[j] = mix(k.slots[j], on, 1 - Math.exp(-f.dt * (on ? 9 : 7)))), rr = base + j * 45, v = (seed + j * 2) % 5;
        stamp(f, dim[v], rr, a, BW, BH, 0.85);
        const fresh_ = on && s < 0.98 ? (1 - s) * 0.5 : 0;
        stamp(f, lit[v], rr + (1 - s) * 9, a, BW, BH, s * (hot === null || hot === i ? 1 : 0.72) * (0.93 + 0.07 * Math.sin(f.t * 1.3 + i + j)), 1 + fresh_ * 0.12);
        if (fresh_ > 0.02 || hot === i) { f.ctx.save(); f.ctx.globalCompositeOperation = 'lighter'; stamp(f, lit[v], rr + (1 - s) * 9, a, BW, BH, s * (fresh_ + (hot === i ? 0.22 : 0))); f.ctx.restore(); }
      }
    }
    fadeDown(f, 0.62);
  };
}

/* ── Kernels: a matrix in tiles; one tile is being computed. ── */
const VIRIDIS = [[38, 30, 86], [48, 80, 140], [32, 144, 140], [82, 196, 104], [240, 229, 60]];
const viridis = (u: number) => { const x = clamp(u) * 3.999, i = Math.floor(x), v = x - i; return VIRIDIS[i].map((c, k) => Math.round(mix(c, VIRIDIS[Math.min(4, i + 1)][k], v))).join(','); };
function kernels(): Draw {
  const done = new Map<number, number>();
  return (f) => {
    glowSky(f, '60,150,110', 0.16, 130);
    const S = 15, T = 5, pitch = S / f.R, n = Math.ceil(span(f) / pitch), rows = Math.ceil((f.h - (f.cy - f.R)) / S) + 1;
    const m = f.p.on ? polar(f, f.p.x, f.p.y) : null, k = Math.floor(f.t * 2.4);
    const ti = m && m.r < f.R ? Math.floor(m.a / pitch / T) : Math.floor((hash(k, 1) - 0.5) * 1.5 * (n / T)), tj = m && m.r < f.R ? Math.floor((f.R - m.r) / S / T) : Math.floor(hash(k, 2) * 2.2);
    for (let i = -n; i <= n; i++) for (let j = 0; j < rows; j++) {
      const key = (i + 500) * 64 + j, on = Math.floor(i / T) === ti && Math.floor(j / T) === tj;
      const g = on ? 1 : (done.get(key) ?? 0) * Math.exp(-f.dt * 2.2);
      done.set(key, g);
      const v = fbm(i * 0.045 + 4, j * 0.09 + 2 + f.t * 0.02) * 2 - 0.26 + (hash(i, j) - 0.5) * 0.12, r = f.R - 9 - j * S;
      const [x, y] = at(f, r, i * pitch), c = f.ctx;
      c.save();
      c.translate(x, y);
      c.rotate(i * pitch);
      c.fillStyle = `rgba(${viridis(v)},${(1 - g * 0.86) * clamp(1.1 - j * 0.016)})`;
      c.fillRect(-S / 2 + 0.8, -S / 2 + 0.8, S - 1.6, S - 1.6);
      if (g > 0.5) { c.strokeStyle = `rgba(240,229,60,${g * 0.5})`; c.lineWidth = 0.8; c.strokeRect(-S / 2 + 1.4, -S / 2 + 1.4, S - 2.8, S - 2.8); }
      c.restore();
    }
    fadeDown(f);
  };
}

/* ── Attention: tokens on the horizon, and what the current one looks back at. ── */
function attention(): Draw {
  let q = 0;
  return (f) => {
    const { ctx: c } = f;
    glowSky(f, '70,70,230', 0.42, 230);
    const pitch = 50 / f.R, n = Math.ceil(span(f) / pitch);
    c.save();
    c.globalCompositeOperation = 'lighter';
    c.strokeStyle = 'rgba(110,120,255,.75)';
    c.lineWidth = 1.4;
    arc(f, f.R, -span(f), span(f));
    c.stroke();
    const goal = f.p.on ? clamp(polar(f, f.p.x, f.p.y).a / pitch, -n, n) : Math.sin(f.t * 0.16 + 0.5) * n * 0.72 + 2;
    q = Math.abs(goal - q) > n ? goal : mix(q, goal, 1 - Math.exp(-f.dt * 8));
    const bow = (i: number, j: number, col: string, w: number) => {
      const [x0, y0] = at(f, f.R, i * pitch), [x1, y1] = at(f, f.R, j * pitch), d = Math.abs(i - j) * 50;
      c.strokeStyle = col;
      c.lineWidth = w;
      c.beginPath();
      c.moveTo(x0, y0);
      c.bezierCurveTo(x0 + (x1 - x0) * 0.12, y0 + d * 0.38, x1 - (x1 - x0) * 0.12, y1 + d * 0.38, x1, y1);
      c.stroke();
    };
    for (let i = -n; i <= n; i++) for (let s = 1; s < 4; s++) { const j = i - Math.ceil(hash(i, s) ** 2 * 13) - 1; bow(i, j, `rgba(${s === 1 ? '92,92,235' : '150,70,180'},${0.09 + hash(i, s + 9) * 0.13})`, 1); }
    const Q = Math.round(q);
    for (let b = 1; b < 16; b++) {
      const w = Math.max(b === 1 ? 0.75 : 0, hash(Q, b * 3) ** 4) * Math.exp(-b * 0.02);
      if (w < 0.05) continue;
      const hue = b > 6 ? '236,120,232' : '140,140,255';
      bow(Q, Q - b, `rgba(${hue},${w * 0.28})`, 6 * w + 2);
      bow(Q, Q - b, `rgba(${hue},${0.35 + w * 0.65})`, 1 + w * 2);
    }
    for (let i = -n; i <= n; i++) {
      const [x, y] = at(f, f.R, i * pitch), near = Math.exp(-((i - q) ** 2) * 1.2);
      c.fillStyle = `rgba(150,160,255,${0.16 + near * 0.4})`;
      c.beginPath(); c.arc(x, y, 7 + near * 8, 0, TAU); c.fill();
      c.fillStyle = '#eef0ff';
      c.beginPath(); c.arc(x, y, 2.6 + near * 2.4, 0, TAU); c.fill();
    }
    c.restore();
  };
}

/* ── Batching: many requests on one road, sharing every step. ── */
function batching(): Draw {
  const r = rand(5), cars = Array.from({ length: 64 }, (_, i) => ({ lane: i % 8, a: r() * 2, v: 0.16 + r() * 0.2, len: 0.07 + r() * 0.17, k: r() }));
  const stars = Array.from({ length: 70 }, () => [r(), r(), r()]);
  const lane = (f: Frame, i: number) => f.R - 11 - i * 11.4 - (i > 3 ? 9 : 0);
  // The road never changes, so it is drawn once per size and then copied. Stroking it every frame is what made this scene slow.
  const road = document.createElement('canvas');
  let key = '';
  const pave = (f: Frame, px: number) => {
    road.width = Math.round(f.w * px); road.height = Math.round(f.h * px);
    const c = road.getContext('2d')!, g = { ...f, ctx: c }, sp = span(f) + 0.1;
    c.setTransform(px, 0, 0, px, 0, 0);
    stars.forEach(([x, y, z]) => { c.fillStyle = `rgba(${z > 0.8 ? '210,170,120' : '130,170,180'},${0.12 + z * 0.35})`; c.fillRect(x * f.w, y * f.h, 1.3, 1.3); });
    glowSky(g, '200,90,40', 0.2, 60);
    const line = (rr: number, col: string, wd: number) => { c.strokeStyle = col; c.lineWidth = wd; arc(g, rr, -sp, sp); c.stroke(); };
    line(f.R - 54, '#0b0a0c', 108);
    line(f.R, '#d9d4cc', 1.4); line(f.R - 108, '#8d8580', 1.4);
    line(f.R - 52, '#c99a34', 1.4); line(f.R - 56, '#c99a34', 1.4);
    c.setLineDash([15, 17]);
    [0, 1, 2, 4, 5, 6].forEach((i) => line(lane(f, i) - 5.7, 'rgba(210,205,198,.3)', 1));
  };
  // One streak of light per colour, tail on the left. Cars are thin slices of it, laid along the curve.
  const SW = 256, SH = 24;
  const streaks = ['255,250,240', '255,120,40', '255,46,28'].map((col) => {
    const cv = document.createElement('canvas'), c = cv.getContext('2d')!;
    cv.width = SW; cv.height = SH;
    [[16, 0.16], [4.6, 0.95]].forEach(([wd, al]) => {
      const g = c.createLinearGradient(0, 0, SW, 0);
      for (let s = 0; s <= 8; s++) g.addColorStop(s / 8, `rgba(${col},${al * (s / 8) ** 2})`);
      c.fillStyle = g;
      c.beginPath(); c.roundRect(0, (SH - wd) / 2, SW, wd, [0, wd / 2, wd / 2, 0]); c.fill();
    });
    return cv;
  });
  return (f) => {
    const { ctx: c } = f, sp = span(f) + 0.1, m = c.getTransform(), k = `${f.w}|${f.h}|${f.R}|${f.cy}|${m.a}`;
    if (k !== key) { key = k; pave(f, m.a); }
    c.drawImage(road, 0, 0, f.w, f.h);
    c.save();
    c.globalCompositeOperation = 'lighter';
    const rush = f.p.on ? 1 + 2.4 * clamp(f.p.x / f.w) : 1.3;
    cars.forEach((car) => {
      const dir = car.lane < 4 ? 1 : -1;
      car.a = (car.a + f.dt * car.v * rush) % 2;
      const p = (car.a - 1) * (sp + 0.25) * dir, len = car.len * (0.7 + rush * 0.3), rr = lane(f, car.lane);
      if (Math.min(p, p - len * dir) > sp || Math.max(p, p - len * dir) < -sp) return;
      const img = streaks[dir > 0 ? 0 : car.k > 0.72 ? 1 : 2], n = Math.max(2, Math.ceil((len * rr) / 45)), step = (len * rr) / n;
      for (let s = 0; s < n; s++) {
        const th = p - len * dir * (1 - (s + 0.5) / n), sin = Math.sin(th), cos = Math.cos(th);
        c.setTransform(m.a * cos * dir, m.d * sin * dir, -m.a * sin, m.d * cos, m.a * (f.cx + rr * sin), m.d * (f.cy - rr * cos));
        c.drawImage(img, (s * SW) / n, 0, SW / n, SH, -step / 2, -SH / 4, step + 0.3, SH / 2);
      }
    });
    c.restore();
  };
}

/* ── Sampling: a sky of candidate tokens; one of them is drawn. ── */
function sampling(): Draw {
  const r = rand(9), pts = Array.from({ length: 4200 }, () => { const d = r() ** 1.25; return { u: r() * 2 - 1, d, z: r(), s: r() }; }), sky = Array.from({ length: 130 }, () => [r(), r(), r()]);
  let pick = 0, since = 0;
  return (f) => {
    const { ctx: c } = f, sp = span(f), depth = f.h - (f.cy - f.R) + 20;
    const g = c.createLinearGradient(0, 0, f.w, 0);
    g.addColorStop(0, 'rgba(14,26,104,.4)'); g.addColorStop(0.5, 'rgba(8,10,44,.32)'); g.addColorStop(1, 'rgba(74,12,66,.38)');
    c.fillStyle = g;
    c.fillRect(0, 0, f.w, f.h);
    sky.forEach(([x, y, z]) => { c.fillStyle = `rgba(${x < 0.55 ? '150,180,255' : '255,170,230'},${z * 0.7 * (0.6 + 0.4 * Math.sin(f.t * (1 + z) + x * 40))})`; c.fillRect(x * f.w, y * f.h, 1 + z * 1.2, 1 + z * 1.2); });
    c.fillStyle = 'rgba(2,3,14,.86)';
    c.beginPath(); c.arc(f.cx, f.cy, f.R, 0, TAU); c.fill();
    c.save();
    c.globalCompositeOperation = 'lighter';
    const m = f.p.on ? polar(f, f.p.x, f.p.y) : null;
    since += f.dt;
    if (since > 1.3) { since = 0; pick = Math.floor(r() * 900); }
    pts.forEach((p, i) => {
      const wave = Math.sin(p.u * 16 + p.d * 30 + f.t * 0.35) * 3, a = p.u * sp, rr = f.R - 3 - p.d * depth + wave, [x, y] = at(f, rr, a);
      const side = clamp((p.u + 1) / 2 + (p.z - 0.5) * 0.25), near = m ? Math.exp(-(((m.a - a) * f.R) ** 2 + (m.r - rr) ** 2) / 5200) : 0;
      const al = (0.42 + p.s * 0.58) * (0.72 + 0.28 * Math.sin(f.t * (1 + p.z * 2) + i)) + near * 0.7, size = 1.25 + p.z ** 7 * 2.4 + near * 1.5;
      c.fillStyle = `rgba(${Math.round(mix(86, 232, side))},${Math.round(mix(140, 78, side))},${Math.round(mix(255, 206, side))},${clamp(al)})`;
      c.fillRect(x - size / 2, y - size / 2, size, size);
    });
    const p = pts[pick], u = since / 1.3, [x, y] = at(f, f.R - 3 - p.d * depth * (1 - ease(u)) + ease(u) * 46, p.u * sp * 0.7), al = Math.sin(Math.PI * clamp(u));
    const h = c.createRadialGradient(x, y, 0, x, y, 26);
    h.addColorStop(0, `rgba(255,255,255,${al})`); h.addColorStop(0.18, `rgba(220,220,255,${al * 0.6})`); h.addColorStop(1, 'rgba(160,160,255,0)');
    c.fillStyle = h;
    c.fillRect(x - 26, y - 26, 52, 52);
    c.restore();
  };
}

/* ── Quantization: the same planet in fewer and fewer bits. ── */
const FLAME = [[74, 14, 44], [168, 44, 56], [222, 122, 92], [244, 188, 124], [250, 236, 214]];
function quantization(): Draw {
  let size = '', maps: HTMLCanvasElement[] = [];
  const CELL = [4, 10, 18, 32], LEVELS = [255, 15, 7, 3];
  return (f) => {
    const { ctx: c } = f, top = f.cy - f.R, H = Math.ceil(f.h - top) + 40, key = `${Math.round(f.w / 40)}x${Math.round(H / 40)}`;
    if (key !== size) {
      size = key;
      maps = [];
    }
    if (maps.length < 4) {                                                 // one texture per frame, so switching never stalls
      maps.push(...[maps.length].map((k) => {
        const s = CELL[k];
        const w = Math.ceil(f.w / s), h = Math.ceil(H / s), cv = document.createElement('canvas');
        cv.width = w; cv.height = h;
        const g = cv.getContext('2d')!, im = g.createImageData(w, h);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const X = (x + 0.5) * s, Y = (y + 0.5) * s, inside = Math.hypot(X - f.cx, f.cy - (top - 20 + Y)) < f.R;
          if (!inside) continue;
          const nx = X * 0.0052, ny = Y * 0.012, q = fbm(nx * 1.4 + 3, ny + 9), z = fbm(nx * 2 + q * 3.6, ny * 2.3 + q * 2.4, 5);
          let v = clamp((z - 0.24) * 2.2);
          v = Math.round(v * LEVELS[k]) / LEVELS[k];
          const p = v * 3.999, i = Math.floor(p), o = (y * w + x) * 4;
          for (let ch = 0; ch < 3; ch++) im.data[o + ch] = mix(FLAME[i][ch], FLAME[Math.min(4, i + 1)][ch], p - i);
          im.data[o + 3] = 255;
        }
        g.putImageData(im, 0, 0);
        return cv;
      }));
    }
    glowSky(f, '210,80,80', 0.3, 170);
    const auto = [0, 0, 1, 2, 3, 3, 2, 1][Math.floor(f.t / 0.95) % 8], k = f.p.on ? Math.min(3, Math.floor((f.p.x / f.w) * 4)) : auto, have = Math.min(k, maps.length - 1);
    c.save();
    c.imageSmoothingEnabled = k === 0;
    c.drawImage(maps[have], 0, top - 20, maps[have].width * CELL[have], maps[have].height * CELL[have]);
    c.restore();
    c.fillStyle = 'rgba(250,236,214,.85)';
    c.font = "500 13px 'JetBrains Mono Variable', monospace";
    c.textAlign = 'center';
    c.fillText(['8 bits', '4 bits', '3 bits', '2 bits'][k], f.cx, top - 16);
    fadeDown(f, 0.6);
  };
}

/* ── Routing: requests travel to the server that remembers them. ── */
function routing(): Draw {
  const r = rand(77), hubs = Array.from({ length: 9 }, (_, i) => ({ u: -0.92 + i * 0.23 + (r() - 0.5) * 0.1, d: 40 + r() * 210 }));
  const lamps = hubs.flatMap((h) => Array.from({ length: 210 }, () => { const a = r() * TAU, d = r() ** 1.7 * 92; return { h, x: Math.cos(a) * d * 1.5, y: Math.sin(a) * d * 0.62, s: r() }; }));
  const trips = Array.from({ length: 16 }, () => ({ a: Math.floor(r() * 9), b: Math.floor(r() * 9), t: r(), v: 0.22 + r() * 0.2 }));
  return (f) => {
    const { ctx: c } = f, sp = span(f);
    glowSky(f, '40,96,255', 0.85, 120);
    c.fillStyle = '#02040a';
    c.beginPath(); c.arc(f.cx, f.cy, f.R - 2, 0, TAU); c.fill();
    const rim = c.createRadialGradient(f.cx, f.cy, f.R - 70, f.cx, f.cy, f.R);
    rim.addColorStop(0, 'rgba(24,70,220,0)'); rim.addColorStop(1, 'rgba(64,128,255,.5)');
    c.fillStyle = rim;
    c.beginPath(); c.arc(f.cx, f.cy, f.R - 1, 0, TAU); c.fill();
    c.save();
    c.globalCompositeOperation = 'lighter';
    const m = f.p.on ? polar(f, f.p.x, f.p.y).a / sp : null;
    const near = m === null ? -1 : hubs.reduce((b, h, i) => (Math.abs(h.u - m) < Math.abs(hubs[b].u - m) ? i : b), 0);
    const pos = (h: { u: number; d: number }) => at(f, f.R - h.d, h.u * sp);
    lamps.forEach((l) => {
      const [x, y] = pos(l.h), on = hubs[near] === l.h ? 1.5 : 1;
      c.fillStyle = `rgba(255,${176 + l.s * 40},${84 + l.s * 60},${clamp((0.25 + l.s * 0.6) * on)})`;
      const s = 1 + l.s * 1.3;
      c.fillRect(x + l.x, y + l.y, s, s);
    });
    trips.forEach((t) => {
      t.t += f.dt * t.v;
      if (t.t > 1.3) { t.t = 0; t.a = Math.floor(r() * 9); t.b = near >= 0 && r() < 0.8 ? near : Math.floor(r() * 9); }
      if (t.a === t.b) return;
      const [x0, y0] = pos(hubs[t.a]), [x1, y1] = pos(hubs[t.b]), lift = Math.min(118, Math.hypot(x1 - x0, y1 - y0) * 0.24 + 30);
      const pt = (u: number) => [mix(x0, x1, u), mix(y0, y1, u) - 4 * u * (1 - u) * lift] as const;
      c.lineWidth = 1;
      c.strokeStyle = 'rgba(170,200,255,.13)';
      c.beginPath(); for (let i = 0; i <= 24; i++) c.lineTo(...pt(i / 24)); c.stroke();
      const e = clamp(t.t), s0 = Math.max(0, t.t - 0.24);
      if (s0 < 1) { c.lineWidth = 1.8; c.strokeStyle = 'rgba(230,240,255,.9)'; c.beginPath(); for (let i = 0; i <= 10; i++) c.lineTo(...pt(mix(s0, e, i / 10))); c.stroke(); }
    });
    c.restore();
    fadeDown(f, 0.7);
  };
}

const MAKE: Record<SceneId, () => Draw> = { paper, kernels, attention, kv, batching, sampling, quantization, routing };

export interface Horizon { show(id: SceneId): void; destroy(): void }

/** Runs a scene in a canvas. Stops when off screen; draws a single settled frame when motion is reduced. */
export function horizon(cv: HTMLCanvasElement, first: SceneId, opt: { top: number; bow?: number }): Horizon {
  const ctx = cv.getContext('2d')!, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const p: Pointer = { x: 0, y: 0, on: false, clicks: [] };
  let id = first, draw = MAKE[first](), next: SceneId | null = null, fade = 1, raf = 0, last = 0, t = 0, seen = false, w = 0, h = 0;
  let ink: Frame['ink'];
  const readInk = () => { const cs = getComputedStyle(document.documentElement), v = (n: string) => cs.getPropertyValue(n).trim(); ink = { ink: v('--ink'), blue: v('--blue'), faint: v('--ink-faint'), paper: v('--paper') }; };
  readInk();
  const paint = (dt: number) => {
    const R = Math.max(w * (opt.bow ?? 0.89), 640), top = h * opt.top;
    ctx.setTransform(cv.width / w, 0, 0, cv.height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.globalAlpha = 1;
    draw({ ctx, w, h, t, dt, R, cx: w / 2, cy: top + R, p, ink });
    if (fade < 1) { ctx.globalCompositeOperation = 'destination-in'; ctx.fillStyle = `rgba(0,0,0,${ease(fade)})`; ctx.fillRect(0, 0, w, h); ctx.globalCompositeOperation = 'source-over'; }
  };
  const settle = () => { for (let i = 0; i < 90; i++) { t += 1 / 30; paint(1 / 30); } };
  const loop = (now: number) => {
    raf = requestAnimationFrame(loop);
    const dt = Math.min(0.05, (now - last) / 1000 || 0.016);
    last = now;
    t += dt;
    if (next) { fade -= dt * 5; if (fade <= 0) { id = next; draw = MAKE[id](); next = null; fade = 0.01; } }
    else if (fade < 1) fade = Math.min(1, fade + dt * 2.4);
    paint(dt);
  };
  const run = () => { cancelAnimationFrame(raf); if (seen && !still && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(loop); } };
  const size = () => {
    const b = cv.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1);
    if (!b.width) return;
    w = b.width; h = b.height;
    cv.width = Math.round(w * d); cv.height = Math.round(h * d);
    if (still) settle(); else paint(0);
  };
  const ro = new ResizeObserver(size);
  ro.observe(cv);
  const io = new IntersectionObserver(([e]) => { seen = e.isIntersecting; run(); }, { rootMargin: '60px' });
  io.observe(cv);
  const spot = (e: PointerEvent) => { const b = cv.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top }; };
  const host = cv.parentElement!;
  const move = (e: PointerEvent) => { if (e.pointerType === 'mouse') Object.assign(p, spot(e), { on: true }); };
  const leave = () => { p.on = false; };
  const click = (e: PointerEvent) => { if (id === 'kv') p.clicks.push(spot(e)); };
  const theme = () => { readInk(); if (still) settle(); };
  host.addEventListener('pointermove', move);
  host.addEventListener('pointerleave', leave);
  cv.addEventListener('click', click as EventListener);
  document.addEventListener('visibilitychange', run);
  window.addEventListener('themechange', theme);
  return {
    show(n) { if (n === (next ?? id)) return; if (still) { id = n; draw = MAKE[n](); t = 0; settle(); } else next = n; },
    destroy() { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); host.removeEventListener('pointermove', move); host.removeEventListener('pointerleave', leave); cv.removeEventListener('click', click as EventListener); document.removeEventListener('visibilitychange', run); window.removeEventListener('themechange', theme); },
  };
}
