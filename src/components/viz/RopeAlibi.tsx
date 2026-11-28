import { useState } from 'react';

const HD = 128; // head dimension: 64 rotating pairs
const PAIRS = [
  { i: 0, label: 'pair 0 (fastest)' },
  { i: 8, label: 'pair 8' },
  { i: 24, label: 'pair 24' },
  { i: 63, label: 'pair 63 (slowest)' },
];
const theta = (i: number) => Math.pow(10000, (-2 * i) / HD);
// one fixed query pair and key pair, before rotation
const Q0 = { x: 0.95, y: 0.3 };
const K0 = { x: 0.75, y: -0.55 };
const rot = (v: { x: number; y: number }, a: number) => ({ x: v.x * Math.cos(a) - v.y * Math.sin(a), y: v.x * Math.sin(a) + v.y * Math.cos(a) });
const dot = (a: { x: number; y: number }, b: { x: number; y: number }) => a.x * b.x + a.y * b.y;

const HEADS = 8; // ALiBi drawn for 8 heads
const N = 12; // tokens in the bias matrix
const slope = (h: number) => Math.pow(2, (-8 * (h + 1)) / HEADS);

function Btn({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick}
      className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
      {children}
    </button>
  );
}

function Rope() {
  const [m, setM] = useState(12);
  const [n, setN] = useState(5);
  const [pair, setPair] = useState(PAIRS[1]);
  const th = theta(pair.i);
  const q = rot(Q0, m * th), k = rot(K0, n * th);
  const d = dot(q, k);
  const wavelength = (2 * Math.PI) / th;

  const R = 92, CX = 110, CY = 110;
  const P = (v: { x: number; y: number }) => [CX + v.x * R, CY - v.y * R];
  const arc = (from: number, to: number, r: number) => {
    const s = [CX + r * Math.cos(from), CY - r * Math.sin(from)], e = [CX + r * Math.cos(to), CY - r * Math.sin(to)];
    const sweep = to - from;
    const large = Math.abs(sweep % (2 * Math.PI)) > Math.PI ? 1 : 0;
    return `M ${s[0]} ${s[1]} A ${r} ${r} 0 ${large} ${sweep > 0 ? 0 : 1} ${e[0]} ${e[1]}`;
  };
  const aq = Math.atan2(q.y, q.x), ak = Math.atan2(k.y, k.x);

  // q·k as a function of the distance m - n, for this pair
  const DMAX = 200, GW = 300, GH = 90;
  const pts = Array.from({ length: 201 }, (_, t) => {
    const dd = dot(rot(Q0, t * th), K0);
    return `${(t / DMAX) * GW},${GH / 2 - (dd / 1.05) * (GH / 2 - 4)}`;
  }).join(' ');
  const cur = m - n;

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Dimension pair</span>
        {PAIRS.map((p) => <Btn key={p.i} on={p === pair} onClick={() => setPair(p)}>{p.label}</Btn>)}
      </div>
      <div className="grid gap-5 sm:grid-cols-2">
        <label className="block">
          <span className="eyebrow flex justify-between">Query position m <b className="text-ink">{m}</b></span>
          <input type="range" min={0} max={400} value={m} onChange={(e) => setM(+e.target.value)} className="mt-2 w-full accent-[var(--blue)]" />
        </label>
        <label className="block">
          <span className="eyebrow flex justify-between">Key position n <b className="text-ink">{n}</b></span>
          <input type="range" min={0} max={400} value={n} onChange={(e) => setN(+e.target.value)} className="mt-2 w-full accent-[var(--amber)]" />
        </label>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <button type="button" onClick={() => { setM(Math.min(400, m + 100)); setN(Math.min(400, n + 100)); }} disabled={m > 300 || n > 300}
          className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs disabled:opacity-40">shift both +100 →</button>
        <button type="button" onClick={() => { setM(Math.max(0, m - 100)); setN(Math.max(0, n - 100)); }} disabled={m < 100 || n < 100}
          className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs disabled:opacity-40">← shift both −100</button>
      </div>

      <div className="mt-3 grid items-center gap-4 sm:grid-cols-[220px_1fr]">
        <svg viewBox="0 0 220 220" className="w-full max-w-[260px]" role="img"
          aria-label={`Pair ${pair.i}: the query is rotated by ${(m * th).toFixed(2)} radians, the key by ${(n * th).toFixed(2)}; their dot product is ${d.toFixed(3)}.`}>
          <circle cx={CX} cy={CY} r={R} fill="none" stroke="var(--rule)" />
          <line x1={CX - R - 6} y1={CY} x2={CX + R + 6} y2={CY} stroke="var(--rule)" strokeDasharray="2 3" />
          <line x1={CX} y1={CY - R - 6} x2={CX} y2={CY + R + 6} stroke="var(--rule)" strokeDasharray="2 3" />
          {[[Q0, 'var(--blue)'], [K0, 'var(--amber)']].map(([v, c], idx) => {
            const [x, y] = P(v as { x: number; y: number });
            return <line key={idx} x1={CX} y1={CY} x2={x} y2={y} stroke={c as string} strokeWidth={1.5} strokeDasharray="3 3" opacity={0.45} />;
          })}
          <path d={arc(aq, ak, 34)} fill="none" stroke="var(--ink-faint)" strokeWidth={1.2} />
          {[[q, 'var(--blue)', 'q'], [k, 'var(--amber)', 'k']].map(([v, c, t]) => {
            const [x, y] = P(v as { x: number; y: number });
            return (
              <g key={t as string}>
                <line x1={CX} y1={CY} x2={x} y2={y} stroke={c as string} strokeWidth={2.5} />
                <circle cx={x} cy={y} r={4} fill={c as string} />
                <text x={x + (x > CX ? 6 : -14)} y={y + (y > CY ? 12 : -4)} fontSize={12} className="fill-ink font-mono">{t as string}</text>
              </g>
            );
          })}
        </svg>

        <div>
          <dl className="grid grid-cols-2 gap-3 font-mono text-xs">
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">θ for this pair</dt><dd className="text-lg">{th < 0.01 ? th.toExponential(1) : th.toFixed(3)}</dd></div>
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">wavelength</dt><dd className="text-lg">{wavelength < 1000 ? wavelength.toFixed(1) : Math.round(wavelength).toLocaleString()} tok</dd></div>
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">angle (m − n)θ</dt><dd className="text-lg">{(cur * th).toFixed(3)}</dd></div>
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">q · k</dt><dd className="text-lg" style={{ color: d >= 0 ? 'var(--green)' : 'var(--red)' }}>{d.toFixed(3)}</dd></div>
          </dl>
          <p className="mt-3 mb-1 font-mono text-[0.7rem] text-ink-faint">q · k for this pair against the distance m − n (0 to {DMAX}); the dot marks the current distance</p>
          <svg viewBox={`-4 0 ${GW + 8} ${GH}`} className="w-full" role="img" aria-label="Dot product as a function of the distance between query and key">
            <line x1={0} y1={GH / 2} x2={GW} y2={GH / 2} stroke="var(--rule)" />
            <polyline points={pts} fill="none" stroke="var(--blue)" strokeWidth={1.5} />
            {cur >= 0 && cur <= DMAX && (
              <circle cx={(cur / DMAX) * GW} cy={GH / 2 - (d / 1.05) * (GH / 2 - 4)} r={4} fill="var(--amber)" />
            )}
          </svg>
          {cur < 0 && <p className="font-mono text-[0.7rem] text-ink-faint">The key is after the query (m − n &lt; 0): a causal model never computes this score.</p>}
        </div>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        Both vectors turn by their own position times θ, so only the angle <em>between</em> them, (m − n)θ, reaches the dot product. Shift
        both positions and the score does not change. Fast pairs spin every few tokens and tell nearby tokens apart; slow pairs barely move
        over thousands of tokens and carry long-range position.
      </p>
    </div>
  );
}

function Alibi() {
  const [h, setH] = useState(0);
  const s = slope(h);
  const C = 22;
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Head</span>
        {Array.from({ length: HEADS }, (_, i) => <Btn key={i} on={i === h} onClick={() => setH(i)}>{i}</Btn>)}
      </div>
      <div className="grid items-start gap-5 sm:grid-cols-[auto_1fr]">
        <svg viewBox={`0 0 ${N * C + 30} ${N * C + 30}`} className="w-full max-w-[320px]" role="img"
          aria-label={`ALiBi bias for head ${h}: slope ${s.toFixed(4)}; the score of query i for key j gets ${-s.toFixed(3)} times (i - j).`}>
          <text x={30} y={10} fontSize={9} className="fill-ink-faint font-mono">key j →</text>
          <text x={2} y={40} fontSize={9} className="fill-ink-faint font-mono" transform="rotate(90 6 40)">query i →</text>
          {Array.from({ length: N }, (_, i) =>
            Array.from({ length: N }, (_, j) => {
              const masked = j > i, b = -s * (i - j);
              return (
                <g key={`${i}-${j}`}>
                  <rect x={30 + j * C} y={18 + i * C} width={C - 2} height={C - 2} rx={2}
                    fill={masked ? 'transparent' : `color-mix(in srgb, var(--red) ${Math.round(Math.min(1, -b / 3) * 85)}%, var(--paper))`}
                    stroke="var(--rule)" opacity={masked ? 0.35 : 1} />
                  {!masked && <text x={30 + j * C + (C - 2) / 2} y={18 + i * C + 13} fontSize={6.5} textAnchor="middle" className="fill-ink font-mono">{b === 0 ? '0' : b.toFixed(b > -1 ? 2 : 1)}</text>}
                </g>
              );
            }),
          )}
        </svg>
        <div className="text-sm text-ink-soft">
          <dl className="mb-3 grid grid-cols-2 gap-3 font-mono text-xs">
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">slope of head {h}</dt><dd className="text-lg text-ink">2<sup>−{(8 * (h + 1)) / HEADS}</sup> = {s.toFixed(4)}</dd></div>
            <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">penalty 1,000 tokens back</dt><dd className="text-lg text-ink">−{(s * 1000).toFixed(1)}</dd></div>
          </dl>
          <p>
            ALiBi adds no rotation and no learned table. Each head adds <span className="font-mono">−slope · (i − j)</span> to the score of query i
            for key j: the further back the key, the bigger the penalty. Steep heads only look at the last few tokens; shallow heads see far
            back. The bias depends only on (h, i, j), so a kernel can compute it where it computes the score, for free.
          </p>
        </div>
      </div>
    </div>
  );
}

export default function RopeAlibi() {
  const [mode, setMode] = useState<'rope' | 'alibi'>('rope');
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Position scheme</span>
        <Btn on={mode === 'rope'} onClick={() => setMode('rope')}>RoPE: rotate q and k</Btn>
        <Btn on={mode === 'alibi'} onClick={() => setMode('alibi')}>ALiBi: bias the score</Btn>
      </div>
      {mode === 'rope' ? <Rope /> : <Alibi />}
    </div>
  );
}
