import { useMemo, useState } from 'react';

/** 14.1: a ring all-reduce on four GPUs, step by step. Each GPU's vector has four chunks; a chunk is the set of GPUs whose
 *  contribution it already contains. Steps 1–3: reduce-scatter. Steps 4–6: all-gather. */
const G = 4;
type State = number[][]; // state[gpu][chunk] = bitmask of contributions
type Frame = { s: State; moved: [number, number, number][] }; // moved: [from, to, chunk]

function frames(): Frame[] {
  let s: State = Array.from({ length: G }, (_, g) => Array(G).fill(1 << g));
  const out: Frame[] = [{ s, moved: [] }];
  for (let k = 0; k < 2 * (G - 1); k++) {
    const gather = k >= G - 1, t = gather ? k - (G - 1) : k;
    const moved = Array.from({ length: G }, (_, g) => [g, (g + 1) % G, (g - t - (gather ? 0 : 1) + 2 * G) % G] as [number, number, number]);
    const n = s.map((r) => [...r]);
    moved.forEach(([f, to, c]) => { n[to][c] = gather ? s[f][c] : s[to][c] | s[f][c]; });
    s = n;
    out.push({ s, moved });
  }
  return out;
}
const COLORS = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--red)'];

export default function RingCollective() {
  const all = useMemo(frames, []);
  const [i, setI] = useState(0);
  const f = all[i], phase = i === 0 ? 'start: each GPU has its own vector' : i <= G - 1 ? `reduce-scatter, step ${i} of ${G - 1}` : `all-gather, step ${i - G + 1} of ${G - 1}`;
  const btn = 'rounded-md border border-rule px-3 py-1 font-mono text-xs text-ink-soft hover:text-ink disabled:opacity-40';
  const W = 680, cw = 118, x0 = 90;
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button type="button" className={btn} onClick={() => setI(i - 1)} disabled={i === 0}>← back</button>
        <button type="button" className={btn} onClick={() => setI(i + 1)} disabled={i === all.length - 1}>next step →</button>
        <button type="button" className={btn} onClick={() => setI(0)}>reset</button>
        <span className="ml-2 font-mono text-xs">{phase}</span>
      </div>
      <svg viewBox={`0 0 ${W} 222`} className="w-full" role="img" aria-label={`Ring all-reduce on four GPUs, ${phase}`}>
        {f.s.map((row, g) => (
          <g key={g}>
            <text x={4} y={41 + g * 52} fontSize={12} className="fill-ink font-mono">GPU {g}</text>
            {row.map((mask, c) => {
              const x = x0 + c * (cw + 8), y = 16 + g * 52, full = mask === (1 << G) - 1;
              const got = f.moved.some(([, to, ch]) => to === g && ch === c);
              return (
                <g key={c}>
                  <rect x={x} y={y} width={cw} height={40} rx={4} fill={full ? 'var(--green)' : 'transparent'} fillOpacity={0.12} stroke={got ? 'var(--ink)' : 'var(--rule)'} strokeWidth={got ? 2 : 1} />
                  {Array.from({ length: G }, (_, k) => <rect key={k} x={x + 7 + k * 27} y={y + 9} width={22} height={22} rx={2} fill={COLORS[k]} opacity={mask & (1 << k) ? 0.8 : 0.07} />)}
                </g>
              );
            })}
          </g>
        ))}
        {[0, 1, 2, 3].map((c) => <text key={c} x={x0 + c * (cw + 8) + cw / 2} y={10} textAnchor="middle" fontSize={10} className="fill-ink-faint font-mono">chunk {c}</text>)}
      </svg>
      <p className="mt-1 font-mono text-xs text-ink-soft">
        {f.moved.length ? 'this step: ' + f.moved.map(([a, b, c]) => `${a}→${b} chunk ${c}`).join(' · ') : 'coloured squares: whose contribution a chunk contains'}
      </p>
      <p className="mt-2 font-mono text-xs text-ink-soft">sent so far by each GPU: <b className="text-ink">{i} × S/{G} = {(i / G).toFixed(2)} S</b> (naive: GPU 0 sends and receives {G - 1} S each way)</p>
    </div>
  );
}
