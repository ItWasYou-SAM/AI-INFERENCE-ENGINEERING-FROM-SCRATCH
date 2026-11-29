import { useState } from 'react';

const N = 20; // tokens drawn
const WD = 8; // drawn window
const POLICIES = [
  { id: 'full', label: 'full cache', keep: (i: number, j: number) => j <= i },
  { id: 'window', label: 'sliding window', keep: (i: number, j: number) => j <= i && i - j < WD },
  { id: 'sinks', label: '4 sinks + window', keep: (i: number, j: number) => j <= i && (i - j < WD - 4 || j < 4) },
  { id: 'mid', label: '4 mid + window', keep: (i: number, j: number) => j <= i && (i - j < WD - 4 || (j >= 8 && j < 12)) },
] as const;
// measured in labs/m09/9.7: SmolLM2-135M perplexity on tokens 1024-2047 (full cache: 41.43)
const BUDGETS = [128, 256, 512, 1024];
const PPL: Record<string, number[]> = {
  full: [41.43, 41.43, 41.43, 41.43],
  window: [115.62, 92.98, 75.08, 75.7],
  sinks: [58.17, 51.85, 46.63, 42.82],
  mid: [117.34, 92.75, 75.2, 75.68],
};

export default function CacheMasks() {
  const [p, setP] = useState<(typeof POLICIES)[number]>(POLICIES[2]);
  const C = 14;
  const maxP = 135;   // headroom so the tallest bar's label fits
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Cache policy</span>
        {POLICIES.map((v) => (
          <button key={v.id} type="button" aria-pressed={v === p} onClick={() => setP(v)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs ${v === p ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {v.label}
          </button>
        ))}
      </div>
      <div className="grid items-start gap-6 md:grid-cols-[auto_1fr]">
        <svg viewBox={`0 0 ${N * C + 30} ${N * C + 30}`} className="w-full max-w-[320px]" role="img" aria-label={`${p.label}: which keys each query attends to.`}>
          <text x={26} y={10} fontSize={9} className="fill-ink-faint font-mono">key (cached token) →</text>
          <text x={4} y={30} fontSize={9} className="fill-ink-faint font-mono" transform="rotate(90 8 30)">query →</text>
          {Array.from({ length: N }, (_, i) =>
            Array.from({ length: N }, (_, j) => {
              const kept = p.keep(i, j), future = j > i;
              const special = kept && ((p.id === 'sinks' && j < 4) || (p.id === 'mid' && j >= 8 && j < 12)) && i - j >= WD - 4;
              return (
                <rect key={`${i}-${j}`} x={26 + j * C} y={18 + i * C} width={C - 2} height={C - 2} rx={1.5}
                  fill={future ? 'transparent' : kept ? (special ? 'var(--amber)' : 'var(--blue)') : 'color-mix(in srgb, var(--red) 18%, transparent)'}
                  stroke={future ? 'var(--rule)' : 'none'} opacity={future ? 0.35 : kept ? 0.85 : 1} />
              );
            }),
          )}
        </svg>
        <div>
          <p className="mb-2 font-mono text-xs text-ink-soft">blue: cached and attended · amber: kept outside the window · red: evicted</p>
          <p className="mb-1 font-mono text-xs text-ink-soft">measured perplexity, SmolLM2-135M (lower is better; full cache 41.4)</p>
          <svg viewBox="0 0 320 120" className="w-full max-w-[420px]" role="img" aria-label="Perplexity against cache budget for each policy">
            {BUDGETS.map((b, k) => {
              const x = 40 + k * 72, v = PPL[p.id][k], h = Math.min(96, (v / maxP) * 96);
              return (
                <g key={b}>
                  <rect x={x} y={100 - h} width={40} height={h} rx={2} fill={p.id === 'sinks' || p.id === 'full' ? 'var(--green)' : 'var(--red)'} opacity={0.7} />
                  <text x={x + 20} y={Math.max(10, 96 - h)} fontSize={9.5} textAnchor="middle" className="fill-ink font-mono">{v.toFixed(1)}</text>
                  <text x={x + 20} y={114} fontSize={9} textAnchor="middle" className="fill-ink-faint font-mono">{b}</text>
                </g>
              );
            })}
            <line x1={34} y1={100 - (41.43 / maxP) * 96} x2={318} y2={100 - (41.43 / maxP) * 96} stroke="var(--ink-faint)" strokeDasharray="3 3" />
            <text x={0} y={114} fontSize={9} className="fill-ink-faint font-mono">budget</text>
          </svg>
        </div>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        A sliding window bounds the cache, but evicting the first tokens breaks the model: many heads park most of their attention on token 0
        when nothing else is relevant, and once it is gone that mass lands on random tokens. Keeping just four of the first tokens fixes most of
        it. Four tokens from the middle, the same memory, fix nothing: it is the first tokens the model relies on.
      </p>
    </div>
  );
}
