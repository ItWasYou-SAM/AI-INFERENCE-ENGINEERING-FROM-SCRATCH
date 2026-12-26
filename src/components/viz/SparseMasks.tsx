import { useMemo, useState } from 'react';

/** 9.10: which cached tokens a query may look at, for a 40-token sequence. "Relevant" tokens are a few fixed positions that
 *  every later query needs (a name, a number, a heading), so a window forgets them and a top-k index can find them. */
const T = 40, KEY = [2, 3, 11, 12, 21];
type Kind = 'dense' | 'window' | 'blocks' | 'topk';

function seen(kind: Kind, q: number, k: number): Set<number> {
  const all = Array.from({ length: q + 1 }, (_, i) => i);
  if (kind === 'dense') return new Set(all);
  if (kind === 'window') return new Set(all.slice(-k));
  if (kind === 'blocks') { // the most recent tokens plus the blocks of 4 that hold the most relevant ones
    const near = all.slice(-Math.ceil(k / 2)), out = new Set(near);
    for (const t of KEY) { if (out.size + 4 > k + 3) break; const b = t >> 2; for (let i = b * 4; i < b * 4 + 4; i++) if (i <= q) out.add(i); }
    return out;
  }
  const near = all.slice(-Math.ceil(k / 2)), out = new Set(near);
  for (const t of KEY) if (out.size < k && t <= q) out.add(t);
  for (let i = q; i >= 0 && out.size < Math.min(k, q + 1); i--) out.add(i);
  return out;
}

export default function SparseMasks() {
  const [kind, setKind] = useState<Kind>('window');
  const [k, setK] = useState(10);
  const rows = useMemo(() => Array.from({ length: T }, (_, q) => seen(kind, q, k)), [kind, k]);
  const reads = rows.reduce((a, s) => a + s.size, 0), dense = (T * (T + 1)) / 2;
  const want = rows.reduce((a, _, q) => a + KEY.filter((t) => t <= q).length, 0);
  const found = rows.reduce((a, s, q) => a + KEY.filter((t) => t <= q && s.has(t)).length, 0);
  const cs = 9, x0 = 6;
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  const names: [Kind, string][] = [['dense', 'dense'], ['window', 'sliding window'], ['blocks', 'top blocks'], ['topk', 'top-k tokens']];
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap gap-2">{names.map(([n, l]) => <button key={n} type="button" aria-pressed={n === kind} className={btn(n === kind)} onClick={() => setKind(n)}>{l}</button>)}</div>
      <label className="mb-4 block"><span className="eyebrow flex justify-between">Cached tokens each query may read <b className="text-ink">{kind === 'dense' ? 'all' : `k = ${k}`}</b></span>
        <input type="range" min={4} max={24} step={2} value={k} disabled={kind === 'dense'} onChange={(e) => setK(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
      <div className="grid items-center gap-5 sm:grid-cols-[22rem_1fr]">
        <svg viewBox={`0 0 ${x0 + T * cs + 2} ${T * cs + 16}`} className="w-full" role="img" aria-label={`Attention mask, ${kind}: ${Math.round((100 * reads) / dense)}% of the dense reads, ${Math.round((100 * found) / want)}% of the relevant tokens found.`}>
          {rows.map((s, q) => Array.from({ length: q + 1 }, (_, c) => (
            <rect key={`${q}-${c}`} x={x0 + c * cs} y={12 + q * cs} width={cs - 1} height={cs - 1}
              fill={KEY.includes(c) ? (s.has(c) ? 'var(--green)' : 'var(--red)') : 'var(--blue)'} opacity={s.has(c) ? 0.8 : KEY.includes(c) ? 0.3 : 0.07} />
          )))}
          <text x={x0} y={8} fontSize={8} className="fill-ink-faint font-mono">cached tokens →</text>
        </svg>
        <dl className="grid gap-3 font-mono text-xs">
          {[['KV read, compared with dense', `${Math.round((100 * reads) / dense)}%`], ['relevant tokens found', `${Math.round((100 * found) / want)}%`]].map(([a, b]) => <div key={a} className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">{a}</dt><dd className="text-lg">{b}</dd></div>)}
          <p className="text-sm text-ink-soft" style={{ fontFamily: 'inherit' }}>Rows are queries, columns are cached tokens. Green: a relevant token that was read. Red: one that was missed.</p>
        </dl>
      </div>
    </div>
  );
}
