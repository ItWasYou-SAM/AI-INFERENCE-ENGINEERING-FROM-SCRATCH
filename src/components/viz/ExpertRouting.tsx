import { useMemo, useState } from 'react';

/** 14.5: eight tokens, eight experts, top-k routing. Left: the assignment. Right: the same pairs sorted by expert, which is
 *  what a grouped GEMM consumes. With expert parallelism on, experts live on four GPUs and tokens start on four GPUs. */
const T = 8, E = 8, GPU = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--red)'];

function route(k: number, skew: number, seed: number) {
  let s = seed;
  const rnd = () => ((s = (s * 48271) % 2147483647) / 2147483647);
  return Array.from({ length: T }, () => {
    const score = Array.from({ length: E }, (_, e) => ({ e, v: rnd() + (e === 2 || e === 5 ? skew : 0) }));
    return score.sort((a, b) => b.v - a.v).slice(0, k).map((x) => x.e).sort((a, b) => a - b);
  });
}

export default function ExpertRouting() {
  const [k, setK] = useState(2);
  const [skew, setSkew] = useState(0);
  const [ep, setEp] = useState(false);
  const [seed, setSeed] = useState(4242);
  const pick = useMemo(() => route(k, skew, seed), [k, skew, seed]);
  const groups = Array.from({ length: E }, (_, e) => pick.flatMap((p, t) => (p.includes(e) ? [t] : [])));
  const big = Math.max(...groups.map((g) => g.length));
  const cross = pick.reduce((a, p, t) => a + p.filter((e) => e >> 1 !== t >> 1).length, 0);
  const col = (t: number) => (ep ? GPU[t >> 1] : 'var(--blue)');
  const cs = 26, gx = 370;
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {[1, 2, 4].map((n) => <button key={n} type="button" aria-pressed={n === k} className={btn(n === k)} onClick={() => setK(n)}>top-{n}</button>)}
        <span className="mx-1 h-5 border-l border-rule" />
        <button type="button" aria-pressed={skew > 0} className={btn(skew > 0)} onClick={() => setSkew(skew ? 0 : 0.6)}>popular experts</button>
        <button type="button" aria-pressed={ep} className={btn(ep)} onClick={() => setEp(!ep)}>4 GPUs</button>
        <button type="button" className={btn(false)} onClick={() => setSeed((seed * 7919) % 2147483647)}>new tokens</button>
      </div>
      <svg viewBox="0 0 680 262" className="w-full" role="img" aria-label={`Eight tokens routed to their top ${k} of eight experts. The largest expert group has ${big} tokens.`}>
        {Array.from({ length: E }, (_, e) => <text key={e} x={64 + e * cs + cs / 2} y={14} fontSize={10} textAnchor="middle" className="font-mono" fill={ep ? GPU[e >> 1] : 'var(--ink-faint)'}>e{e}</text>)}
        {pick.map((p, t) => (
          <g key={t}>
            <text x={58} y={22 + t * cs + 17} fontSize={10} textAnchor="end" className="font-mono" fill={ep ? GPU[t >> 1] : 'var(--ink-faint)'}>token {t}</text>
            {Array.from({ length: E }, (_, e) => <rect key={e} x={64 + e * cs + 1} y={22 + t * cs + 1} width={cs - 2} height={cs - 2} rx={3} fill={col(t)} fillOpacity={p.includes(e) ? 0.75 : 0.05} stroke="var(--rule)" strokeWidth={0.5} />)}
          </g>
        ))}
        <text x={310} y={128} fontSize={18} textAnchor="middle" className="fill-ink-faint">→</text>
        <text x={310} y={146} fontSize={10} textAnchor="middle" className="fill-ink-faint font-mono">sort by</text>
        <text x={310} y={158} fontSize={10} textAnchor="middle" className="fill-ink-faint font-mono">expert</text>
        <text x={gx + 30} y={14} fontSize={10} className="fill-ink-faint font-mono">one row per expert: its tokens, then padding</text>
        {groups.map((g, e) => (
          <g key={e}>
            <text x={gx + 22} y={22 + e * cs + 17} fontSize={10} textAnchor="end" className="font-mono" fill={ep ? GPU[e >> 1] : 'var(--ink-faint)'}>e{e}</text>
            {Array.from({ length: big }, (_, i) => (
              <g key={i}>
                <rect x={gx + 30 + i * cs + 1} y={22 + e * cs + 1} width={cs - 2} height={cs - 2} rx={3} fill={g[i] === undefined ? 'transparent' : col(g[i])} fillOpacity={0.75} stroke="var(--rule)" strokeDasharray={g[i] === undefined ? '3 3' : undefined} />
                {g[i] !== undefined && <text x={gx + 30 + i * cs + cs / 2} y={22 + e * cs + 17} fontSize={10} textAnchor="middle" className="fill-ink font-mono">t{g[i]}</text>}
              </g>
            ))}
          </g>
        ))}
        <text x={64} y={250} fontSize={11} className="fill-ink-soft font-mono">
          {`largest group: ${big} · padding: ${Math.round((1 - (T * k) / (E * big)) * 100)}% of the batched GEMM`}{ep ? ` · ${cross} of ${T * k} pairs cross GPUs` : ''}
        </text>
      </svg>
      <p className="mt-2 text-sm text-ink-soft">{ep ? 'Colours are GPUs: each holds two tokens and two experts. A coloured cell in a row of another colour is a token vector that must travel to its expert, and whose result must travel back.' : 'The left grid is what the router decides. The right one is what the GPU wants: tokens grouped by the weights they need.'}</p>
    </div>
  );
}
