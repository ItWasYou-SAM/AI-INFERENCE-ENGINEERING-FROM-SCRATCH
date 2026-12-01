import { useMemo, useState } from 'react';

/* Real next-token distributions from SmolLM2-360M (labs/m11/11.1/sampling.py): the 40 most likely of 49,152 tokens.
   Temperature and the filters are applied to these 40, renormalized among themselves. */
const DISTS = {
  confident: {
    prompt: 'The capital of France is',
    tokens: [' Paris', ' located', ' a', ' the', ' *', ' also', ' known', ' **', ' not', ' called', ' named', ' in', ' [', ',', " '", ' "', ' actually', ' situated', '...', ':', ' France', ' City', ' (', ' built', ' often', ' currently', ' indeed', ' officially', ' ______', ' famous', ' light', ' Rome', ' city', ' ', ' based', ' typically', ' usually', ' Mar', '\\n', ' Versailles'],
    probs: [0.91227, 0.03271, 0.00753, 0.00615, 0.00494, 0.00464, 0.0035, 0.00295, 0.00277, 0.00252, 0.00185, 0.00131, 0.00094, 0.00091, 0.00089, 0.00084, 0.00081, 0.0007, 0.00056, 0.00049, 0.00046, 0.00046, 0.00042, 0.0004, 0.00037, 0.00033, 0.00032, 0.00032, 0.00029, 0.00026, 0.00024, 0.0002, 0.0002, 0.00016, 0.00014, 0.00013, 0.00013, 0.00013, 0.00013, 0.00012],
    rest: 0.00551,
  },
  open: {
    prompt: 'My favourite thing to do on a Sunday is',
    tokens: [' to', ' go', ' take', ' get', ' walk', ' have', ' sit', ' spend', ' going', ' just', ' visit', ' catch', ' make', ' head', ' read', ' listen', ' find', ' cook', ' play', ' pick', ' grab', ' a', ' start', ' watch', ' having', '...', ' watching', ' drive', ' ride', ' put', ' run', ',', ' getting', ' look', ' hang', ' open', ' travel', ' buy', ' explore', ' bake'],
    probs: [0.39939, 0.11623, 0.03893, 0.02676, 0.02084, 0.01561, 0.01377, 0.01314, 0.01197, 0.01142, 0.01064, 0.00947, 0.00869, 0.00829, 0.00761, 0.00557, 0.00548, 0.00519, 0.00511, 0.00491, 0.00472, 0.00454, 0.00417, 0.00374, 0.00365, 0.00359, 0.00275, 0.00271, 0.00269, 0.00261, 0.00257, 0.00241, 0.00241, 0.0023, 0.00225, 0.00221, 0.00203, 0.00198, 0.00197, 0.00197],
    rest: 0.20371,
  },
};
type Key = keyof typeof DISTS;

function apply(probs: number[], T: number, k: number, p: number, minP: number) {
  if (T === 0) return probs.map((_, i) => (i === 0 ? 1 : 0));
  const t = probs.map((x) => Math.pow(x, 1 / T));
  const s = t.reduce((a, b) => a + b, 0);
  const q = t.map((x) => x / s);                              // already sorted, most likely first
  let cum = 0;
  const keep = q.map((x, i) => {
    const ok = (k === 0 || i < k) && (p >= 1 || cum < p) && x >= minP * q[0];
    cum += x;
    return ok;
  });
  const z = q.reduce((a, x, i) => a + (keep[i] ? x : 0), 0);
  return q.map((x, i) => (keep[i] ? x / z : -x));   // kept: renormalized probability; dropped: minus its pre-filter probability
}

export default function SamplingFilters() {
  const [key, setKey] = useState<Key>('open');
  const [T, setT] = useState(1);
  const [k, setK] = useState(0);
  const [p, setP] = useState(1);
  const [minP, setMinP] = useState(0);
  const [drawn, setDrawn] = useState<number[]>([]);
  const d = DISTS[key];
  const res = useMemo(() => apply(d.probs, T, k, p, minP), [d, T, k, p, minP]);
  const kept = res.filter((x) => x > 0).length;
  const draw = () => {
    let r = Math.random(), i = 0;
    for (; i < res.length; i++) { if (res[i] > 0) { r -= res[i]; if (r <= 0) break; } }
    setDrawn([Math.min(i, res.length - 1), ...drawn].slice(0, 12));
  };
  const W = 640, H = 150, bw = W / res.length;
  const maxv = Math.max(...res.map(Math.abs), 0.05);
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-xs">
        {(Object.keys(DISTS) as Key[]).map((n) => (
          <button key={n} type="button" onClick={() => { setKey(n); setDrawn([]); }}
            className={`rounded-md border px-2.5 py-1 ${n === key ? 'border-ink bg-ink text-paper' : 'border-rule'}`}>{n}: “{DISTS[n].prompt} …”</button>
        ))}
      </div>
      <div className="mb-3 grid gap-x-5 gap-y-2 font-mono text-xs sm:grid-cols-2">
        <label>temperature {T === 0 ? '0 (greedy)' : T.toFixed(1)}
          <input type="range" min={0} max={2} step={0.1} value={T} onChange={(e) => setT(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
        <label>top-k {k === 0 ? 'off' : k}
          <input type="range" min={0} max={40} step={1} value={k} onChange={(e) => setK(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
        <label>top-p {p >= 1 ? 'off' : p.toFixed(2)}
          <input type="range" min={0.05} max={1} step={0.05} value={p} onChange={(e) => setP(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
        <label>min-p {minP === 0 ? 'off' : minP.toFixed(2)}
          <input type="range" min={0} max={0.5} step={0.01} value={minP} onChange={(e) => setMinP(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
      </div>
      <svg viewBox={`0 0 ${W} ${H + 62}`} className="w-full" role="img" aria-label={`${kept} of the 40 most likely tokens are kept; the most likely now has probability ${(Math.max(...res) * 100).toFixed(0)}%.`}>
        {res.map((v, i) => {
          const h = (Math.abs(v) / maxv) * H;
          return (
            <g key={i}>
              <rect x={i * bw + 1} y={H - h} width={bw - 2} height={Math.max(h, 0.5)} rx={1.5}
                fill={v > 0 ? 'var(--blue)' : 'transparent'} stroke={v > 0 ? 'none' : 'var(--ink-faint)'} strokeDasharray="2 2" opacity={v > 0 ? 0.8 : 0.6} />
              <text x={i * bw + bw / 2} y={H + 6} fontSize={8.5} transform={`rotate(70 ${i * bw + bw / 2} ${H + 6})`}
                className={v > 0 ? 'fill-ink font-mono' : 'fill-ink-faint font-mono'}>{d.tokens[i].replace(/^ /, '·')}</text>
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex flex-wrap items-center gap-3 font-mono text-xs">
        <span>kept <b>{kept}</b> of these 40 · most likely now {(Math.max(...res) * 100).toFixed(1)}%</span>
        <button type="button" onClick={draw} className="rounded-md border border-ink bg-ink px-2.5 py-1 text-paper">draw a token</button>
        <span className="text-ink-soft">{drawn.map((i) => d.tokens[i].replace(/^ /, '·')).join('  ')}</span>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        The bars are SmolLM2-360M's real probabilities for the 40 most likely next tokens (the other 49,112 tokens hold
        {` ${(d.rest * 100).toFixed(1)}%`} of the mass and are not shown). Dashed bars are dropped by the filters; the kept ones are renormalized
        and the token is drawn from them. Raise the temperature on the open prompt and compare how many tokens top-p and min-p keep. Among
        only these 40, top-p can keep at most 40; over the full vocabulary at temperature 1.5 the lab counts 3,967.
      </p>
    </div>
  );
}
