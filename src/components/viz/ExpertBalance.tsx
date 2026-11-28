import { useMemo, useState } from 'react';

/**
 * 14.7: per-GPU load of one MoE layer under expert parallelism, for one decode step.
 * 256 routed experts, top-8. Expert popularity is lognormal with spread sigma (sigma = 0 is uniform).
 * Expected tokens per expert = (G × batch) × 8 × p_e; the realized count is sampled around it (Gaussian approximation),
 * because each step's tokens choose experts afresh. Default placement: GPU g holds experts [g·E/G, (g+1)·E/G).
 * EPLB-style balancing plans on the EXPECTED loads: give R redundant slots to the experts with the highest load per
 * replica, then pack replicas heaviest-first onto the least-loaded GPU with a free slot. Each step then sees the realized counts.
 */
const E = 256, K = 8;
const GPUS = [8, 16, 32, 64] as const;

function rng(seed: number) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
}
function gauss(r: () => number) {
  return Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
}

function popularity(sigma: number) {
  const r = rng(12345);
  const w = Array.from({ length: E }, () => Math.exp(sigma * gauss(r)));
  const tot = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / tot);
}

/** Returns, for each GPU, the list of [expert, replicas of that expert] it hosts. */
function plan(expected: number[], G: number, R: number) {
  if (R === 0) return Array.from({ length: G }, (_, g) =>
    Array.from({ length: E / G }, (_, i) => [g * (E / G) + i, 1] as [number, number]));
  const reps = new Array(E).fill(1);
  for (let k = 0; k < R; k++) {
    let best = 0;
    for (let e = 1; e < E; e++) if (expected[e] / reps[e] > expected[best] / reps[best]) best = e;
    reps[best]++;
  }
  const items: [number, number][] = [];
  expected.forEach((_, e) => { for (let i = 0; i < reps[e]; i++) items.push([e, reps[e]]); });
  items.sort((a, b) => expected[b[0]] / b[1] - expected[a[0]] / a[1]);
  const slots = (E + R) / G;
  const load = new Array(G).fill(0), out: [number, number][][] = Array.from({ length: G }, () => []);
  for (const it of items) {
    let g = -1;
    for (let i = 0; i < G; i++) if (out[i].length < slots && (g < 0 || load[i] < load[g])) g = i;
    load[g] += expected[it[0]] / it[1];
    out[g].push(it);
  }
  return out;
}

function stepLoads(p: number[], G: number, R: number, batch: number, seed: number) {
  const T = G * batch;
  const expected = p.map((x) => Math.min(T, T * K * x));
  const r = rng(seed);
  const realized = expected.map((m) => Math.max(0, Math.round(m + Math.sqrt(m) * gauss(r))));
  return plan(expected, G, R).map((list) => list.reduce((a, [e, n]) => a + realized[e] / n, 0));
}

export default function ExpertBalance() {
  const [G, setG] = useState<(typeof GPUS)[number]>(32);
  const [s, setS] = useState(0.6);
  const [eplb, setEplb] = useState(false);
  const [batch, setBatch] = useState(128);
  const R = eplb ? G : 0; // one redundant slot per GPU

  const p = useMemo(() => popularity(s), [s]);
  const load = useMemo(() => stepLoads(p, G, R, batch, 7 + G), [p, G, R, batch]);
  const mean = load.reduce((a, b) => a + b, 0) / G;
  const max = Math.max(...load);
  const hottest = Math.min(1, Math.max(...p) * K);

  const tokensPerExpert = (G * batch * K) / E; // tokens each expert sees per step, cluster-wide
  const tpTokensPerExpert = (batch * K) / E;   // if every GPU ran a full replica on its own batch

  const W = 680, H = 150, x0 = 30, bw = (W - x0 - 10) / G;
  const yMax = Math.max(max / mean, 2.2);
  const y = (v: number) => H - 18 - (v / yMax) * (H - 30);

  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">EP degree</span>
        {GPUS.map((g) => (
          <button key={g} type="button" aria-pressed={g === G} onClick={() => setG(g)} className={btn(g === G)}>{g} GPUs</button>
        ))}
        <span className="mx-2 h-5 border-l border-rule" />
        <button type="button" aria-pressed={eplb} onClick={() => setEplb(!eplb)} className={btn(eplb)}>
          {eplb ? `EPLB on: ${G} redundant experts` : 'EPLB off'}
        </button>
      </div>
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        <label className="block">
          <span className="eyebrow flex justify-between">Routing skew, lognormal <span className="normal-case">σ</span> <b className="text-ink">{s.toFixed(2)}{s === 0 ? ' · uniform' : ''}</b></span>
          <input type="range" min={0} max={1.2} step={0.05} value={s} onChange={(e) => setS(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
        <label className="block">
          <span className="eyebrow flex justify-between">Decode tokens per GPU per step <b className="text-ink">{batch}</b></span>
          <input type="range" min={8} max={512} step={8} value={batch} onChange={(e) => setBatch(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
        aria-label={`${G} GPUs, skew ${s}: the busiest GPU has ${(max / mean).toFixed(2)} times the average load.`}>
        {[1, 2].filter((v) => v <= yMax).map((v) => (
          <g key={v}>
            <line x1={x0} x2={W - 10} y1={y(v)} y2={y(v)} stroke="var(--rule)" strokeDasharray={v === 1 ? '0' : '3 3'} />
            <text x={0} y={y(v) + 4} fontSize={10} className="fill-ink-faint font-mono">{v}×</text>
          </g>
        ))}
        {load.map((l, g) => (
          <rect key={g} x={x0 + g * bw + 0.5} y={y(l / mean)} width={Math.max(1, bw - 1)} height={y(0) - y(l / mean)} rx={1.5}
            fill={l === max ? 'var(--red)' : 'var(--blue)'} opacity={0.8} />
        ))}
        <text x={x0} y={H - 3} fontSize={10} className="fill-ink-faint font-mono">GPU 0</text>
        <text x={W - 10} y={H - 3} textAnchor="end" fontSize={10} className="fill-ink-faint font-mono">GPU {G - 1} · bars = load ÷ average</text>
      </svg>

      <dl className="mt-2 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">busiest GPU ÷ average</dt>
          <dd className="text-lg" style={{ color: max / mean < 1.15 ? 'var(--green)' : max / mean < 1.5 ? 'var(--amber)' : 'var(--red)' }}>{(max / mean).toFixed(2)}×</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">MoE efficiency (avg ÷ max)</dt>
          <dd className="text-lg">{Math.round((100 * mean) / max)}%</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">tokens that pick the hottest expert</dt>
          <dd className="text-lg">{(100 * hottest).toFixed(0)}% <span className="text-xs text-ink-faint">(uniform {(100 * K / E).toFixed(1)}%)</span></dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">tokens per expert per step</dt>
          <dd className="text-lg">{tokensPerExpert.toFixed(0)} <span className="text-xs text-ink-faint">vs {tpTokensPerExpert.toFixed(1)} on one replica</span></dd>
        </div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Every GPU waits for the slowest one at the next all-to-all, so the step takes as long as the red bar. Even uniform routing (σ = 0) isn't perfectly balanced at small batches,
        because each step's tokens pick experts at random. Real routers are skewed, and the skew lands on whichever GPUs hold the popular experts. The right-hand number is
        why wide EP pays: an expert's GEMM gets rows from every GPU's batch, not just one.
      </p>
    </div>
  );
}
