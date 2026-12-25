import { useMemo, useState } from 'react';

/** 13.2: time in system for a one-server queue (Poisson arrivals, exponential service, mean 1 s), as a log histogram,
 *  and what a task that fans out into N parallel calls experiences. */
const N = 40000, BINS = 60, LO = -2, HI = 2.5;

function simulate(load: number) {
  let s = 99;
  const rnd = () => ((s = (s * 48271) % 2147483647) / 2147483647);
  const exp = (mean: number) => -mean * Math.log(Math.max(rnd(), 1e-12));
  let t = 0, free = 0;
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    t += exp(1 / load);
    free = Math.max(free, t) + exp(1);
    out[i] = free - t;
  }
  return out.sort();
}
const at = (xs: Float64Array, p: number) => xs[Math.max(0, Math.ceil(p * xs.length) - 1)];
const f = (v: number) => (v < 10 ? v.toFixed(1) : v.toFixed(0)) + ' s';

export default function TailLatency() {
  const [load, setLoad] = useState(70);
  const [fan, setFan] = useState(1);
  const xs = useMemo(() => simulate(load / 100), [load]);
  const hist = useMemo(() => {
    const h = new Array(BINS).fill(0);
    xs.forEach((v) => { h[Math.min(BINS - 1, Math.max(0, Math.floor(((Math.log10(v) - LO) / (HI - LO)) * BINS)))]++; });
    return h;
  }, [xs]);
  const mean = xs.reduce((a, b) => a + b, 0) / N;
  const marks: [string, number, string][] = [['p50', at(xs, 0.5), 'var(--green)'], ['mean', mean, 'var(--ink)'], ['p95', at(xs, 0.95), 'var(--amber)'], ['p99', at(xs, 0.99), 'var(--red)']];
  // the median of the max of N independent draws is the single-call quantile at 0.5^(1/N)
  const task = at(xs, 0.5 ** (1 / fan)), hit = 1 - 0.99 ** fan;
  const W = 680, H = 190, base = H - 20, top = Math.max(...hist);
  const px = (v: number) => ((Math.log10(v) - LO) / (HI - LO)) * W;
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        <label className="block"><span className="eyebrow flex justify-between">Load on the server <b className="text-ink">{load}%</b></span>
          <input type="range" min={10} max={97} value={load} onChange={(e) => setLoad(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
        <label className="block"><span className="eyebrow flex justify-between">Parallel calls per task <b className="text-ink">{fan}</b></span>
          <input type="range" min={1} max={100} value={fan} onChange={(e) => setFan(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Latency histogram at ${load}% load: median ${f(marks[0][1])}, p99 ${f(marks[3][1])}.`}>
        {hist.map((c, i) => <rect key={i} x={(i * W) / BINS + 0.5} width={W / BINS - 1} y={base - (c / top) * (base - 62)} height={(c / top) * (base - 62)} fill="var(--blue)" opacity={0.55} />)}
        {marks.map(([n, v, c], i) => (
          <g key={n}>
            <line x1={px(v)} x2={px(v)} y1={14 + i * 13} y2={base} stroke={c} strokeWidth={1.5} strokeDasharray={n === 'mean' ? '4 3' : undefined} />
            <text x={px(v) + 4} y={12 + i * 13} fontSize={11} fill={c} className="font-mono">{n} {f(v)}</text>
          </g>
        ))}
        {[0.01, 0.1, 1, 10, 100].map((v) => <text key={v} x={px(v) + (v === 0.01 ? 2 : 0)} y={H - 5} fontSize={10} textAnchor={v === 0.01 ? 'start' : 'middle'} className="fill-ink-faint font-mono">{v} s</text>)}
      </svg>
      <dl className="mt-3 grid grid-cols-1 gap-3 font-mono text-xs sm:grid-cols-3">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">p99 ÷ p50</dt><dd className="text-lg">{(marks[3][1] / marks[0][1]).toFixed(1)}×</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">typical task, waiting for all {fan}</dt><dd className="text-lg">{f(task)}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">tasks that hit a p99 call</dt><dd className="text-lg">{(hit * 100).toFixed(0)}%</dd></div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">Each request needs 1 s of work on average at every load. Everything beyond that is waiting. The axis is logarithmic, so the tail is longer than it looks. The task figures assume the calls are independent.</p>
    </div>
  );
}
