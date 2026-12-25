import { useMemo, useState } from 'react';

/**
 * 13.1: sixteen requests on a toy continuous-batching server. Each step admits at most one waiting request (its prefill
 * takes PREFILL ms and stalls everyone) and decodes one token for each running request (25 + 4 × running ms).
 */
const N = 16, OUT = 24, SLOTS = 6, PREFILL = 80;
type Req = { arrive: number; start: number; tokens: number[] };

function simulate(rate: number): Req[] {
  let s = 7;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  let t = 0;
  const reqs: Req[] = Array.from({ length: N }, () => ({ arrive: (t += (-Math.log(Math.max(rnd(), 1e-9)) / rate) * 1000), start: 0, tokens: [] }));
  const waiting = [...reqs];
  let running: Req[] = [], now = 0;
  while (waiting.length || running.length) {
    if (!running.length && waiting[0].arrive > now) now = waiting[0].arrive;
    let dt = 25 + 4 * running.length;
    let fresh: Req | null = null;
    if (waiting.length && waiting[0].arrive <= now && running.length < SLOTS) {
      fresh = waiting.shift()!;
      fresh.start = now;
      dt += PREFILL;
    }
    now += dt;
    if (fresh) running.push(fresh);
    running.forEach((r) => r.tokens.push(now));
    running = running.filter((r) => r.tokens.length < OUT);
  }
  return reqs;
}

const ttft = (r: Req) => r.tokens[0] - r.arrive;
const tpot = (r: Req) => (r.tokens[OUT - 1] - r.tokens[0]) / (OUT - 1);
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.ceil(xs.length / 2) - 1];

export default function ServingMetrics() {
  const [rate, setRate] = useState(2);
  const [sloT, setSloT] = useState(500);
  const [sloP, setSloP] = useState(60);
  const [sel, setSel] = useState(5);
  const reqs = useMemo(() => simulate(rate), [rate]);
  const end = Math.max(...reqs.map((r) => r.tokens[OUT - 1]));
  const ok = (r: Req) => ttft(r) <= sloT && tpot(r) <= sloP;
  const good = reqs.filter(ok).length;
  const W = 680, x0 = 28, row = 13, H = N * row + 22;
  const x = (ms: number) => x0 + (ms / end) * (W - x0 - 6);
  const q = reqs[sel];
  const tiles: [string, string][] = [
    ['TTFT, median', `${median(reqs.map(ttft)).toFixed(0)} ms`],
    ['TPOT, median', `${median(reqs.map(tpot)).toFixed(0)} ms`],
    ['throughput', `${((N * OUT) / (end / 1000)).toFixed(0)} tok/s · ${(N / (end / 1000)).toFixed(1)} req/s`],
    ['goodput', `${(good / (end / 1000)).toFixed(1)} req/s (${good} of ${N})`],
  ];
  const slider = (label: string, v: number, set: (n: number) => void, min: number, max: number, step: number, unit: string) => (
    <label className="block">
      <span className="eyebrow flex justify-between">{label} <b className="text-ink">{v} {unit}</b></span>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => set(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
    </label>
  );
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 grid gap-4 sm:grid-cols-3">
        {slider('Arrivals', rate, setRate, 0.5, 8, 0.5, 'req/s')}
        {slider('TTFT target', sloT, setSloT, 150, 2000, 50, 'ms')}
        {slider('TPOT target', sloP, setSloP, 30, 100, 5, 'ms')}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${N} requests over time at ${rate} requests per second; ${good} meet both targets.`}>
        {reqs.map((r, i) => {
          const y = 4 + i * row, c = ok(r) ? 'var(--green)' : 'var(--red)';
          return (
            <g key={i} onClick={() => setSel(i)} style={{ cursor: 'pointer' }} opacity={i === sel ? 1 : 0.75}>
              <rect x={0} y={y - 1} width={W} height={row} fill={i === sel ? 'var(--blue)' : 'transparent'} opacity={0.12} />
              <text x={2} y={y + 9} fontSize={9} className="fill-ink-faint font-mono">r{i}</text>
              <rect x={x(r.arrive)} y={y + 4} width={Math.max(0, x(r.start) - x(r.arrive))} height={3} fill="var(--ink-faint)" opacity={0.6} />
              <rect x={x(r.start)} y={y + 1} width={x(r.tokens[0]) - x(r.start)} height={9} fill="var(--amber)" opacity={0.75} />
              {r.tokens.map((t, k) => <rect key={k} x={x(t) - 0.8} y={y + 1} width={1.8} height={9} fill={c} />)}
            </g>
          );
        })}
        <text x={x0} y={H - 4} fontSize={10} className="fill-ink-faint font-mono">0 s</text>
        <text x={W - 6} y={H - 4} textAnchor="end" fontSize={10} className="fill-ink-faint font-mono">{(end / 1000).toFixed(1)} s</text>
      </svg>
      <p className="mt-1 font-mono text-[11px] text-ink-faint">grey line: queued · <span className="text-[var(--amber)]">amber</span>: prefill · ticks: output tokens, <span className="text-[var(--green)]">green</span> if the request meets both targets, <span className="text-[var(--red)]">red</span> if not</p>
      <dl className="mt-3 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
        {tiles.map(([k, v]) => <div key={k} className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">{k}</dt><dd className="text-sm">{v}</dd></div>)}
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Request r{sel} (click a row to change it): {(q.start - q.arrive).toFixed(0)} ms queued + {(q.tokens[0] - q.start).toFixed(0)} ms prefill = <b>TTFT {ttft(q).toFixed(0)} ms</b>;
        then {OUT - 1} gaps averaging <b>TPOT {tpot(q).toFixed(0)} ms</b>, the longest <b>ITL {Math.max(...q.tokens.slice(1).map((t, k) => t - q.tokens[k])).toFixed(0)} ms</b>;
        end to end {((q.tokens[OUT - 1] - q.arrive) / 1000).toFixed(2)} s.
      </p>
    </div>
  );
}
