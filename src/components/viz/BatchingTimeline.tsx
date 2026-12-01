import { useMemo, useState } from 'react';

/* Static vs continuous batching on the same requests. Time is counted in decode steps; each request needs 1 step of
   prefill and then `len` decode steps. Illustrative: every step is assumed to cost the same. */
const COLORS = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--violet)', 'var(--red)', 'var(--teal)'];
const SETS = [
  [3, 14, 5, 4, 9, 2, 12, 3, 6, 4, 2, 8],
  [10, 2, 2, 3, 15, 4, 3, 2, 5, 11, 3, 2],
  [6, 6, 5, 7, 6, 5, 6, 7, 5, 6, 6, 5],
];

type Seg = { req: number; slot: number; start: number; end: number };

function schedule(lens: number[], slots: number, continuous: boolean) {
  const segs: Seg[] = [];
  const finish: number[] = [];
  if (continuous) {
    const free = Array(slots).fill(0);              // when each slot is next free
    lens.forEach((len, i) => {
      const s = free.indexOf(Math.min(...free));
      const start = free[s];
      segs.push({ req: i, slot: s, start, end: start + len + 1 });
      free[s] = start + len + 1;
      finish[i] = start + len + 1;
    });
  } else {
    let t = 0;
    for (let b = 0; b < lens.length; b += slots) {
      const group = lens.slice(b, b + slots);
      const longest = Math.max(...group) + 1;
      group.forEach((len, k) => {
        segs.push({ req: b + k, slot: k, start: t, end: t + len + 1 });
        finish[b + k] = t + len + 1;
      });
      t += longest;                                // the batch runs until its longest request is done
    }
  }
  const total = Math.max(...segs.map((s) => s.end));
  const busy = segs.reduce((a, s) => a + s.end - s.start, 0);
  return { segs, total, util: busy / (total * slots), meanFinish: finish.reduce((a, b) => a + b, 0) / finish.length };
}

function Chart({ title, r, slots, horizon, t }: { title: string; r: ReturnType<typeof schedule>; slots: number; horizon: number; t: number }) {
  const W = 640, L = 46, H = 22, x = (s: number) => L + (s / horizon) * (W - L - 6);
  return (
    <div className="mb-4">
      <p className="mb-1 font-mono text-xs text-ink-soft">{title} · done at step {r.total} · slots busy {(r.util * 100).toFixed(0)}% · mean finish step {r.meanFinish.toFixed(1)}</p>
      <svg viewBox={`0 0 ${W} ${slots * H + 18}`} className="w-full" role="img" aria-label={`${title}: all requests finish at step ${r.total}, slots busy ${(r.util * 100).toFixed(0)}% of the time.`}>
        {Array.from({ length: slots }, (_, s) => (
          <g key={s}>
            <text x={2} y={s * H + 15} fontSize={9.5} className="fill-ink-faint font-mono">slot {s}</text>
            <rect x={x(0)} y={s * H + 3} width={x(r.total) - x(0)} height={H - 6} rx={3} fill="transparent" stroke="var(--rule)" strokeDasharray="3 3" />
          </g>
        ))}
        {r.segs.filter((g) => g.start < t).map((g) => {
          const end = Math.min(g.end, t), col = COLORS[g.req % COLORS.length];
          return (
            <g key={g.req}>
              <rect x={x(g.start)} y={g.slot * H + 3} width={Math.max(0, x(end) - x(g.start) - 1.5)} height={H - 6} rx={3} fill={col} opacity={0.75} />
              <rect x={x(g.start)} y={g.slot * H + 3} width={Math.max(0, Math.min(x(g.start + 1), x(end)) - x(g.start) - 1.5)} height={H - 6} rx={3} fill={col} />
              {end - g.start >= 2 && <text x={x(g.start) + 4} y={g.slot * H + 15} fontSize={9} fill="var(--paper)" className="font-mono">R{g.req}</text>}
            </g>
          );
        })}
        <line x1={x(Math.min(t, horizon))} x2={x(Math.min(t, horizon))} y1={0} y2={slots * H + 2} stroke="var(--ink)" strokeWidth={1} />
        <text x={x(0)} y={slots * H + 14} fontSize={9} className="fill-ink-faint font-mono">0</text>
        <text x={x(horizon) - 4} y={slots * H + 14} fontSize={9} textAnchor="end" className="fill-ink-faint font-mono">{horizon} steps</text>
      </svg>
    </div>
  );
}

export default function BatchingTimeline() {
  const [set, setSet] = useState(0);
  const [slots, setSlots] = useState(4);
  const [t, setT] = useState(999);
  const lens = SETS[set];
  const st = useMemo(() => schedule(lens, slots, false), [lens, slots]);
  const co = useMemo(() => schedule(lens, slots, true), [lens, slots]);
  const horizon = Math.max(st.total, co.total);
  const tt = Math.min(t, horizon);
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-xs">
        {['mixed lengths', 'a few long ones', 'all similar'].map((n, i) => (
          <button key={n} type="button" onClick={() => setSet(i)}
            className={`rounded-md border px-2.5 py-1 ${i === set ? 'border-ink bg-ink text-paper' : 'border-rule'}`}>{n}</button>
        ))}
        <label className="ml-2 flex items-center gap-2">batch slots
          <input type="range" min={2} max={6} value={slots} onChange={(e) => setSlots(+e.target.value)} className="accent-[var(--blue)]" />
          <span className="w-3">{slots}</span>
        </label>
        <label className="ml-2 flex items-center gap-2">time
          <input type="range" min={0} max={horizon} value={tt} onChange={(e) => setT(+e.target.value)} className="accent-[var(--blue)]" />
          <span className="w-6">{tt}</span>
        </label>
      </div>
      <p className="mb-3 font-mono text-xs text-ink-faint">12 requests, output lengths [{lens.join(', ')}] tokens; the darker first cell of each bar is its prefill</p>
      <Chart title="static: admit a batch, wait for all of it" r={st} slots={slots} horizon={horizon} t={tt} />
      <Chart title="continuous: refill a slot the step it frees" r={co} slots={slots} horizon={horizon} t={tt} />
      <p className="mt-1 text-sm text-ink-soft">
        In a static batch, a slot whose request has finished sits empty (dashed) until the longest request in its batch is done, and the
        requests queued behind the batch wait the whole time. Continuous batching makes the decision every step: as soon as one request
        finishes, the next one takes its slot. The more the lengths vary, the bigger the difference; with similar lengths the two nearly
        coincide.
      </p>
    </div>
  );
}
