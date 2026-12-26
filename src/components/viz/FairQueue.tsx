import { useMemo, useState } from 'react';

/** 10.10: a server with one unit of work per tick and three tenants. FCFS serves in arrival order;
 *  VTC serves the waiting tenant that has received the least service so far. */
const TICKS = 90, NAMES = ['A', 'B', 'C'], COLORS = ['var(--blue)', 'var(--green)', 'var(--red)'];
type Policy = 'fcfs' | 'vtc';
type Req = { who: number; t: number; size: number; start: number };

function simulate(policy: Policy, burst: number, big: boolean) {
  const q: Req[] = [], all: Req[] = [], ran: number[] = [], served = [0, 0, 0], line: number[][] = [];
  let cur: Req | null = null, left = 0;
  for (let t = 0; t < TICKS; t++) {
    const add = (who: number, size: number) => { const r = { who, t, size, start: -1 }; q.push(r); all.push(r); };
    if (t % 10 === 0) add(0, 2);
    if (t % 10 === 5) add(1, 2);
    if (t >= 15 && t < 60 && t % 5 === 0) for (let i = 0; i < burst; i++) add(2, big ? 6 : 2);
    if (!cur && q.length) {
      let i = 0;
      const waiting = [0, 1, 2].filter((w) => q.some((r) => r.who === w));
      if (policy === 'vtc') { const w = waiting.reduce((a, b) => (served[b] < served[a] ? b : a)); i = q.findIndex((r) => r.who === w); }
      cur = q.splice(i, 1)[0];
      cur.start = t;
      left = cur.size;
    }
    ran.push(cur ? cur.who : -1);
    if (cur) { served[cur.who]++; if (--left === 0) cur = null; }
    line.push([...served]);
  }
  const wait = [0, 1, 2].map((w) => { const xs = all.filter((r) => r.who === w).map((r) => (r.start < 0 ? TICKS : r.start) - r.t); return xs.length ? Math.max(...xs) : 0; });
  return { ran, line, wait, served };
}

export default function FairQueue() {
  const [policy, setPolicy] = useState<Policy>('fcfs');
  const [burst, setBurst] = useState(3);
  const [big, setBig] = useState(false);
  const r = useMemo(() => simulate(policy, burst, big), [policy, burst, big]);
  const W = 680, H = 130, x = (t: number) => (t / TICKS) * W, top = Math.max(...r.served, 10), y = (v: number) => H - 6 - (v / top) * (H - 16);
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {([['fcfs', 'first come, first served'], ['vtc', 'virtual token counter']] as [Policy, string][]).map(([p, l]) => <button key={p} type="button" aria-pressed={p === policy} className={btn(p === policy)} onClick={() => setPolicy(p)}>{l}</button>)}
        <span className="mx-1 h-5 border-l border-rule" />
        <button type="button" aria-pressed={big} className={btn(big)} onClick={() => setBig(!big)}>C's requests are 3× longer</button>
      </div>
      <label className="mb-4 block"><span className="eyebrow flex justify-between">Tenant C sends, every 5 ticks <b className="text-ink">{burst} request{burst === 1 ? '' : 's'}</b></span>
        <input type="range" min={0} max={5} value={burst} onChange={(e) => setBurst(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
      <svg viewBox={`0 0 ${W} ${H + 26}`} className="w-full" role="img" aria-label={`Service received by three tenants under ${policy}. Longest waits: A ${r.wait[0]}, B ${r.wait[1]}, C ${r.wait[2]} ticks.`}>
        {r.ran.map((w, t) => w >= 0 && <rect key={t} x={x(t)} y={2} width={W / TICKS - 0.8} height={16} fill={COLORS[w]} opacity={0.75} />)}
        <g transform="translate(0 24)">
          {[0, 1, 2].map((w) => <polyline key={w} fill="none" stroke={COLORS[w]} strokeWidth={2} points={r.line.map((s, t) => `${x(t + 1)},${y(s[w])}`).join(' ')} />)}
          {[0, 1, 2].map((w) => <text key={w} x={W - 4} y={y(r.served[w]) - 4 - (w === 1 ? 9 : 0)} textAnchor="end" fontSize={11} fill={COLORS[w]} className="font-mono">{NAMES[w]}</text>)}
        </g>
      </svg>
      <p className="font-mono text-[11px] text-ink-faint">top: who is being served in each tick · lines: total service received so far</p>
      <dl className="mt-3 grid grid-cols-3 gap-3 font-mono text-xs">
        {NAMES.map((n, w) => <div key={n} className="rounded-md border border-rule bg-paper p-3"><dt style={{ color: COLORS[w] }}>tenant {n}, longest wait</dt><dd className="text-lg">{r.wait[w]} ticks</dd></div>)}
      </dl>
    </div>
  );
}
