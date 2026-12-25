import { useMemo, useState } from 'react';

/** 15.3: 60 conversations of up to 8 turns on four replicas. Each turn resends its history; a replica that served the
 *  previous turn has it cached. Bars: prompt tokens found in the cache and prompt tokens prefilled, per replica. */
const R = 4, POL = ['round robin', 'least loaded', 'session hash', 'kv-aware'] as const;
type Policy = (typeof POL)[number];

function simulate(policy: Policy, heavy: boolean) {
  let s = 1234567;
  const rnd = () => ((s = (s * 48271) % 2147483647) / 2147483647);
  const conv = Array.from({ length: 60 }, (_, i) => ({ id: i, turns: 1 + Math.floor(rnd() * 8), size: heavy && i % 15 === 0 ? 3000 : 300, hist: 1000, home: Math.floor(rnd() * R) }));
  const cache: Map<number, number>[] = Array.from({ length: R }, () => new Map());
  const work = Array(R).fill(0), cached = Array(R).fill(0), load = Array(R).fill(0);
  let rr = 0;
  for (let turn = 0; turn < 8; turn++)
    for (const c of conv) {
      if (turn >= c.turns) continue;
      const prompt = c.hist + c.size;
      const min = (f: (g: number) => number) => Array.from({ length: R }, (_, g) => g).reduce((a, b) => (f(b) < f(a) ? b : a));
      const hit = (g: number) => cache[g].get(c.id) ?? 0;
      const g = policy === 'round robin' ? rr++ % R : policy === 'session hash' ? c.home : policy === 'least loaded' ? min((q) => load[q]) : min((q) => load[q] + prompt - hit(q));
      const h = hit(g);
      cached[g] += h;
      work[g] += prompt - h;
      load[g] += prompt - h;
      for (let q = 0; q < R; q++) load[q] = Math.max(0, load[q] - (policy === 'kv-aware' || policy === 'session hash' ? 130 : 420)); // replicas drain as time passes
      c.hist = prompt + 200;
      cache[g].set(c.id, c.hist);
    }
  return { work, cached };
}

export default function RouterPolicies() {
  const [policy, setPolicy] = useState<Policy>('round robin');
  const [heavy, setHeavy] = useState(false);
  const { work, cached } = useMemo(() => simulate(policy, heavy), [policy, heavy]);
  const top = useMemo(() => Math.max(...POL.flatMap((p) => { const r = simulate(p, heavy); return r.work.map((w, i) => w + r.cached[i]); })), [heavy]);
  const tw = work.reduce((a, b) => a + b, 0), tc = cached.reduce((a, b) => a + b, 0);
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 flex flex-wrap items-center gap-2">
        {POL.map((p) => <button key={p} type="button" aria-pressed={p === policy} className={btn(p === policy)} onClick={() => setPolicy(p)}>{p}</button>)}
        <span className="mx-1 h-5 border-l border-rule" />
        <button type="button" aria-pressed={heavy} className={btn(heavy)} onClick={() => setHeavy(!heavy)}>a few huge conversations</button>
      </div>
      <div className="space-y-2">
        {work.map((w, g) => (
          <div key={g} className="grid grid-cols-[5rem_1fr_7.5rem] items-center gap-2 font-mono text-xs">
            <span>replica {g}</span>
            <span className="flex h-6 overflow-hidden rounded-sm bg-paper-3">
              <span style={{ width: `${(w / top) * 100}%`, background: 'var(--amber)', opacity: 0.85 }} />
              <span style={{ width: `${(cached[g] / top) * 100}%`, background: 'var(--green)', opacity: 0.45 }} />
            </span>
            <span className="text-right">{(w / 1000).toFixed(0)}K computed</span>
          </div>
        ))}
      </div>
      <p className="mt-2 font-mono text-[11px] text-ink-faint"><span style={{ color: 'var(--amber)' }}>prompt tokens prefilled</span> · <span style={{ color: 'var(--green)' }}>prompt tokens already in that replica's cache</span></p>
      <dl className="mt-3 grid grid-cols-3 gap-3 font-mono text-xs">
        {[['cache hit rate', `${Math.round((100 * tc) / (tw + tc))}%`], ['total prefill', `${(tw / 1000).toFixed(0)}K tokens`], ['busiest ÷ average', `${(Math.max(...work) / (tw / R)).toFixed(2)}×`]].map(([k, v]) => <div key={k} className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">{k}</dt><dd className="text-lg">{v}</dd></div>)}
      </dl>
    </div>
  );
}
