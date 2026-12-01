import { useMemo, useState } from 'react';

/* Speculative decoding, round by round. The target's (greedy) continuation is fixed; each draft token agrees with it with
   probability alpha, independently. Illustrative: real acceptance is not independent from token to token. */
const TARGET = 'The old lighthouse keeper climbed the spiral stairs every evening , lit the great lamp , and watched the ships pass safely through the narrow strait below .'.split(' ');
const WRONG = ['a', 'young', 'tower', 'walked', 'stone', 'steps', 'night', 'and', 'big', 'light', 'saw', 'boats', 'go', 'slowly', 'past', 'wide', 'bay', 'above'];

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

type Round = { draft: { w: string; ok: boolean }[]; extra: string };

function simulate(k: number, alpha: number, seed: number) {
  const r = rng(seed);
  const rounds: Round[] = [];
  let pos = 0;
  while (pos < TARGET.length) {
    const draft: Round['draft'] = [];
    let accepted = 0, failed = false;
    for (let j = 0; j < k && pos + j < TARGET.length; j++) {
      const ok = !failed && r() < alpha;
      if (!failed && !ok) failed = true;
      draft.push({ w: ok ? TARGET[pos + j] : WRONG[(pos + j) % WRONG.length], ok });
      if (ok) accepted++;
    }
    pos += accepted;
    const extra = pos < TARGET.length ? TARGET[pos] : '';
    if (extra) pos++;
    rounds.push({ draft, extra });
  }
  return rounds;
}

export default function SpecDecode() {
  const [k, setK] = useState(4);
  const [alpha, setAlpha] = useState(0.7);
  const [c, setC] = useState(0.1);
  const [seed, setSeed] = useState(3);
  const rounds = useMemo(() => simulate(k, alpha, seed), [k, alpha, seed]);
  const perFwd = TARGET.length / rounds.length;
  const expected = alpha >= 1 ? k + 1 : (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
  const speedup = expected / (k * c + 1);
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 grid gap-x-5 gap-y-2 font-mono text-xs sm:grid-cols-3">
        <label>draft length k: {k}
          <input type="range" min={1} max={8} value={k} onChange={(e) => setK(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
        <label>acceptance α: {alpha.toFixed(2)}
          <input type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
        <label>draft cost / target cost c: {c.toFixed(2)}
          <input type="range" min={0} max={1} step={0.05} value={c} onChange={(e) => setC(+e.target.value)} className="w-full accent-[var(--blue)]" /></label>
      </div>
      <div className="max-h-72 overflow-auto rounded-md border border-rule bg-paper p-3 font-mono text-[0.72rem] leading-relaxed">
        {rounds.map((rd, i) => (
          <div key={i} className="flex flex-wrap items-baseline gap-x-1">
            <span className="w-16 shrink-0 text-ink-faint">round {i + 1}</span>
            {rd.draft.map((d, j) => {
              const before = rd.draft.slice(0, j).every((x) => x.ok);
              const style = d.ok && before ? { color: 'var(--green)' } : before ? { color: 'var(--red)', textDecoration: 'line-through' } : { color: 'var(--ink-faint)', textDecoration: 'line-through' };
              return <span key={j} style={style}>{d.w}</span>;
            })}
            {rd.extra && <span className="rounded px-0.5" style={{ background: 'var(--highlight)' }}>{rd.extra}</span>}
          </div>
        ))}
      </div>
      <p className="mt-2 font-mono text-xs text-ink-soft">
        <span style={{ color: 'var(--green)' }}>accepted draft</span> · <span style={{ color: 'var(--red)', textDecoration: 'line-through' }}>first rejected</span> ·{' '}
        <span className="text-ink-faint line-through">discarded after it</span> · <span className="rounded px-0.5" style={{ background: 'var(--highlight)' }}>the target's own token</span>
        <button type="button" onClick={() => setSeed(seed + 1)} className="ml-3 rounded-md border border-rule px-2 py-0.5">rerun</button>
      </p>
      <dl className="mt-3 grid grid-cols-3 gap-3 font-mono text-xs">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">target forwards</dt><dd className="text-lg">{rounds.length} <span className="text-xs text-ink-faint">vs {TARGET.length} plain</span></dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">tokens per target forward</dt><dd className="text-lg">{perFwd.toFixed(2)}</dd><dd className="text-[0.65rem] text-ink-faint">expected (1 − α^(k+1)) / (1 − α) = {expected.toFixed(2)}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">speedup at batch 1</dt><dd className="text-lg" style={{ color: speedup < 1 ? 'var(--red)' : undefined }}>{speedup.toFixed(2)}×</dd><dd className="text-[0.65rem] text-ink-faint">expected tokens / (k·c + 1)</dd></div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Each round, the draft proposes k tokens and the target checks all of them in one forward pass. The target keeps the drafts up to the
        first one it disagrees with, and always adds one token of its own: the correction, or a bonus token if every draft was right. So
        every round makes at least one token of progress, and the output is exactly what the target alone would have produced. Whether it is
        faster depends on α and on how much a draft step costs: try c = 0.9, which is what a 135M draft costs next to a 360M target on the
        course's laptop GPU.
      </p>
    </div>
  );
}
