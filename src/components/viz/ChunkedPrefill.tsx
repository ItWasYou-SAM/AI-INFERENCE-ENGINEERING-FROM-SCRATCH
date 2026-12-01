import { useState } from 'react';

/* Steps of an engine serving 32 decoding users when one long prompt arrives. Assumed costs, roughly an 8B model on one
   H100-class GPU: a step takes 12 ms plus 0.03 ms per prefill token. Illustrative, not measured (the lab measures it). */
const BASE = 12;
const PER_TOK = 0.03;
const CHUNKS = [0, 256, 512, 1024, 2048, 4096];

function simulate(prompt: number, chunk: number) {
  const steps: { t0: number; t1: number; prefill: number }[] = [];
  let t = 0, left = prompt, arrived = false, ttft = 0;
  for (let i = 0; i < 400 && t < 1400; i++) {
    if (!arrived && t >= 60) arrived = true;                      // the long prompt arrives at 60 ms
    let pf = 0;
    if (arrived && left > 0) pf = chunk === 0 ? left : Math.min(chunk, left);
    const dt = BASE + PER_TOK * pf;
    steps.push({ t0: t, t1: t + dt, prefill: pf });
    left -= pf;
    t += dt;
    if (arrived && left === 0 && !ttft) ttft = t - 60;
  }
  const gaps = steps.map((s) => s.t1 - s.t0);
  return { steps, ttft, maxGap: Math.max(...gaps) };
}

export default function ChunkedPrefill() {
  const [prompt, setPrompt] = useState(8000);
  const [ci, setCi] = useState(0);
  const chunk = CHUNKS[ci];
  const r = simulate(prompt, chunk);
  const W = 660, L = 92, span = 900, x = (ms: number) => L + (Math.min(ms, span) / span) * (W - L - 8);
  const shown = r.steps.filter((s) => s.t0 < span);
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 grid gap-3 font-mono text-xs md:grid-cols-2">
        <label>long prompt: {prompt.toLocaleString()} tokens
          <input type="range" min={1000} max={16000} step={500} value={prompt} onChange={(e) => setPrompt(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
        <label>chunk size (token budget per step): {chunk === 0 ? 'no chunking' : chunk.toLocaleString()}
          <input type="range" min={0} max={CHUNKS.length - 1} value={ci} onChange={(e) => setCi(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
      </div>
      <svg viewBox={`0 0 ${W} 130`} className="w-full" role="img" aria-label={`With ${chunk === 0 ? 'no chunking' : `chunks of ${chunk}`}, the longest gap between decode tokens is ${r.maxGap.toFixed(0)} ms and the long prompt's first token takes ${r.ttft.toFixed(0)} ms.`}>
        <text x={2} y={26} fontSize={9.5} className="fill-ink-faint font-mono">engine steps</text>
        <text x={2} y={64} fontSize={9.5} className="fill-ink-faint font-mono">32 decoders</text>
        <text x={2} y={100} fontSize={9.5} className="fill-ink-faint font-mono">long prompt</text>
        {shown.map((s, i) => (
          <g key={i}>
            <rect x={x(s.t0)} y={14} width={Math.max(0.5, x(s.t1) - x(s.t0) - 1)} height={18} rx={2}
              fill={s.prefill ? 'var(--amber)' : 'var(--blue)'} opacity={s.prefill ? 0.8 : 0.35} />
            <line x1={x(s.t1)} x2={x(s.t1)} y1={52} y2={70} stroke="var(--blue)" strokeWidth={1.2} />
            {s.prefill > 0 && <rect x={x(s.t0)} y={90} width={Math.max(0.5, x(s.t1) - x(s.t0) - 1)} height={14} rx={2} fill="var(--amber)" opacity={0.8} />}
          </g>
        ))}
        <line x1={x(60)} x2={x(60)} y1={84} y2={110} stroke="var(--red)" strokeDasharray="2 2" />
        <text x={x(60) + 3} y={120} fontSize={9} fill="var(--red)" className="font-mono">arrives</text>
        {r.ttft > 0 && r.ttft + 60 < span && <text x={x(60 + r.ttft) + 3} y={120} fontSize={9} className="fill-ink-soft font-mono">first token</text>}
        <text x={W - 8} y={128} fontSize={9} textAnchor="end" className="fill-ink-faint font-mono">{span} ms</text>
      </svg>
      <dl className="mt-2 grid grid-cols-3 gap-3 font-mono text-xs">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">longest gap between a decoder's tokens</dt><dd className="text-lg" style={{ color: r.maxGap > 50 ? 'var(--red)' : undefined }}>{r.maxGap.toFixed(0)} ms</dd><dd className="text-[0.65rem] text-ink-faint">normally {BASE} ms</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">long prompt's time to first token</dt><dd className="text-lg">{r.ttft.toFixed(0)} ms</dd><dd className="text-[0.65rem] text-ink-faint">prefill alone: {(PER_TOK * prompt).toFixed(0)} ms</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">steps that carry prefill</dt><dd className="text-lg">{r.steps.filter((s) => s.prefill).length}</dd><dd className="text-[0.65rem] text-ink-faint">each adds {BASE} ms of fixed cost</dd></div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Each tick on the decoders' row is one more token for each of the 32 users. Without chunking, the step that prefills the whole
        prompt is long and every user's stream freezes for it. Chunking spreads the prompt over many short steps that also carry the
        decodes, so the streams keep moving, at the cost of a later first token for the long prompt. (Assumed costs: {BASE} ms per step
        plus {PER_TOK} ms per prefill token.)
      </p>
    </div>
  );
}
