import { useState } from 'react';

/** 14.3: a decode pipeline. A micro-batch can't start its next token until it has left the last stage, so S stages need at
 *  least S micro-batches in flight to stay busy. Cells: which micro-batch each stage works on in each time slot. */
const COLORS = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--red)', 'var(--ink-soft)', 'var(--blue)', 'var(--amber)', 'var(--green)'];
const SLOTS = 20;

export default function PipelineBubbles() {
  const [S, setS] = useState(4);
  const [M, setM] = useState(1);
  const period = Math.max(S, M); // slots between two tokens of one micro-batch
  const cell = (stage: number, t: number) => {
    const k = t - stage;
    if (k < 0) return null;
    const mb = k % period;
    return mb < M ? { mb, tok: Math.floor(k / period) } : null;
  };
  const busy = Math.min(1, M / S);
  const W = 680, x0 = 62, cw = (W - x0) / SLOTS, rh = 30;
  const slider = (label: string, v: number, set: (n: number) => void, min: number, max: number) => (
    <label className="block"><span className="eyebrow flex justify-between">{label} <b className="text-ink">{v}</b></span>
      <input type="range" min={min} max={max} value={v} onChange={(e) => set(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
  );
  return (
    <div className="not-prose text-ink">
      <div className="mb-4 grid gap-4 sm:grid-cols-2">{slider('Stages (GPUs)', S, setS, 1, 6)}{slider('Micro-batches in flight', M, setM, 1, 8)}</div>
      <svg viewBox={`0 0 ${W} ${S * rh + 20}`} className="w-full" role="img" aria-label={`${S} pipeline stages with ${M} micro-batches: each stage is busy ${Math.round(busy * 100)}% of the time.`}>
        {Array.from({ length: S }, (_, s) => (
          <g key={s}>
            <text x={0} y={s * rh + 19} fontSize={11} className="fill-ink font-mono">stage {s}</text>
            {Array.from({ length: SLOTS }, (_, t) => {
              const c = cell(s, t);
              return (
                <g key={t}>
                  <rect x={x0 + t * cw + 1} y={s * rh + 3} width={cw - 2} height={rh - 6} rx={3} fill={c ? COLORS[c.mb] : 'transparent'} fillOpacity={0.65} stroke={c ? 'none' : 'var(--rule)'} strokeDasharray="3 3" />
                  {c && <text x={x0 + t * cw + cw / 2} y={s * rh + 19} fontSize={10} textAnchor="middle" className="fill-ink font-mono">{String.fromCharCode(65 + c.mb)}{c.tok + 1}</text>}
                </g>
              );
            })}
          </g>
        ))}
        <text x={x0} y={S * rh + 15} fontSize={10} className="fill-ink-faint font-mono">time →   A1 = micro-batch A, its 1st token · dashed = idle</text>
      </svg>
      <dl className="mt-3 grid grid-cols-1 gap-3 font-mono text-xs sm:grid-cols-3">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">each GPU is busy</dt><dd className="text-lg">{Math.round(busy * 100)}%</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">slots between a user's tokens</dt><dd className="text-lg">{period}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">micro-batches finished per {S} slots</dt><dd className="text-lg">{((S * M) / period).toFixed(1)}</dd></div>
      </dl>
    </div>
  );
}
