import { useState } from 'react';

const SMS = 20;
// measured in labs/m09/9.5 (RTX 3050 Laptop, L = 16384): us per call
const MEASURED: Record<string, Record<number, number>> = {
  '8': { 1: 1077.9, 2: 584.7, 4: 429.1, 8: 532.2, 16: 470.5, 32: 444.6, 64: 441.0 },
  '32': { 1: 1644.0, 5: 1644.1 },
};
const SPLITS = [1, 2, 4, 8, 16, 32];
const NK = 24; // keys in the merge example
const score = (k: number) => +(Math.sin(k * 2.3 + 1.1) * 2.2 + (k % 7 === 5 ? 2.0 : 0) + k * 0.04).toFixed(2);

export default function SplitKV() {
  const [kvh, setKvh] = useState(8);
  const [S, setS] = useState(1);
  const blocks = kvh * S;
  const busySMs = Math.min(SMS, blocks);
  const meas = MEASURED[String(kvh)][S];

  // merge example: one query, NK keys split into Se chunks
  const Se = Math.min(S, 6);
  const chunk = Math.ceil(NK / Se);
  const parts = Array.from({ length: Se }, (_, s) => {
    const ks = Array.from({ length: NK }, (_, k) => k).slice(s * chunk, (s + 1) * chunk);
    const m = Math.max(...ks.map(score));
    return { s, from: ks[0], to: ks[ks.length - 1], m, l: ks.reduce((a, k) => a + Math.exp(score(k) - m), 0) };
  });
  const M = Math.max(...parts.map((p) => p.m));
  const merged = parts.reduce((a, p) => a + p.l * Math.exp(p.m - M), 0);
  const all = Array.from({ length: NK }, (_, k) => score(k));
  const trueL = all.reduce((a, x) => a + Math.exp(x - Math.max(...all)), 0);

  const C = 26;
  return (
    <div className="not-prose text-ink">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">KV heads</span>
        {[32, 8].map((h) => (
          <button key={h} type="button" aria-pressed={h === kvh} onClick={() => { setKvh(h); setS(1); }}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs ${h === kvh ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {h === 32 ? '32 (MHA)' : '8 (GQA)'}
          </button>
        ))}
        <span className="eyebrow ml-3 mr-1">splits S</span>
        {SPLITS.map((s) => (
          <button key={s} type="button" aria-pressed={s === S} onClick={() => setS(s)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs ${s === S ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {s}
          </button>
        ))}
      </div>

      <svg viewBox={`0 0 ${SMS * C + 4} 60`} className="w-full" role="img" aria-label={`${blocks} blocks on ${SMS} SMs: ${busySMs} SMs have work.`}>
        {Array.from({ length: SMS }, (_, i) => {
          const n = Math.floor(blocks / SMS) + (i < blocks % SMS ? 1 : 0);
          return (
            <g key={i}>
              <rect x={2 + i * C} y={4} width={C - 4} height={34} rx={3} fill={n ? `color-mix(in srgb, var(--green) ${Math.min(80, 25 + n * 8)}%, transparent)` : 'transparent'}
                stroke={n ? 'var(--green)' : 'var(--rule)'} strokeDasharray={n ? undefined : '3 3'} />
              <text x={2 + i * C + (C - 4) / 2} y={25} fontSize={9} textAnchor="middle" className="fill-ink font-mono">{n || ''}</text>
            </g>
          );
        })}
        <text x={2} y={54} fontSize={9.5} className="fill-ink-faint font-mono">20 SMs · number = blocks assigned · {blocks} blocks = {kvh} KV heads × {S} splits</text>
      </svg>

      <dl className="mt-2 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-3">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">SMs with work</dt><dd className="text-lg" style={{ color: busySMs < SMS ? 'var(--red)' : 'var(--green)' }}>{busySMs} / {SMS}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">blocks per SM (max)</dt><dd className="text-lg">{Math.ceil(blocks / SMS)}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">measured, L = 16384</dt><dd className="text-lg">{meas ? `${meas.toFixed(0)} µs` : 'not measured'}</dd></div>
      </dl>

      <p className="mt-4 mb-1 font-mono text-xs text-ink-soft">merging the splits for one query ({NK} keys, {Se} chunk{Se > 1 ? 's' : ''}{S > 6 ? ', drawn up to 6' : ''})</p>
      <table className="w-full border-collapse text-left font-mono text-xs">
        <thead className="text-ink-faint"><tr><th className="py-1 pr-2 font-normal">chunk</th><th className="pr-2 font-normal">keys</th><th className="pr-2 font-normal">partial max m_s</th><th className="pr-2 font-normal">partial sum l_s</th><th className="font-normal">weight e^(m_s − M)</th></tr></thead>
        <tbody>
          {parts.map((p) => (
            <tr key={p.s}>
              <td className="py-0.5 pr-2">{p.s}</td><td className="pr-2">{p.from}–{p.to}</td><td className="pr-2">{p.m.toFixed(2)}</td>
              <td className="pr-2">{p.l.toFixed(3)}</td><td style={{ color: p.m === M ? 'var(--green)' : 'var(--amber)' }}>{Math.exp(p.m - M).toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 font-mono text-xs">
        M = {M.toFixed(2)} · merged sum Σ l_s e^(m_s − M) = <b>{merged.toFixed(4)}</b> · one pass over all keys: <b style={{ color: 'var(--green)' }}>{trueL.toFixed(4)}</b>
      </p>
      <p className="mt-3 text-sm text-ink-soft">
        At batch 1, one block per KV head gives a GQA model too few blocks to keep every SM reading. Splitting each head's keys into S chunks
        multiplies the blocks by S. Each chunk returns a partial max, sum and unnormalized output; a small second kernel rescales each by
        e<sup>m_s − M</sup> and adds them, the same correction as FlashAttention's online softmax, so the answer is exact.
      </p>
    </div>
  );
}
