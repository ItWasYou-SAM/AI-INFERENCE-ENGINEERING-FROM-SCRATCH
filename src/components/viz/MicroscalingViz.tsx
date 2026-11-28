import { useMemo, useState } from 'react';

/** 12.7: 64 values with one outlier, quantized to FP4 (E2M1) with one, two or four scales. */
function fpGrid(expBits: number, manBits: number, bias: number, max: number) {
  const v = new Set<number>([0]);
  for (let e = 0; e < 2 ** expBits; e++)
    for (let m = 0; m < 2 ** manBits; m++) {
      const x = e === 0 ? (m / 2 ** manBits) * 2 ** (1 - bias) : (1 + m / 2 ** manBits) * 2 ** (e - bias);
      if (x <= max) v.add(x);
    }
  return [...v].sort((a, b) => a - b);
}
const E2M1 = fpGrid(2, 1, 1, 6);
const E4M3 = fpGrid(4, 3, 7, 448);
const roundTo = (x: number, g: number[]) => {
  const a = Math.min(Math.abs(x), g[g.length - 1]);
  let best = g[0];
  for (const v of g) if (Math.abs(v - a) < Math.abs(best - a)) best = v;
  return Math.sign(x) * best;
};

// deterministic pseudo-Gaussian data
const BASE = (() => {
  let s = 7;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  return Array.from({ length: 64 }, () => {
    const u = Math.max(rnd(), 1e-9), w = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
  });
})();
const OUT_AT = 21;

const FORMATS = [
  { id: 'tensor', label: 'FP4, one scale', block: 64, bits: 4 },
  { id: 'mx', label: 'MXFP4: E8M0 scale / 32', block: 32, bits: 4.25 },
  { id: 'nv', label: 'NVFP4: E4M3 scale / 16', block: 16, bits: 4.5 },
] as const;

function quantize(x: number[], f: (typeof FORMATS)[number]) {
  const out: number[] = [], scales: number[] = [], clipped: number[] = [];
  const g = Math.max(...x.map(Math.abs)) / (6 * 448);
  for (let b0 = 0; b0 < x.length; b0 += f.block) {
    const blk = x.slice(b0, b0 + f.block);
    const amax = Math.max(...blk.map(Math.abs), 1e-30);
    let s: number;
    if (f.id === 'tensor') s = amax / 6;
    else if (f.id === 'mx') s = 2 ** (Math.floor(Math.log2(amax)) - 2);
    else s = Math.max(roundTo(amax / 6 / g, E4M3), E4M3[1]) * g;
    scales.push(s);
    blk.forEach((v, i) => {
      if (Math.abs(v / s) > 6.0001) clipped.push(b0 + i);
      out.push(roundTo(v / s, E2M1) * s);
    });
  }
  return { out, scales, clipped };
}

export default function MicroscalingViz() {
  const [fmt, setFmt] = useState<(typeof FORMATS)[number]>(FORMATS[1]);
  const [outlier, setOutlier] = useState(20);
  const x = useMemo(() => BASE.map((v, i) => (i === OUT_AT ? Math.sign(v || 1) * outlier : v)), [outlier]);
  const q = quantize(x, fmt);
  const all = FORMATS.map((f) => {
    const r = quantize(x, f);
    let err = 0, sig = 0;
    x.forEach((v, i) => { if (i !== OUT_AT) { err += (v - r.out[i]) ** 2; sig += v * v; } });
    const zeros = x.filter((v, i) => i !== OUT_AT && r.out[i] === 0).length;
    return { f, sqnr: 10 * Math.log10(sig / err), zeros, outQ: r.out[OUT_AT] };
  });

  const W = 680, H = 220, x0 = 8, cw = (W - 2 * x0) / 64, mid = 120;
  const lim = 3.2; // values beyond ±lim are drawn with a break mark
  const y = (v: number) => mid - (Math.max(-lim, Math.min(lim, v)) / lim) * 90;

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {FORMATS.map((f) => (
          <button key={f.id} type="button" aria-pressed={f === fmt} onClick={() => setFmt(f)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${f === fmt ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {f.label}
          </button>
        ))}
      </div>
      <label className="mb-3 block max-w-sm">
        <span className="eyebrow flex justify-between">Outlier at position {OUT_AT} <b className="text-ink">{outlier}× a typical value</b></span>
        <input type="range" min={1} max={60} value={outlier} onChange={(e) => setOutlier(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
      </label>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
        aria-label={`${fmt.label}: ${all.find((a) => a.f === fmt)!.zeros} of 63 ordinary values rounded to zero.`}>
        {Array.from({ length: 64 / fmt.block }, (_, b) => (
          <g key={b}>
            <rect x={x0 + b * fmt.block * cw} y={14} width={fmt.block * cw - 2} height={H - 34} rx={4}
              fill={b % 2 ? 'var(--paper-2, transparent)' : 'transparent'} stroke="var(--rule)" strokeDasharray="3 3" />
            <text x={x0 + b * fmt.block * cw + 4} y={10} fontSize={9.5} className="fill-ink-faint font-mono">
              scale {q.scales[b] < 0.01 ? q.scales[b].toExponential(1) : q.scales[b].toPrecision(3)}
              {fmt.id === 'mx' ? ` = 2^${Math.round(Math.log2(q.scales[b]))}` : ''}
            </text>
          </g>
        ))}
        <line x1={x0} x2={W - x0} y1={mid} y2={mid} stroke="var(--rule)" />
        {x.map((v, i) => {
          const cx = x0 + (i + 0.5) * cw;
          const zero = q.out[i] === 0 && v !== 0;
          return (
            <g key={i}>
              <line x1={cx} x2={cx} y1={mid} y2={y(v)} stroke="var(--ink-faint)" strokeWidth={2} opacity={0.5} />
              {Math.abs(v) > lim && <text x={cx} y={y(v) - 3} textAnchor="middle" fontSize={9} className="fill-ink-soft font-mono">{v.toFixed(0)}</text>}
              <circle cx={cx} cy={y(q.out[i])} r={2.8}
                fill={q.clipped.includes(i) ? 'var(--amber)' : zero ? 'var(--red)' : 'var(--blue)'} />
            </g>
          );
        })}
      </svg>

      <dl className="mt-1 grid grid-cols-3 gap-3 font-mono text-xs">
        {all.map((a) => (
          <div key={a.f.id} className={`rounded-md border p-3 ${a.f === fmt ? 'border-ink' : 'border-rule'} bg-paper`}>
            <dt className="text-ink-faint">{a.f.label} · {a.f.bits} bits</dt>
            <dd className="text-lg">{a.sqnr.toFixed(1)} dB <span className="text-xs text-ink-faint">on the other 63</span></dd>
            <dd className="text-ink-soft">{a.zeros} of 63 → 0 · outlier {x[OUT_AT].toFixed(0)} → {a.outQ.toFixed(1)}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Grey stems: the true values. Dots: after quantizing to FP4 (E2M1 has only 0, 0.5, 1, 1.5, 2, 3, 4 and 6). Red dots are values
        rounded to zero, and amber dots are values clipped at 6× the scale. One scale for all 64 values must stretch to cover the outlier, so
        everything else collapses. Smaller blocks confine the damage to the outlier's own block.
      </p>
    </div>
  );
}
