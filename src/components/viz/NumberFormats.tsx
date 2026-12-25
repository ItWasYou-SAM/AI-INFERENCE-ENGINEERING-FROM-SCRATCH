import { useMemo, useState } from 'react';

/** 12.1: what a number becomes in each format. Bit layout, the stored value, the error, and how dense the grid is. */
type Fmt = { id: string; label: string; e: number; m: number; bias: number; max: number; int?: number; inf?: boolean };
const FORMATS: Fmt[] = [
  { id: 'fp32', label: 'FP32', e: 8, m: 23, bias: 127, max: 3.4028235e38, inf: true },
  { id: 'bf16', label: 'BF16', e: 8, m: 7, bias: 127, max: 3.3895314e38, inf: true },
  { id: 'fp16', label: 'FP16', e: 5, m: 10, bias: 15, max: 65504, inf: true },
  { id: 'e5m2', label: 'FP8 E5M2', e: 5, m: 2, bias: 15, max: 57344, inf: true },
  { id: 'e4m3', label: 'FP8 E4M3', e: 4, m: 3, bias: 7, max: 448 },
  { id: 'e2m1', label: 'FP4 E2M1', e: 2, m: 1, bias: 1, max: 6 },
  { id: 'int8', label: 'INT8', e: 0, m: 7, bias: 0, max: 127, int: 8 },
  { id: 'int4', label: 'INT4', e: 0, m: 3, bias: 0, max: 7, int: 4 },
];

/** Round |x| to the format: round to nearest, ties to even. Formats with infinities overflow to inf past max + half a step;
 *  E4M3fn, E2M1 and integers have none, so quantizers clamp them to max first (saturate). */
function encode(x: number, f: Fmt) {
  const s = x < 0 ? 1 : 0;
  let a = Math.abs(x);
  if (f.int) {
    const q = Math.min(Math.round(a), f.max);
    return { v: (s ? -1 : 1) * q, sign: s, exp: 0, man: q, sat: a > f.max + 0.5, sub: false };
  }
  if (f.inf && a >= f.max + 2 ** (Math.floor(Math.log2(f.max)) - f.m - 1))
    return { v: (s ? -1 : 1) * Infinity, sign: s, exp: 2 ** f.e - 1, man: 0, sat: true, sub: false };
  if (!f.inf && a >= f.max) return { v: (s ? -1 : 1) * f.max, sign: s, exp: 2 ** f.e - 1, man: 2 ** f.m - 1, sat: a > f.max, sub: false };
  const emin = 1 - f.bias;
  let e = a > 0 ? Math.max(Math.floor(Math.log2(a)), emin) : emin;
  const step = 2 ** (e - f.m);
  let q = Math.round(a / step);
  if (Math.abs(a / step - Math.floor(a / step) - 0.5) < 1e-12) q = Math.floor(a / step) % 2 === 0 ? Math.floor(a / step) : Math.ceil(a / step);
  let v = q * step;
  if (v >= 2 ** (e + 1)) e += 1;                          // rounding carried into the next binade
  v = Math.min(v, f.max);
  const sub = v < 2 ** emin;
  const expField = sub ? 0 : e + f.bias;
  const manField = sub ? Math.round(v / 2 ** (emin - f.m)) : Math.round((v / 2 ** e - 1) * 2 ** f.m);
  return { v: (s ? -1 : 1) * v, sign: s, exp: expField, man: manField, sat: false, sub };
}

const bits = (n: number, w: number) => (w ? n.toString(2).padStart(w, '0').slice(-w) : '');

export default function NumberFormats() {
  const [fmt, setFmt] = useState(FORMATS[4]);
  const [logx, setLogx] = useState(Math.log10(3.14159));
  const [neg, setNeg] = useState(false);
  const x = (neg ? -1 : 1) * 10 ** logx;
  const r = useMemo(() => encode(x, fmt), [x, fmt]);
  const rel = x === 0 ? 0 : Math.abs(r.v - x) / Math.abs(x);
  const nbits = fmt.int ?? 1 + fmt.e + fmt.m;
  const all = FORMATS.map((f) => ({ f, r: encode(x, f) }));

  // the representable positive values around x, on a log axis from x/4 to x*4 (floats) or 0..max (ints)
  const ticks = useMemo(() => {
    const out: number[] = [];
    if (fmt.int) { for (let i = 0; i <= fmt.max; i++) out.push(i); return out; }
    if (fmt.m > 10) return out;
    const lo = Math.abs(x) / 4, hi = Math.abs(x) * 4;
    for (let e = 1 - fmt.bias; e <= Math.log2(fmt.max) + 1; e++)
      for (let m = 0; m < 2 ** fmt.m; m++) {
        const v = (1 + m / 2 ** fmt.m) * 2 ** e;
        if (v >= lo && v <= hi && v <= fmt.max) out.push(v);
        if (out.length > 400) return out;
      }
    return out;
  }, [fmt, x]);

  const W = 680, x0 = 20, x1 = W - 20;
  const px = (v: number) => fmt.int
    ? x0 + (v / (fmt.max + 0.5)) * (x1 - x0)
    : x0 + ((Math.log2(v) - Math.log2(Math.abs(x) / 4)) / 4) * (x1 - x0);
  const fmtNum = (v: number) => (!isFinite(v) ? (v > 0 ? 'inf' : '−inf') : v === 0 ? '0' : Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3 ? v.toExponential(4) : v.toPrecision(6).replace(/\.?0+$/, ''));

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap gap-2">
        {FORMATS.map((f) => (
          <button key={f.id} type="button" aria-pressed={f === fmt} onClick={() => setFmt(f)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${f === fmt ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {f.label}
          </button>
        ))}
      </div>
      <label className="mb-3 block">
        <span className="eyebrow flex justify-between">Value to store <b className="font-mono text-ink">{fmtNum(x)}</b></span>
        <input type="range" min={-7} max={5} step={0.005} value={logx} onChange={(e) => setLogx(+e.target.value)}
          className="mt-1 w-full accent-[var(--blue)]" aria-label="Value to store, log scale" />
        <span className="flex justify-between font-mono text-[10px] text-ink-faint"><span>1e-7</span><span>1</span><span>1e5</span></span>
      </label>
      <label className="mb-4 inline-flex items-center gap-2 text-sm text-ink-soft">
        <input type="checkbox" checked={neg} onChange={(e) => setNeg(e.target.checked)} /> negative
      </label>

      <div className="mb-2 flex flex-wrap items-end gap-px font-mono text-xs" aria-label={`${fmt.label} bit pattern`}>
        {fmt.int ? (
          bits(((r.v % 2 ** fmt.int) + 2 ** fmt.int) % 2 ** fmt.int, fmt.int).split('').map((b, i) => (
            <span key={i} className={`grid h-7 w-6 place-items-center rounded-sm ${i === 0 ? 'bg-[var(--red)]/20' : 'bg-[var(--blue)]/20'}`}>{b}</span>
          ))
        ) : (
          <>
            <span className="grid h-7 w-6 place-items-center rounded-sm bg-[var(--red)]/20">{r.sign}</span>
            {bits(r.exp, fmt.e).split('').map((b, i) => <span key={'e' + i} className="grid h-7 w-6 place-items-center rounded-sm bg-[var(--amber)]/25">{b}</span>)}
            {bits(r.man, fmt.m).split('').map((b, i) => <span key={'m' + i} className="grid h-7 w-6 place-items-center rounded-sm bg-[var(--blue)]/20">{b}</span>)}
          </>
        )}
      </div>
      <p className="mb-3 font-mono text-[11px] text-ink-faint">
        {fmt.int ? <><span className="text-[var(--red)]">sign</span> + two's complement integer, {nbits} bits: a scale must map the data onto −{fmt.max}…{fmt.max}</>
          : <><span className="text-[var(--red)]">sign</span> · <span className="text-[var(--amber)]">{fmt.e} exponent bits</span> (range) · <span className="text-[var(--blue)]">{fmt.m} mantissa bits</span> (precision) = {nbits} bits{r.sub ? ' · subnormal' : ''}</>}
      </p>

      {ticks.length > 0 && (
        <svg viewBox={`0 0 ${W} 54`} className="w-full" role="img" aria-label={`Representable ${fmt.label} values near ${fmtNum(x)}`}>
          <line x1={x0} x2={x1} y1={30} y2={30} stroke="var(--rule)" />
          {ticks.map((v) => <line key={v} x1={px(v)} x2={px(v)} y1={22} y2={38} stroke="var(--ink-faint)" strokeWidth={1} />)}
          {!fmt.int || Math.abs(x) <= fmt.max + 0.5 ? (
            <>
              <circle cx={px(Math.abs(x))} cy={30} r={4} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
              {isFinite(r.v) && <circle cx={px(Math.max(Math.abs(r.v), 1e-30))} cy={30} r={3} fill="var(--blue)" />}
            </>
          ) : null}
          <text x={x0} y={52} fontSize={10} className="fill-ink-faint font-mono">{fmt.int ? '0' : fmtNum(Math.abs(x) / 4)}</text>
          <text x={x1} y={52} fontSize={10} textAnchor="end" className="fill-ink-faint font-mono">{fmt.int ? fmt.max : fmtNum(Math.abs(x) * 4)}</text>
          <text x={W / 2} y={12} fontSize={10} textAnchor="middle" className="fill-ink-faint font-mono">
            {fmt.int ? 'every value the integer can hold (no scale applied)' : 'every representable value from x/4 to 4x (log axis)'}
          </text>
        </svg>
      )}

      <dl className="mt-2 grid grid-cols-2 gap-x-6 gap-y-1 font-mono text-xs sm:grid-cols-4">
        <div><dt className="text-ink-faint">stored</dt><dd className="text-base">{fmtNum(r.v)}</dd></div>
        <div><dt className="text-ink-faint">relative error</dt><dd className="text-base">{isFinite(rel) ? `${(rel * 100).toPrecision(2)}%` : '∞'}</dd></div>
        <div><dt className="text-ink-faint">largest value</dt><dd className="text-base">{fmtNum(fmt.max)}</dd></div>
        <div><dt className="text-ink-faint">status</dt><dd className="text-base">{r.sat ? (fmt.inf ? 'overflow → inf' : 'saturated at max') : r.v === 0 && x !== 0 ? 'underflow → 0' : r.sub ? 'subnormal' : 'ok'}</dd></div>
      </dl>

      <table className="mt-4 w-full font-mono text-xs">
        <thead><tr className="text-left text-ink-faint"><th className="font-normal">format</th><th className="font-normal">stores {fmtNum(x)} as</th><th className="font-normal">error</th></tr></thead>
        <tbody>
          {all.map(({ f, r: q }) => (
            <tr key={f.id} className={f === fmt ? 'text-ink' : 'text-ink-soft'}>
              <td>{f.label}</td><td>{fmtNum(q.v)}</td>
              <td>{!isFinite(q.v) ? '∞' : x === 0 ? '0' : `${((Math.abs(q.v - x) / Math.abs(x)) * 100).toPrecision(2)}%`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-sm text-ink-soft">
        Floats spend their bits on two things: exponent bits set the range, mantissa bits set the precision. Integers have no exponent, so
        they cover only a short fixed range until a scale stretches it. Try 70000 in FP16 versus BF16, a small value like 0.001 in FP8 E4M3,
        or anything above 7 in INT4.
      </p>
    </div>
  );
}
