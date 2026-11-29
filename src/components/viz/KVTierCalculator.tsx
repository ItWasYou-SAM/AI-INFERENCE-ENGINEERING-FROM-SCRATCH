import { useState } from 'react';

/**
 * 9.8: restore a cached prefix from each memory tier, or recompute it.
 * Load time = KV bytes / link bandwidth + a fixed latency.
 * Recompute time = prefill FLOPs / (peak × MFU), with the quadratic attention term included.
 */
const MODELS = [
  // kvPerToken in bytes (BF16 KV), linear = 2 × active params, attn = n_layers × (d_qk + d_v) so attention FLOPs ≈ attn × L²
  { name: 'Llama 3.2 1B', kv: 2 * 16 * 8 * 64 * 2, linear: 2 * 1.24e9, attn: 16 * (2048 + 2048) },
  { name: 'Llama 3.1 8B', kv: 2 * 32 * 8 * 128 * 2, linear: 2 * 8.03e9, attn: 32 * (4096 + 4096) },
  { name: 'Llama 3.1 70B', kv: 2 * 80 * 8 * 128 * 2, linear: 2 * 70.6e9, attn: 80 * (8192 + 8192) },
  { name: 'DeepSeek-V3 (MLA)', kv: 61 * (512 + 64) * 2, linear: 2 * 37e9, attn: 61 * (128 * 192 + 128 * 128) },
] as const;

const TIERS = [
  { name: 'CPU DRAM over PCIe 5', bw: 50e9, lat: 20e-6, note: '≈ what vLLM measured one way' },
  { name: 'RDMA NIC, 400 Gb/s', bw: 45e9, lat: 50e-6, note: 'another node’s memory' },
  { name: 'Local NVMe SSD', bw: 7e9, lat: 100e-6, note: 'one PCIe 4 drive' },
] as const;

const PEAK = 989e12; // H100 SXM dense BF16
const LENS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];

const ms = (v: number) => (v >= 10 || Math.abs(v - Math.round(v)) < 1e-9 ? v.toFixed(0) : v.toFixed(1));
const fmt = (s: number) => (s >= 1 ? `${s.toFixed(2)} s` : s >= 1e-3 ? `${ms(s * 1e3)} ms` : `${(s * 1e6).toFixed(0)} µs`);
const fmtB = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(0)} MB`);

export default function KVTierCalculator() {
  const [model, setModel] = useState<(typeof MODELS)[number]>(MODELS[1]);
  const [li, setLi] = useState(4);
  const [mfu, setMfu] = useState(0.5);
  const L = LENS[li];

  const bytes = model.kv * L;
  const recompute = (model.linear * L + model.attn * L * L) / (PEAK * mfu);
  const rows = [
    ...TIERS.map((t) => ({ name: t.name, note: t.note, t: bytes / t.bw + t.lat, kind: 'load' as const })),
    { name: 'Recompute the prefill', note: `one H100 at ${Math.round(mfu * 100)}% of peak`, t: recompute, kind: 'compute' as const },
  ];
  // log-scale bars from 10 µs to the max
  const tmin = 1e-5;
  const tmax = Math.max(...rows.map((r) => r.t)) * 1.5;
  const x = (t: number) => (Math.log10(Math.max(t, tmin)) - Math.log10(tmin)) / (Math.log10(tmax) - Math.log10(tmin));

  const W = 680, x0 = 190, bw = W - x0 - 80, rowH = 34;
  const best = Math.min(...rows.filter((r) => r.kind === 'load').map((r) => r.t));

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Model</span>
        {MODELS.map((m) => (
          <button key={m.name} type="button" aria-pressed={m === model} onClick={() => setModel(m)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${m === model ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {m.name}
          </button>
        ))}
      </div>
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        <label className="block">
          <span className="eyebrow flex justify-between">Cached prefix <b className="text-ink">{L.toLocaleString()} tokens</b></span>
          <input type="range" min={0} max={LENS.length - 1} value={li} onChange={(e) => setLi(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
        <label className="block">
          <span className="eyebrow flex justify-between">Prefill efficiency (MFU) <b className="text-ink">{Math.round(mfu * 100)}%</b></span>
          <input type="range" min={0.2} max={0.8} step={0.05} value={mfu} onChange={(e) => setMfu(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${rows.length * rowH + 30}`} className="w-full" role="img"
        aria-label={`Restoring ${L} tokens of ${model.name}: ${rows.map((r) => `${r.name} ${fmt(r.t)}`).join(', ')}.`}>
        {[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10].filter((t) => t <= tmax).map((t) => (
          <g key={t}>
            <line x1={x0 + x(t) * bw} x2={x0 + x(t) * bw} y1={4} y2={rows.length * rowH + 6} stroke="var(--rule)" strokeDasharray="2 3" />
            <text x={x0 + x(t) * bw} y={rows.length * rowH + 22} textAnchor="middle" fontSize={10} className="fill-ink-faint font-mono">{fmt(t)}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = 8 + i * rowH;
          const color = r.kind === 'compute' ? 'var(--red)' : r.t < recompute ? 'var(--blue)' : 'var(--amber)';
          return (
            <g key={r.name}>
              <text x={0} y={y + 12} fontSize={11.5} className="fill-ink font-mono">{r.name}</text>
              <text x={0} y={y + 25} fontSize={9.5} className="fill-ink-faint font-mono">{r.note}</text>
              <rect x={x0} y={y + 2} width={Math.max(2, x(r.t) * bw)} height={rowH - 12} rx={3} fill={color} opacity={0.8} />
              <text x={x0 + Math.max(2, x(r.t) * bw) + 6} y={y + 17} fontSize={11} className="fill-ink-soft font-mono">{fmt(r.t)}</text>
            </g>
          );
        })}
      </svg>

      <dl className="mt-2 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">KV per token</dt>
          <dd className="text-lg">{(model.kv / 1024).toFixed(0)} KiB</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">KV for the prefix</dt>
          <dd className="text-lg">{fmtB(bytes)}</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">attention share of prefill</dt>
          <dd className="text-lg">{Math.round((100 * model.attn * L) / (model.linear + model.attn * L))}%</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">best load vs recompute</dt>
          <dd className="text-lg" style={{ color: recompute / best > 3 ? 'var(--green)' : 'var(--amber)' }}>{(recompute / best).toFixed(1)}× faster</dd>
        </div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Bars use a log scale. Loading costs bytes ÷ bandwidth, so it grows linearly with the prefix. Recomputing grows faster than linearly,
        because attention over the prefix is quadratic. The longer the prefix, the more the slower tiers are worth having.
      </p>
    </div>
  );
}
