import { useState } from 'react';

/** 14.2: cost of one decode step under tensor parallelism. Same first-order model as labs/m14/14.4/tp_vs_replicas.py:
 *  H100 spec values, 70% efficiency, 10 us fixed cost per all-reduce, two all-reduces per layer. */
const MODELS = [
  { id: '8B', params: 8.0e9, layers: 32, d: 4096, kv: 1024 },
  { id: '70B', params: 70.6e9, layers: 80, d: 8192, kv: 1024 },
];
const LINKS = [
  { id: 'NVLink 4', bw: 450e9, alpha: 10e-6 },
  { id: 'PCIe 5 ×16', bw: 63e9, alpha: 15e-6 },
  { id: '400G network', bw: 50e9, alpha: 25e-6 },
];
const MEM = 80e9, BW = 3.35e12 * 0.7, FL = 989e12 * 0.7, CTX = 2000;

export default function TensorParallel() {
  const [m, setM] = useState(MODELS[1]);
  const [link, setLink] = useState(LINKS[0]);
  const [lb, setLb] = useState(4);
  const batch = 2 ** lb;
  const kvTok = 2 * m.layers * m.kv * 2;
  const rows = [1, 2, 4, 8, 16].map((tp) => {
    const cap = (0.9 * MEM * tp - m.params * 2) / kvTok;
    const gpu = Math.max((m.params * 2 + batch * CTX * kvTok) / tp / BW, (2 * m.params * batch) / tp / FL);
    const comm = tp === 1 ? 0 : 2 * m.layers * (link.alpha + (2 * (tp - 1)) / tp * (batch * m.d * 2) / link.bw);
    return { tp, fits: cap >= batch * CTX, gpu: gpu * 1e3, comm: comm * 1e3 };
  });
  const max = Math.max(...rows.filter((r) => r.fits).map((r) => r.gpu + r.comm), 1);
  const base = rows.find((r) => r.fits);
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {MODELS.map((x) => <button key={x.id} type="button" aria-pressed={x === m} className={btn(x === m)} onClick={() => setM(x)}>{x.id} BF16</button>)}
        <span className="mx-1 h-5 border-l border-rule" />
        {LINKS.map((x) => <button key={x.id} type="button" aria-pressed={x === link} className={btn(x === link)} onClick={() => setLink(x)}>{x.id}</button>)}
      </div>
      <label className="mb-4 block"><span className="eyebrow flex justify-between">Batch (each with 2,000 tokens of context) <b className="text-ink">{batch}</b></span>
        <input type="range" min={0} max={9} value={lb} onChange={(e) => setLb(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
      <div className="space-y-2">
        {rows.map((r) => (
          <div key={r.tp} className="grid grid-cols-[3.2rem_1fr_11.5rem] items-center gap-2 font-mono text-xs">
            <span>TP {r.tp}</span>
            {r.fits ? (
              <span className="flex h-5 overflow-hidden rounded-sm bg-paper-3">
                <span style={{ width: `${(r.gpu / max) * 100}%`, background: 'var(--blue)', opacity: 0.75 }} />
                <span style={{ width: `${(r.comm / max) * 100}%`, background: 'var(--red)', opacity: 0.8 }} />
              </span>
            ) : <span className="text-ink-faint">does not fit in {r.tp} × 80 GB</span>}
            <span className="text-right">{r.fits && base ? `${(r.gpu + r.comm).toFixed(1)} ms · ${((base.gpu + base.comm) / (r.gpu + r.comm)).toFixed(1)}× on ${r.tp / base.tp}× GPUs` : ''}</span>
          </div>
        ))}
      </div>
      <p className="mt-3 text-sm text-ink-soft"><span style={{ color: 'var(--blue)' }}>Blue</span>: each GPU's own work, which shrinks as you add GPUs. <span style={{ color: 'var(--red)' }}>Red</span>: two all-reduces per layer, which don't. A model of an H100 server, not a measurement.</p>
    </div>
  );
}
