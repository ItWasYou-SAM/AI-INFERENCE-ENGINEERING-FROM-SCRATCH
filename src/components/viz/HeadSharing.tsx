import { useState } from 'react';

type Scheme = {
  id: string;
  label: string;
  kv: number; // KV heads drawn for 8 query heads (0 = a shared latent)
  model: string;
  layers: number;
  valuesPerLayer: number; // cached values per token per layer
  formula: string;
  note: string;
};

const SCHEMES: Scheme[] = [
  { id: 'mha', label: 'MHA', kv: 8, model: 'Llama 2 7B', layers: 32, valuesPerLayer: 2 * 32 * 128, formula: '2 × 32 layers × 32 KV heads × 128',
    note: 'Every query head has its own key and value head. The most expressive, and the biggest cache.' },
  { id: 'gqa', label: 'GQA', kv: 2, model: 'Mistral 7B · Llama 3', layers: 32, valuesPerLayer: 2 * 8 * 128, formula: '2 × 32 layers × 8 KV heads × 128',
    note: 'Groups of query heads share one key and value head: 32 query heads, 8 KV heads. 4× smaller than MHA at almost no quality cost; most open models since 2023 use it.' },
  { id: 'mqa', label: 'MQA', kv: 1, model: 'Falcon 7B', layers: 32, valuesPerLayer: 2 * 1 * 64, formula: '2 × 32 layers × 1 KV head × 64',
    note: 'All query heads share a single key and value head. The smallest cache, but the extreme sharing costs quality, so GQA mostly replaced it.' },
  { id: 'mla', label: 'MLA', kv: 0, model: 'DeepSeek-V3', layers: 61, valuesPerLayer: 512 + 64, formula: '61 layers × (512 latent + 64 RoPE)',
    note: 'Keys and values for all 128 heads are compressed into one 512-value latent per token, plus a 64-value RoPE key. Heads are rebuilt from the latent by learned up-projections, which can be folded into the query and output projections at decode time.' },
];

const CONTEXTS = [4096, 32768, 131072];
const fmtBytes = (b: number) => (b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GiB` : b >= 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MiB` : `${(b / 1024).toFixed(1)} KiB`);

export default function HeadSharing() {
  const [s, setS] = useState(SCHEMES[1]);
  const [ci, setCi] = useState(1);
  const perTok = s.valuesPerLayer * s.layers * 2; // FP16/BF16
  const W = 560, QY = 30, KY = 150, n = 8;
  const qx = (i: number) => 40 + i * ((W - 80) / (n - 1));
  const kvCount = s.kv || 1;
  const kx = (i: number) => (s.kv === 0 ? W / 2 : kvCount === 1 ? W / 2 : 40 + i * ((W - 80) / (kvCount - 1)));
  const group = s.kv ? n / s.kv : n;

  return (
    <div className="not-prose text-ink">
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Attention variant</span>
        {SCHEMES.map((v) => (
          <button key={v.id} type="button" aria-pressed={v === s} onClick={() => setS(v)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${v === s ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {v.label}
          </button>
        ))}
      </div>

      <svg viewBox={`0 0 ${W} 200`} className="w-full" role="img"
        aria-label={`${s.label}: 8 query heads read ${s.kv === 0 ? 'one shared latent' : `${s.kv} key-value heads`}.`}>
        <text x={8} y={QY + 4} fontSize={10} className="fill-ink-faint font-mono">Q</text>
        <text x={8} y={KY + 4} fontSize={10} className="fill-ink-faint font-mono">KV</text>
        {Array.from({ length: n }, (_, i) => {
          const k = s.kv ? Math.floor(i / group) : 0;
          return <line key={`l${i}`} x1={qx(i)} y1={QY + 12} x2={kx(k)} y2={KY - 14} stroke="var(--ink-faint)" strokeWidth={1} opacity={0.7} />;
        })}
        {Array.from({ length: n }, (_, i) => (
          <g key={`q${i}`}>
            <rect x={qx(i) - 18} y={QY - 12} width={36} height={24} rx={4} fill="color-mix(in srgb, var(--blue) 25%, transparent)" stroke="var(--blue)" />
            <text x={qx(i)} y={QY + 4} fontSize={10} textAnchor="middle" className="fill-ink font-mono">q{i}</text>
          </g>
        ))}
        {s.kv === 0 ? (
          <g>
            <rect x={W / 2 - 110} y={KY - 14} width={220} height={28} rx={5} fill="color-mix(in srgb, var(--violet) 25%, transparent)" stroke="var(--violet)" />
            <text x={W / 2} y={KY + 4} fontSize={10.5} textAnchor="middle" className="fill-ink font-mono">latent c (512) + k_rope (64)</text>
            <text x={W / 2} y={KY + 32} fontSize={9.5} textAnchor="middle" className="fill-ink-faint font-mono">each head's K and V = learned up-projections of c</text>
          </g>
        ) : (
          Array.from({ length: s.kv }, (_, k) => (
            <g key={`k${k}`}>
              <rect x={kx(k) - 22} y={KY - 14} width={44} height={28} rx={4} fill="color-mix(in srgb, var(--amber) 30%, transparent)" stroke="var(--amber)" />
              <text x={kx(k)} y={KY + 4} fontSize={10} textAnchor="middle" className="fill-ink font-mono">kv{k}</text>
            </g>
          ))
        )}
        {s.kv > 0 && s.kv < n && (
          <text x={W / 2} y={KY + 32} fontSize={9.5} textAnchor="middle" className="fill-ink-faint font-mono">
            {group} query heads share each KV head (drawn for 8 query heads)
          </text>
        )}
      </svg>

      <label className="mt-2 block max-w-md">
        <span className="eyebrow flex justify-between">Context per user <b className="text-ink">{CONTEXTS[ci].toLocaleString()} tokens</b></span>
        <input type="range" min={0} max={CONTEXTS.length - 1} value={ci} onChange={(e) => setCi(+e.target.value)} className="mt-2 w-full accent-[var(--blue)]" />
      </label>

      <dl className="mt-3 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-3">
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">model</dt><dd className="text-sm">{s.model}</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">KV per token (16-bit)</dt><dd className="text-lg">{fmtBytes(perTok)}</dd><dd className="text-[0.65rem] text-ink-faint">{s.formula} × 2 B</dd></div>
        <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">per user at this context</dt><dd className="text-lg">{fmtBytes(perTok * CONTEXTS[ci])}</dd></div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">{s.note}</p>
    </div>
  );
}
