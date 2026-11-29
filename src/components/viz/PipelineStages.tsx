import { useState } from 'react';

/**
 * 6.9: a toy model of a GEMM main loop over K tiles.
 * Loads share the memory system's bandwidth (one tile per `load` units) and land LAT units later (latency).
 * A tile's MMA starts when its load has landed and the previous MMA is done.
 * With S stages, the load of tile i can start only once tile i - S has been consumed (its slot is free).
 * In the Ampere style, the same warps compute addresses and issue cp.async, which costs `issue` units of their time per tile.
 * In the warp-specialized Hopper style, one producer thread issues TMA, so the consumers pay nothing.
 */
const MODES = [
  { id: 'ampere', label: 'Ampere: cp.async + mma.sync', issueFrac: 0.3 },
  { id: 'hopper', label: 'Hopper: TMA + WGMMA, warp-specialized', issueFrac: 0 },
] as const;

const TILES = 16;
const LAT = 15; // memory latency: a tile lands this long after its bytes have gone through the memory system (1.5 MMAs)

function simulate(stages: number, load: number, mma: number, issue: number) {
  const loadStart: number[] = [], loadEnd: number[] = [], mmaStart: number[] = [], mmaEnd: number[] = [];
  let memFree = 0, tcFree = 0;
  for (let i = 0; i < TILES; i++) {
    const slotFree = i >= stages ? mmaEnd[i - stages] : 0; // slot i % stages frees when tile i - stages is consumed
    loadStart[i] = Math.max(memFree, slotFree);
    memFree = loadStart[i] + load;     // the memory system is busy for `load` (bandwidth)…
    loadEnd[i] = memFree + LAT;        // …and the tile lands `LAT` later (latency)
    mmaStart[i] = Math.max(loadEnd[i], tcFree);
    mmaEnd[i] = mmaStart[i] + mma + issue; // in the Ampere style the same warps also spend `issue` on address math and cp.async
    tcFree = mmaEnd[i];
  }
  const span = mmaEnd[TILES - 1];
  return { loadStart, loadEnd, mmaStart, mmaEnd, span, util: (TILES * mma) / span };
}

export default function PipelineStages() {
  const [mode, setMode] = useState<(typeof MODES)[number]>(MODES[0]);
  const [stages, setStages] = useState(2);
  const [ratio, setRatio] = useState(0.8); // load time / MMA time

  const mma = 10, load = mma * ratio, issue = mma * mode.issueFrac;
  const s = simulate(stages, load, mma, issue);
  const W = 680, x0 = 120, plotW = W - x0 - 10;
  const xs = (t: number) => x0 + (t / s.span) * plotW;
  const lanes = [
    { label: 'memory → smem', y: 30 },
    { label: 'tensor cores', y: 70 },
  ];

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {MODES.map((m) => (
          <button key={m.id} type="button" aria-pressed={m === mode} onClick={() => setMode(m)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${m === mode ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            {m.label}
          </button>
        ))}
      </div>
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        <div>
          <span className="eyebrow mb-1 block">Shared-memory stages</span>
          {[1, 2, 3, 4].map((n) => (
            <button key={n} type="button" aria-pressed={n === stages} onClick={() => setStages(n)}
              className={`mr-1 rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${n === stages ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
              {n}
            </button>
          ))}
        </div>
        <label className="block">
          <span className="eyebrow flex justify-between">Load time ÷ MMA time per tile <b className="text-ink">{ratio.toFixed(2)}</b></span>
          <input type="range" min={0.2} max={1.6} step={0.05} value={ratio} onChange={(e) => setRatio(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} 110`} className="w-full" role="img"
        aria-label={`${mode.label}, ${stages} stages: tensor cores busy ${Math.round(s.util * 100)} percent of the time.`}>
        {lanes.map((l) => (
          <g key={l.label}>
            <text x={0} y={l.y + 15} fontSize={11} className="fill-ink-soft font-mono">{l.label}</text>
            <rect x={x0} y={l.y} width={plotW} height={24} rx={3} fill="none" stroke="var(--rule)" strokeDasharray="3 3" />
          </g>
        ))}
        {Array.from({ length: TILES }, (_, i) => (
          <g key={i}>
            <rect x={xs(s.loadStart[i])} y={31} width={Math.max(1, xs(s.loadEnd[i] - LAT) - xs(s.loadStart[i]) - 1)} height={22} rx={2} fill="var(--amber)" opacity={0.75} />
            <text x={(xs(s.loadStart[i]) + xs(s.loadEnd[i] - LAT)) / 2} y={46} textAnchor="middle" fontSize={9.5} className="fill-ink font-mono">{i}</text>
            {issue > 0 && (
              <rect x={xs(s.mmaEnd[i] - issue)} y={71} width={Math.max(1, xs(s.mmaEnd[i]) - xs(s.mmaEnd[i] - issue) - 1)} height={22} rx={2} fill="url(#issue-hatch)" stroke="var(--red)" strokeWidth={0.6} />
            )}
            <rect x={xs(s.mmaStart[i])} y={71} width={Math.max(1, xs(s.mmaStart[i] + mma) - xs(s.mmaStart[i]) - 1)} height={22} rx={2} fill="var(--blue)" opacity={0.8} />
            <text x={(xs(s.mmaStart[i]) + xs(s.mmaStart[i] + mma)) / 2} y={86} textAnchor="middle" fontSize={9.5} className="fill-paper font-mono">{i}</text>
          </g>
        ))}
        <defs>
          <pattern id="issue-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="5" stroke="var(--red)" strokeWidth="1.2" />
          </pattern>
        </defs>
      </svg>

      <dl className="mt-2 grid grid-cols-3 gap-3 font-mono text-xs">
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">tensor cores busy</dt>
          <dd className="text-lg" style={{ color: s.util > 0.85 ? 'var(--green)' : s.util > 0.65 ? 'var(--amber)' : 'var(--red)' }}>{Math.round(s.util * 100)}%</dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">time for {TILES} tiles</dt>
          <dd className="text-lg">{s.span.toFixed(0)} <span className="text-xs text-ink-faint">(no stalls: {(TILES * Math.max(mma + issue, load)).toFixed(0)})</span></dd>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3">
          <dt className="text-ink-faint">shared memory for A+B</dt>
          <dd className="text-lg">{stages * 32} KB <span className="text-xs text-ink-faint">(A and B tiles 128×64, FP16)</span></dd>
        </div>
      </dl>
      <p className="mt-3 text-sm text-ink-soft">
        Amber: a K-tile of A and B going through the memory system. It lands in shared memory 1.5 MMAs later (latency), then the tensor
        cores work on it (blue). Red hatching: time the compute warps spend
        issuing their own loads instead of issuing MMAs. With one stage nothing overlaps. Each extra stage lets one more load be in flight, which
        hides more of the latency, and warp specialization takes the issue cost off the compute warps.
      </p>
    </div>
  );
}
