import { useState } from 'react';

const NB = 6; // blocks of queries and of keys
const B = 4; // tokens per block
// deterministic scores for (query, key): a few large ones so the running max moves
const score = (q: number, k: number) => {
  const r = Math.sin(q * 12.9898 + k * 78.233) * 43758.5453;
  return +(2.4 * (r - Math.floor(r)) - 1.2 + 0.18 * k + (k % 5 === 3 ? 1.1 : 0)).toFixed(2);
};

type Step = { j: number; s: number[]; mOld: number; mNew: number; alpha: number; lOld: number; lNew: number };

function steps(row: number, upto: number): Step[] {
  const out: Step[] = [];
  let m = -Infinity, l = 0;
  for (let j = 0; j <= upto; j++) {
    const s = Array.from({ length: B }, (_, c) => (j * B + c <= row ? score(row, j * B + c) : -Infinity));
    const mNew = Math.max(m, ...s);
    const alpha = m === -Infinity ? 0 : Math.exp(m - mNew);
    const lNew = l * alpha + s.reduce((a, x) => a + (x === -Infinity ? 0 : Math.exp(x - mNew)), 0);
    out.push({ j, s, mOld: m, mNew, alpha, lOld: l, lNew });
    m = mNew; l = lNew;
  }
  return out;
}

const f = (x: number, d = 3) => (x === -Infinity ? '−∞' : x.toFixed(d));

export default function FlashTiles() {
  const [qi, setQi] = useState(3);
  const [j, setJ] = useState(0);
  const row = qi * B + B - 1; // follow the last row of the query block: it sees every key up to its own
  const all = steps(row, qi);
  const st = all[j];
  const done = j === qi;
  const keys = Array.from({ length: row + 1 }, (_, k) => score(row, k));
  const trueM = Math.max(...keys);
  const trueL = keys.reduce((a, x) => a + Math.exp(x - trueM), 0);

  const C = 34, X0 = 40, Y0 = 26;
  const pick = (i: number) => { setQi(i); setJ(0); };

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="eyebrow mr-1">Query block</span>
        {Array.from({ length: NB }, (_, i) => (
          <button key={i} type="button" aria-pressed={i === qi} onClick={() => pick(i)}
            className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${i === qi ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>
            Q{i}
          </button>
        ))}
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button type="button" onClick={() => setJ(Math.max(0, j - 1))} disabled={j === 0}
          className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs disabled:opacity-40">← prev key block</button>
        <button type="button" onClick={() => setJ(Math.min(qi, j + 1))} disabled={done}
          className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs disabled:opacity-40">next key block →</button>
        <span className="font-mono text-xs text-ink-soft">key block {j} of {qi} · causal: blocks after Q{qi} are never visited</span>
      </div>

      <div className="grid items-start gap-5 md:grid-cols-[auto_1fr]">
        <svg viewBox={`0 0 ${X0 + NB * C + 8} ${Y0 + NB * C + 26}`} className="w-full max-w-[300px]" role="img"
          aria-label={`Query block ${qi} at key block ${j}: the ${B} by ${B} score tile is computed on chip and never written to memory.`}>
          <text x={X0} y={12} fontSize={9.5} className="fill-ink-faint font-mono">key blocks K/V →</text>
          {Array.from({ length: NB }, (_, i) => (
            <text key={i} x={X0 - 8} y={Y0 + i * C + C / 2 + 4} fontSize={10} textAnchor="end" className="fill-ink-soft font-mono">Q{i}</text>
          ))}
          {Array.from({ length: NB }, (_, i) =>
            Array.from({ length: NB }, (_, k) => {
              const causalOk = k <= i;
              const cur = i === qi && k === j;
              const past = i === qi && k < j;
              return (
                <rect key={`${i}-${k}`} x={X0 + k * C + 1} y={Y0 + i * C + 1} width={C - 2} height={C - 2} rx={3}
                  fill={cur ? 'color-mix(in srgb, var(--amber) 55%, transparent)' : past ? 'color-mix(in srgb, var(--blue) 25%, transparent)' : 'transparent'}
                  stroke={cur ? 'var(--amber)' : causalOk ? 'var(--rule)' : 'var(--rule)'}
                  strokeDasharray={causalOk ? undefined : '2 3'} opacity={causalOk ? 1 : 0.5} strokeWidth={cur ? 2 : 1} />
              );
            }),
          )}
          <rect x={X0 - 30} y={Y0 + qi * C} width={X0 + NB * C - 8} height={C} fill="none" stroke="var(--blue)" strokeWidth={1.5} rx={4} />
          <text x={X0} y={Y0 + NB * C + 18} fontSize={9.5} className="fill-ink-faint font-mono">amber: on chip now · blue: done</text>
        </svg>

        <div className="font-mono text-xs">
          <p className="mb-2 text-ink-soft">row {row} (the last row of Q{qi}): its scores against keys {j * B}–{j * B + B - 1}</p>
          <div className="mb-3 flex flex-wrap gap-1.5">
            {st.s.map((x, c) => (
              <span key={c} className={`rounded border px-2 py-1 ${x === -Infinity ? 'border-dashed border-rule text-ink-faint' : x === st.mNew && x > st.mOld ? 'border-amber text-ink' : 'border-rule text-ink'}`}
                style={x === st.mNew && x > st.mOld ? { borderColor: 'var(--amber)' } : undefined}>
                {x === -Infinity ? 'masked' : x.toFixed(2)}
              </span>
            ))}
          </div>
          <table className="w-full border-collapse text-left">
            <thead className="text-ink-faint">
              <tr><th className="py-1 pr-2 font-normal">block</th><th className="pr-2 font-normal">m before → after</th><th className="pr-2 font-normal">α = e^(m_old − m_new)</th><th className="font-normal">l</th></tr>
            </thead>
            <tbody>
              {all.slice(0, j + 1).map((s) => (
                <tr key={s.j} className={s.j === j ? 'text-ink' : 'text-ink-soft'}>
                  <td className="py-1 pr-2">K{s.j}</td>
                  <td className="pr-2">{f(s.mOld, 2)} → {f(s.mNew, 2)}</td>
                  <td className="pr-2" style={{ color: s.j > 0 && s.alpha < 0.999 ? 'var(--amber)' : undefined }}>{s.j === 0 ? '(first block)' : s.alpha.toFixed(3)}</td>
                  <td>{s.lNew.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <dl className="mt-3 grid grid-cols-2 gap-3">
            <div className="rounded-md border border-rule bg-paper p-3">
              <dt className="text-ink-faint">read from HBM for Q{qi} so far</dt>
              <dd className="text-sm">Q{qi} once, K and V blocks 0–{j}</dd>
            </div>
            <div className="rounded-md border border-rule bg-paper p-3">
              <dt className="text-ink-faint">{done ? 'final l vs true softmax sum' : 'written to HBM'}</dt>
              <dd className="text-sm" style={{ color: done ? 'var(--green)' : undefined }}>
                {done ? `${st.lNew.toFixed(4)} = ${trueL.toFixed(4)}` : 'nothing yet: O is written once, at the end'}
              </dd>
            </div>
          </dl>
        </div>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        Each step keeps three things per row: the max m seen so far, the sum l of e<sup>s − m</sup>, and the output accumulated with the same
        weights. When a block raises the max, everything summed so far was weighted against a max that was too small, so it is multiplied by
        α = e<sup>m_old − m_new</sup> (amber). After the last block, l is exactly the softmax denominator, and O = acc / l.
      </p>
    </div>
  );
}
