import { useState } from 'react';

const B = 4; // tokens per block
const POOL = 24; // physical blocks
const MAXB = 6; // max_model_len = 24 tokens -> 6 blocks if reserved up front
const COLORS = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--violet)', 'var(--red)', 'var(--teal)'];

type Req = { id: number; len: number; table: number[]; done: boolean };
type State = { reqs: Req[]; free: number[]; next: number };

// the free list hands blocks out in a scrambled order, as a real one does after a while
const INIT_FREE = [5, 17, 2, 11, 20, 8, 14, 0, 23, 9, 3, 16, 12, 6, 21, 1, 18, 10, 4, 15, 22, 7, 13, 19];

function admit(st: State, prompt: number): State {
  const need = Math.ceil(prompt / B);
  if (st.free.length < need) return st;
  const table = st.free.slice(0, need);
  return { reqs: [...st.reqs, { id: st.next, len: prompt, table, done: false }], free: st.free.slice(need), next: st.next + 1 };
}

function step(st: State): State {
  let free = st.free.slice();
  const reqs = st.reqs.map((r) => {
    if (r.done || r.len >= MAXB * B) return r;
    if (r.len % B === 0) {                     // last block full: need a new one
      if (!free.length) return r;              // pool exhausted: a real scheduler would preempt
      const blk = free[0];
      free = free.slice(1);
      return { ...r, len: r.len + 1, table: [...r.table, blk] };
    }
    return { ...r, len: r.len + 1 };
  });
  return { ...st, reqs, free };
}

function finish(st: State, id: number): State {
  const r = st.reqs.find((x) => x.id === id);
  if (!r) return st;
  return { ...st, reqs: st.reqs.filter((x) => x.id !== id), free: [...st.free, ...r.table] };
}

const start = (): State => [7, 3, 10].reduce((s, p) => admit(s, p), { reqs: [], free: INIT_FREE, next: 0 } as State);

export default function PagedBlocks() {
  const [st, setSt] = useState<State>(start);
  const owner = new Map<number, { r: Req; idx: number }>();
  st.reqs.forEach((r) => r.table.forEach((b, idx) => owner.set(b, { r, idx })));
  const live = st.reqs.reduce((a, r) => a + r.len, 0);
  const alloc = st.reqs.reduce((a, r) => a + r.table.length * B, 0);
  const reserved = st.reqs.length * MAXB * B;
  const prompts = [5, 9, 2, 6, 11];

  const C = 52, H = 40, cols = 8;
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button type="button" onClick={() => setSt(step(st))} className="rounded-md border border-ink bg-ink px-2.5 py-1 font-mono text-xs text-paper">decode step: +1 token each →</button>
        <button type="button" onClick={() => setSt(admit(st, prompts[st.next % prompts.length]))} disabled={st.free.length < 3}
          className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs disabled:opacity-40">+ new request</button>
        {st.reqs.map((r) => (
          <button key={r.id} type="button" onClick={() => setSt(finish(st, r.id))}
            className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs" style={{ color: COLORS[r.id % COLORS.length] }}>finish R{r.id}</button>
        ))}
        <button type="button" onClick={() => setSt(start())} className="rounded-md border border-rule px-2.5 py-1 font-mono text-xs text-ink-soft">reset</button>
      </div>

      <div className="grid items-start gap-5 md:grid-cols-[auto_1fr]">
        <svg viewBox={`0 0 ${cols * C + 4} ${(POOL / cols) * H + 22}`} className="w-full max-w-[430px]" role="img"
          aria-label={`Physical KV pool of ${POOL} blocks of ${B} tokens; ${POOL - st.free.length} in use.`}>
          <text x={2} y={11} fontSize={9.5} className="fill-ink-faint font-mono">physical KV pool: {POOL} blocks × {B} token slots</text>
          {Array.from({ length: POOL }, (_, b) => {
            const o = owner.get(b), x = 2 + (b % cols) * C, y = 18 + Math.floor(b / cols) * H;
            const col = o ? COLORS[o.r.id % COLORS.length] : 'var(--rule)';
            const filled = o ? Math.min(B, o.r.len - o.idx * B) : 0;
            return (
              <g key={b}>
                <rect x={x} y={y} width={C - 4} height={H - 6} rx={4} fill="transparent" stroke={col} strokeWidth={o ? 1.5 : 1} strokeDasharray={o ? undefined : '3 3'} />
                {Array.from({ length: B }, (_, t) => (
                  <rect key={t} x={x + 4 + t * ((C - 12) / B)} y={y + 16} width={(C - 12) / B - 2} height={H - 26} rx={1.5}
                    fill={t < filled ? col : 'transparent'} stroke={o ? col : 'transparent'} strokeWidth={0.6} opacity={t < filled ? 0.75 : 0.5} />
                ))}
                <text x={x + 4} y={y + 11} fontSize={8.5} className="fill-ink-faint font-mono">{b}{o ? ` · R${o.r.id}[${o.idx}]` : ''}</text>
              </g>
            );
          })}
        </svg>
        <div className="font-mono text-xs">
          <p className="mb-2 text-ink-soft">block tables (logical block → physical block)</p>
          {st.reqs.length === 0 && <p className="text-ink-faint">no requests</p>}
          {st.reqs.map((r) => (
            <p key={r.id} className="mb-1.5" style={{ color: COLORS[r.id % COLORS.length] }}>
              R{r.id} · {r.len} tok · [{r.table.join(', ')}]{r.len >= MAXB * B ? ' · at max length' : ''}
            </p>
          ))}
          <dl className="mt-3 grid grid-cols-2 gap-3">
            <div className="rounded-md border border-rule bg-paper p-3">
              <dt className="text-ink-faint">paged: slots holding tokens</dt>
              <dd className="text-lg">{live} / {alloc}</dd>
              <dd className="text-[0.65rem] text-ink-faint">only the last block of each request has empty slots</dd>
            </div>
            <div className="rounded-md border border-rule bg-paper p-3">
              <dt className="text-ink-faint">reserve max ({MAXB * B} tok each)</dt>
              <dd className="text-lg" style={{ color: reserved > POOL * B ? 'var(--red)' : undefined }}>{live} / {reserved}</dd>
              <dd className="text-[0.65rem] text-ink-faint">{reserved > POOL * B ? `needs ${reserved / B} blocks: does not fit in ${POOL}` : `${POOL * B - reserved} slots left for new requests`}</dd>
            </div>
          </dl>
        </div>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        A request's tokens live in fixed-size blocks anywhere in the pool. Its block table says which physical block holds logical block 0, 1,
        2…, and attention reads keys and values through it. A new block is taken only when the last one fills, and finishing a request
        returns its blocks to the free list at once. Reserving each request's maximum length up front would hold most of those slots empty.
      </p>
    </div>
  );
}
