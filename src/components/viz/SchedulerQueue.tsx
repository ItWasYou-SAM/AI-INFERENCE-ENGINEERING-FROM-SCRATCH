import { useState } from 'react';

/* A toy vLLM-style scheduler: a 20-block KV pool of 4-token blocks, FCFS admission, and preemption of the newest
   running request when a decode needs a block and none is free. Illustrative, not measured. */
const B = 4;
const POOL = 20;
const MAX_RUN = 4;
const COLORS = ['var(--blue)', 'var(--amber)', 'var(--green)', 'var(--violet)', 'var(--red)', 'var(--teal)'];

type Req = { id: number; prompt: number; out: number; gen: number; blocks: number; computed: number; swapped: number; preempted: number };
type St = { waiting: Req[]; running: Req[]; done: number[]; next: number; step: number; log: string[]; mode: 'recompute' | 'swap'; redone: number; swappedTok: number };

const need = (r: Req) => Math.ceil((r.prompt + r.gen + 1) / B);
const used = (s: St) => s.running.reduce((a, r) => a + r.blocks, 0);

function mk(id: number, prompt: number, out: number): Req {
  return { id, prompt, out, gen: 0, blocks: 0, computed: 0, swapped: 0, preempted: 0 };
}

function start(mode: St['mode']): St {
  // chosen so that a long request blocks the head of the queue, and the running requests outgrow the pool twice
  const reqs = [mk(0, 10, 16), mk(1, 7, 18), mk(2, 12, 6), mk(3, 5, 20), mk(4, 24, 6), mk(5, 6, 5)];
  return { waiting: reqs, running: [], done: [], next: 6, step: 0, log: ['6 requests waiting'], mode, redone: 0, swappedTok: 0 };
}

function step(s0: St): St {
  const s: St = { ...s0, waiting: s0.waiting.map((r) => ({ ...r })), running: s0.running.map((r) => ({ ...r })), log: [], done: [...s0.done] };
  const log: string[] = [];
  // 1. every running request needs room for one more token; preempt the newest while the pool is short
  for (let i = 0; i < s.running.length; i++) {
    const r = s.running[i];
    while (need(r) > r.blocks && used(s) + (need(r) - r.blocks) > POOL) {
      const v = s.running.pop()!;
      v.preempted++;
      if (s.mode === 'recompute') {
        s.redone += v.prompt + v.gen;
        log.push(`R${v.id} preempted: ${v.blocks} blocks freed, its ${v.prompt + v.gen} tokens must be prefilled again`);
        v.computed = 0;
      } else {
        v.swapped = v.blocks;
        s.swappedTok += v.prompt + v.gen;
        log.push(`R${v.id} preempted: ${v.blocks} blocks copied to CPU memory`);
      }
      v.blocks = 0;
      s.waiting.unshift(v);                                      // back to the front of the queue
      if (v === r) break;
    }
    if (s.running.includes(r)) r.blocks = need(r);
  }
  // 2. admit from the head of the queue while it fits (FCFS: stop at the first that doesn't)
  while (s.waiting.length && s.running.length < MAX_RUN) {
    const r = s.waiting[0];
    const n = need(r);
    if (used(s) + n > POOL) {
      log.push(`R${r.id} needs ${n} blocks, ${POOL - used(s)} free: it waits, and so does everyone behind it`);
      break;
    }
    s.waiting.shift();
    r.blocks = n;
    if (r.swapped) {
      log.push(`R${r.id} resumed: ${r.swapped} blocks copied back from CPU`);
      r.swapped = 0;
    } else if (r.preempted) log.push(`R${r.id} re-admitted: prefilling ${r.prompt + r.gen} tokens again`);
    else log.push(`R${r.id} admitted: prefill ${r.prompt} tokens into ${n} blocks`);
    s.running.push(r);
  }
  // 3. every running request emits a token; finished ones free their blocks
  for (const r of [...s.running]) {
    r.gen++;
    if (r.gen >= r.out) {
      s.running = s.running.filter((x) => x !== r);
      s.done.push(r.id);
      log.push(`R${r.id} finished: ${r.blocks} blocks back on the free list`);
    }
  }
  return { ...s, step: s.step + 1, log: log.length ? log : ['every running request decoded one token'] };
}

export default function SchedulerQueue() {
  const [s, setS] = useState<St>(() => start('recompute'));
  const free = POOL - used(s);
  const cells: (Req | null)[] = [];
  s.running.forEach((r) => { for (let k = 0; k < r.blocks; k++) cells.push(r); });
  while (cells.length < POOL) cells.push(null);
  const ReqChip = ({ r, w }: { r: Req; w?: boolean }) => (
    <span className="mb-1 mr-1 inline-block rounded border px-1.5 py-0.5 font-mono text-[0.7rem]" style={{ borderColor: COLORS[r.id % COLORS.length], color: COLORS[r.id % COLORS.length] }}>
      R{r.id} {r.prompt}+{r.gen}/{r.out}{w && r.preempted ? (r.swapped ? ' · on CPU' : ' · KV lost') : ''}
    </span>
  );
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-xs">
        <button type="button" onClick={() => setS(step(s))} disabled={!s.waiting.length && !s.running.length}
          className="rounded-md border border-ink bg-ink px-2.5 py-1 text-paper disabled:opacity-40">step →</button>
        <button type="button" onClick={() => setS({ ...s, waiting: [...s.waiting, mk(s.next, 3 + ((s.next * 7) % 12), 4 + ((s.next * 5) % 10))], next: s.next + 1 })}
          className="rounded-md border border-rule px-2.5 py-1">+ request</button>
        {(['recompute', 'swap'] as const).map((m) => (
          <button key={m} type="button" onClick={() => setS(start(m))}
            className={`rounded-md border px-2.5 py-1 ${s.mode === m ? 'border-ink' : 'border-rule text-ink-soft'}`}>preempt by {m}</button>
        ))}
        <span className="text-ink-faint">step {s.step}</span>
      </div>
      <div className="grid gap-4 md:grid-cols-[1fr_1fr]">
        <div>
          <p className="mb-1 font-mono text-xs text-ink-soft">KV pool: {POOL} blocks × {B} tokens · {free} free</p>
          <div className="grid grid-cols-10 gap-1">
            {cells.map((r, i) => (
              <div key={i} className="h-6 rounded border" title={r ? `R${r.id}` : 'free'}
                style={{ borderColor: r ? COLORS[r.id % COLORS.length] : 'var(--rule)', background: r ? COLORS[r.id % COLORS.length] : 'transparent', opacity: r ? 0.75 : 1, borderStyle: r ? 'solid' : 'dashed' }} />
            ))}
          </div>
          <p className="mb-1 mt-3 font-mono text-xs text-ink-soft">running (max {MAX_RUN}) · prompt + generated / max</p>
          <div>{s.running.length ? s.running.map((r) => <ReqChip key={r.id} r={r} />) : <span className="font-mono text-xs text-ink-faint">none</span>}</div>
          <p className="mb-1 mt-2 font-mono text-xs text-ink-soft">waiting (front first)</p>
          <div>{s.waiting.length ? s.waiting.map((r) => <ReqChip key={r.id} r={r} w />) : <span className="font-mono text-xs text-ink-faint">empty</span>}</div>
          <p className="mt-2 font-mono text-xs text-ink-faint">finished: {s.done.map((d) => `R${d}`).join(' ') || '—'}</p>
        </div>
        <div className="rounded-md border border-rule bg-paper p-3 font-mono text-xs">
          <p className="mb-2 text-ink-soft">this step</p>
          {s.log.map((l, i) => <p key={i} className="mb-1">{l}</p>)}
          <p className="mt-3 text-ink-faint">
            {s.mode === 'recompute' ? `tokens prefilled again so far: ${s.redone}` : `tokens of KV copied to CPU so far: ${s.swappedTok}`}
          </p>
        </div>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        Each step, every running request needs one more token slot. When its last block is full and the pool has no free block, the
        scheduler preempts the most recently admitted request and puts it back at the front of the queue. With recompute its KV is simply
        dropped and must be prefilled again; with swap it is copied to CPU memory and copied back on resumption. Admission is first come,
        first served: a request at the head that doesn't fit holds up every request behind it.
      </p>
    </div>
  );
}
