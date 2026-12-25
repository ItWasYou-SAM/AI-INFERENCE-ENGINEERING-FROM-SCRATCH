import { useState } from 'react';

/** 15.1: two GPUs, one second. A new prompt arrives every 250 ms; eight users are decoding. Cost model of labs/m15/sim.py:
 *  a step takes max(7 ms, 0.04 ms × prompt tokens) + 0.11 ms × decoding users; KV moves at 50 GB/s (131 KB per token). */
type Mode = 'whole' | 'chunk' | 'split';
type Box = { g: number; a: number; b: number; k: 'p' | 'd' | 'x' };
const HORIZON = 1000, EVERY = 250, USERS = 8;
const cost = (p: number, d: number) => Math.max(p || d ? 7 : 0, 0.04 * p) + 0.11 * d;

function simulate(mode: Mode, prompt: number) {
  const boxes: Box[] = [], tokens: number[] = [], ttft: number[] = [];
  const arrivals = Array.from({ length: HORIZON / EVERY }, (_, i) => 40 + i * EVERY);
  if (mode === 'split') {
    let t = 0;
    arrivals.forEach((a) => {
      const s = Math.max(t, a), e = s + cost(prompt, 0), m = (prompt * 131072) / 50e9 * 1000;
      boxes.push({ g: 0, a: s, b: e, k: 'p' }, { g: 1, a: e, b: e + m, k: 'x' });
      ttft.push(e - a);
      t = e;
    });
    for (let n = 0; n < HORIZON; n += cost(0, 2 * USERS)) { tokens.push(n); boxes.push({ g: 1, a: n, b: n + cost(0, 2 * USERS) - 0.8, k: 'd' }); }
  } else {
    // prompts alternate between the two shared GPUs; the watched user is on GPU 1
    [0, 1].forEach((g) => {
      const mine = arrivals.filter((_, i) => i % 2 === g).map((a) => ({ a, left: prompt }));
      let t = 0;
      while (t < HORIZON) {
        const head = mine.find((r) => r.left > 0 && r.a <= t);
        const p = head ? Math.min(head.left, mode === 'chunk' ? 256 : Infinity) : 0;
        const e = t + cost(p, USERS);
        boxes.push({ g, a: t, b: e - 0.8, k: p ? 'p' : 'd' });
        if (head) { head.left -= p; if (!head.left) ttft.push(e - head.a); }
        if (g === 1) tokens.push(e);
        t = e;
      }
    });
  }
  const gaps = tokens.slice(1).map((x, i) => x - tokens[i]);
  return { boxes, tokens, worst: Math.max(...gaps), avg: gaps.reduce((a, b) => a + b, 0) / gaps.length, ttft: Math.max(...ttft) };
}

export default function DisaggTimeline() {
  const [mode, setMode] = useState<Mode>('whole');
  const [prompt, setPrompt] = useState(4000);
  const r = simulate(mode, prompt);
  const W = 680, x0 = 66, x = (t: number) => x0 + (Math.min(t, HORIZON) / HORIZON) * (W - x0 - 4);
  const color = { p: 'var(--amber)', d: 'var(--blue)', x: 'var(--red)' };
  const btn = (on: boolean) => `rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${on ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`;
  const names: [Mode, string][] = [['whole', 'shared, whole prompts'], ['chunk', 'shared, chunks of 256'], ['split', 'split: prefill | decode']];
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap gap-2">{names.map(([m, n]) => <button key={m} type="button" aria-pressed={m === mode} className={btn(m === mode)} onClick={() => setMode(m)}>{n}</button>)}</div>
      <label className="mb-4 block"><span className="eyebrow flex justify-between">Prompt length <b className="text-ink">{prompt.toLocaleString('en-US')} tokens</b></span>
        <input type="range" min={250} max={6000} step={250} value={prompt} onChange={(e) => setPrompt(+e.target.value)} className="mt-1 w-full accent-[var(--blue)]" /></label>
      <svg viewBox={`0 0 ${W} 138`} className="w-full" role="img" aria-label={`Two GPUs over one second, ${mode}: the longest pause between two tokens of a decoding user is ${r.worst.toFixed(0)} ms.`}>
        {['GPU 0', 'GPU 1'].map((n, g) => <text key={n} x={0} y={24 + g * 38} fontSize={11} className="fill-ink font-mono">{n}</text>)}
        {r.boxes.filter((b) => b.a < HORIZON).map((b, i) => <rect key={i} x={x(b.a)} y={b.k === 'x' ? 74 : 8 + b.g * 38} width={Math.max(0.6, x(b.b) - x(b.a))} height={b.k === 'x' ? 5 : 26} fill={color[b.k]} opacity={0.75} />)}
        <text x={0} y={104} fontSize={11} className="fill-ink font-mono">one user</text>
        {r.tokens.map((t, i) => <line key={i} x1={x(t)} x2={x(t)} y1={91} y2={109} stroke="var(--ink)" strokeWidth={1.2} />)}
        <text x={x0} y={130} fontSize={10} className="fill-ink-faint font-mono">0 ms</text>
        <text x={W - 4} y={130} fontSize={10} textAnchor="end" className="fill-ink-faint font-mono">1,000 ms</text>
      </svg>
      <p className="font-mono text-[11px] text-ink-faint"><span style={{ color: color.p }}>steps with prefill</span> · <span style={{ color: color.d }}>decode only</span> · <span style={{ color: color.x }}>KV transfer</span> · lines: the tokens one decoding user receives</p>
      <dl className="mt-3 grid grid-cols-3 gap-3 font-mono text-xs">
        {[['longest pause', r.worst], ['average gap', r.avg], ['slowest first token', r.ttft]].map(([k, v]) => <div key={k as string} className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">{k}</dt><dd className="text-lg">{(v as number).toFixed(0)} ms</dd></div>)}
      </dl>
    </div>
  );
}
