import { useMemo, useState } from 'react';

/* A prefix cache as a radix tree (SGLang) next to block-hash matching (vLLM). Words stand in for tokens and a "block" is
   4 words. Capacity is in words; when the tree is over it, least-recently-used leaves are trimmed. */
const SYS = 'system: You are a helpful assistant . Answer briefly .';
const REQS = [
  `${SYS} user: What is a GPU ?`,
  `${SYS} user: What is a CPU ?`,
  `${SYS} user: What is a GPU ? assistant: A chip for parallel math . user: Why is it fast ?`,
  'system: You are a pirate . user: What is a GPU ?',
  `${SYS} user: What is HBM ?`,
  `${SYS} user: What is a GPU ? assistant: A chip for parallel math . user: Who makes them ?`,
  `${SYS} user: What is a CPU ? assistant: A general purpose chip . user: How many cores ?`,
].map((s) => s.split(' '));
const BLK = 4;

type Node = { key: string[]; kids: Node[]; last: number; parent: Node | null };

function insert(root: Node, toks: string[], clock: number): number {
  let node = root, i = 0;
  root.last = clock;
  for (;;) {
    const child = node.kids.find((k) => k.key[0] === toks[i]);
    if (!child || i >= toks.length) break;
    let n = 0;
    while (n < child.key.length && i + n < toks.length && child.key[n] === toks[i + n]) n++;
    if (n < child.key.length) {                                       // split the edge
      const mid: Node = { key: child.key.slice(0, n), kids: [child], last: clock, parent: node };
      node.kids[node.kids.indexOf(child)] = mid;
      child.key = child.key.slice(n);
      child.parent = mid;
      node = mid;
      i += n;
      break;
    }
    child.last = clock;
    node = child;
    i += n;
  }
  const hit = i;
  if (i < toks.length) node.kids.push({ key: toks.slice(i), kids: [], last: clock, parent: node });
  return hit;
}

function size(n: Node): number {
  return n.key.length + n.kids.reduce((a, k) => a + size(k), 0);
}

function evict(root: Node, cap: number): number {
  let evicted = 0;
  for (let total = size(root); total > cap;) {
    const leaves: Node[] = [];
    const walk = (n: Node) => { if (!n.kids.length && n !== root) leaves.push(n); n.kids.forEach(walk); };
    walk(root);
    const lru = leaves.reduce((a, b) => (b.last < a.last ? b : a));
    const drop = Math.min(lru.key.length, total - cap);
    if (drop === lru.key.length) lru.parent!.kids = lru.parent!.kids.filter((k) => k !== lru);
    else lru.key = lru.key.slice(0, lru.key.length - drop);
    total -= drop;
    evicted += drop;
  }
  return evicted;
}

function blockHit(prev: string[][], toks: string[]): number {
  const seen = new Set<string>();
  prev.forEach((p) => { for (let b = 1; b * BLK <= p.length; b++) seen.add(p.slice(0, b * BLK).join(' ')); });
  let b = 0;
  while ((b + 1) * BLK <= toks.length && seen.has(toks.slice(0, (b + 1) * BLK).join(' '))) b++;
  return b * BLK;
}

function Tree({ n, depth, clock }: { n: Node; depth: number; clock: number }) {
  return (
    <>
      {n.kids.map((k, i) => (
        <div key={i}>
          <div className="flex items-baseline gap-1 py-0.5" style={{ paddingLeft: depth * 14 }}>
            <span className="text-ink-faint">{depth ? '└' : '•'}</span>
            <span className="rounded px-1" style={{ background: k.last === clock ? 'var(--highlight)' : undefined }}>{k.key.join(' ')}</span>
            <span className="text-[0.6rem] text-ink-faint">({k.key.length})</span>
          </div>
          <Tree n={k} depth={depth + 1} clock={clock} />
        </div>
      ))}
    </>
  );
}

export default function RadixTree() {
  const [sent, setSent] = useState(1);
  const [cap, setCap] = useState(80);
  const { root, hits, evicted } = useMemo(() => {
    const root: Node = { key: [], kids: [], last: 0, parent: null };
    const hits: { radix: number; block: number }[] = [];
    let evicted = 0;
    for (let i = 0; i < sent; i++) {
      hits.push({ radix: insert(root, REQS[i], i + 1), block: blockHit(REQS.slice(0, i), REQS[i]) });
      evicted += evict(root, cap);
    }
    return { root, hits, evicted };
  }, [sent, cap]);
  const last = REQS[sent - 1], h = hits[sent - 1];
  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-xs">
        <button type="button" onClick={() => setSent(Math.min(REQS.length, sent + 1))} disabled={sent >= REQS.length}
          className="rounded-md border border-ink bg-ink px-2.5 py-1 text-paper disabled:opacity-40">send next request →</button>
        <button type="button" onClick={() => setSent(1)} className="rounded-md border border-rule px-2.5 py-1 text-ink-soft">reset</button>
        <label className="ml-2 flex items-center gap-2">cache capacity
          <input type="range" min={30} max={120} step={5} value={cap} onChange={(e) => setCap(+e.target.value)} className="accent-[var(--blue)]" />
          <span>{cap} words</span>
        </label>
      </div>
      <p className="mb-1 font-mono text-xs text-ink-soft">request {sent} of {REQS.length}</p>
      <p className="mb-3 font-mono text-xs leading-relaxed">
        <span style={{ background: 'color-mix(in srgb, var(--green) 25%, transparent)' }}>{last.slice(0, h.radix).join(' ')}</span>{' '}
        <span style={{ color: 'var(--amber)' }}>{last.slice(h.radix).join(' ')}</span>
      </p>
      <div className="grid gap-4 md:grid-cols-[1.4fr_1fr]">
        <div className="max-h-72 overflow-auto rounded-md border border-rule bg-paper p-3 font-mono text-[0.7rem]">
          <p className="mb-1 text-ink-soft">radix tree · {size(root)} of {cap} words · highlighted = touched by this request</p>
          <Tree n={root} depth={0} clock={sent} />
        </div>
        <dl className="grid content-start gap-3 font-mono text-xs">
          <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">radix tree: reused</dt><dd className="text-lg">{h.radix} of {last.length} words</dd><dd className="text-[0.65rem] text-ink-faint">matches to the exact word</dd></div>
          <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">block hashes ({BLK} words/block): reused</dt><dd className="text-lg">{h.block} of {last.length} words</dd><dd className="text-[0.65rem] text-ink-faint">only whole blocks; ignores eviction</dd></div>
          <div className="rounded-md border border-rule bg-paper p-3"><dt className="text-ink-faint">evicted so far (LRU leaves)</dt><dd className="text-lg">{evicted} words</dd></div>
        </dl>
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        Green is the part of the prompt whose KV was already in the cache and is reused; amber must be prefilled. Every request with the
        same system prompt shares one path from the root, and a follow-up turn reuses the whole conversation before it. Lower the capacity
        and the least recently used branches are trimmed from their ends, so the shared trunk survives longest.
      </p>
    </div>
  );
}
