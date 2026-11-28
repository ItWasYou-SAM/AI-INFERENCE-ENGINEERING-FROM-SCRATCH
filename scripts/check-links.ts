// Checks every URL in src/data/reading.ts and src/data/sources.ts.
// Run: npm run check-links   (exit code 1 if any link is broken)
import { reading } from '../src/data/reading.ts';
import { sources } from '../src/data/sources.ts';

const UA = 'Mozilla/5.0 (X11; Linux x86_64) link-check';
const urls = [...new Set([...reading.map((e) => e.url), ...Object.values(sources).flatMap((s) => (s.url ? [s.url] : []))])];

// Sites that refuse bots or need JS: a 403/429 from them is not evidence the page is gone.
const softHosts = ['x.com', 'medium.com', 'notion.site', 'openreview.net', 'linkedin.com', 'artificialanalysis.ai'];

async function check(url: string): Promise<{ url: string; status: number | string; final?: string }> {
  for (const method of ['HEAD', 'GET'] as const) {
    try {
      const res = await fetch(url, { method, redirect: 'follow', headers: { 'user-agent': UA }, signal: AbortSignal.timeout(20000) });
      if (res.ok || method === 'GET') return { url, status: res.status, final: res.url !== url ? res.url : undefined };
    } catch (e) {
      if (method === 'GET') return { url, status: (e as Error).name };
    }
  }
  return { url, status: 'unreachable' };
}

const results: Awaited<ReturnType<typeof check>>[] = [];
const queue = [...urls];
await Promise.all(
  Array.from({ length: 8 }, async () => {
    while (queue.length) results.push(await check(queue.shift()!));
  }),
);

let broken = 0;
for (const r of results.sort((a, b) => String(a.status).localeCompare(String(b.status)))) {
  const ok = typeof r.status === 'number' && r.status < 400;
  const soft = !ok && softHosts.some((h) => new URL(r.url).hostname.endsWith(h));
  if (!ok && !soft) broken++;
  if (!ok || r.final) console.log(`${ok ? 'ok  ' : soft ? 'soft' : 'FAIL'} ${r.status} ${r.url}${r.final ? ` → ${r.final}` : ''}`);
}
console.log(`\n${urls.length} links, ${broken} broken.`);
process.exit(broken ? 1 : 0);
