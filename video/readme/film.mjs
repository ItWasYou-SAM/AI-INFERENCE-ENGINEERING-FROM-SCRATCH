// Films the moving pictures of the README from the real, built site. One clock (clock.js) moves the page, so no frame is lost.
//   node video/readme/film.mjs OUT_DIR [--only banner,memory] [--stills 4] [--site dist] [--port 9600]
// Needs Chrome and ffmpeg. The GIFs land in OUT_DIR; copy the good ones to assets/readme.
import { spawn, execFileSync } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const arg = (n, d) => { const i = process.argv.indexOf('--' + n); return i < 0 ? d : process.argv[i + 1]; };
const OUT = path.resolve(process.argv[2]), STILLS = +arg('stills', 0), PORT = +arg('port', 9600), SITE = path.resolve(arg('site', path.join(here, '../../dist')));

const only = (pick, extra = '') => `(() => { const el = document.querySelector('${pick}'); el.dataset.film = ''; const s = document.createElement('style');
  s.textContent = '.site-header, footer, dialog { display: none !important } ${extra}'; document.head.append(s); el.scrollIntoView({ block: 'center', behavior: 'instant' }); })()`;
// the four figures share one shape; the long explanation and the Pause bar stay out of the picture
const figure = (url, name) => ({ url, w: 900, h: 1100, secs: 12, fps: 10, speed: 1.4, width: 640, clip: '[data-film]', tall: 545, setup: `(() => { const f = [...document.querySelectorAll('figure')].find((x) => x.querySelector('astro-island[component-url*="${name}"]')); f.id = 'film';
  for (const p of f.querySelectorAll('astro-island p')) if (p.textContent.length > 150) p.style.visibility = 'hidden'; })(); ` + only('#film > :first-child', '[data-bar] { visibility: hidden !important }') });
const SHOTS = {
  banner: { url: '/', w: 1280, h: 470, secs: 5, fps: 15, width: 1280, loop: 0.8, soft: true, warm: 3, setup: `document.querySelector('.tab[data-id=routing]').click(); (() => { const s = document.createElement('style');
    s.textContent = 'header, .foot, .veil > a, .veil > div, footer { display: none !important } html { overflow: hidden } html::-webkit-scrollbar { display: none } .veil { padding-top: 0 !important } .veil h1 { margin-top: 2.3rem !important; font-size: 5.1rem !important } .veil p { font-size: 1.3rem !important; max-width: none !important; white-space: nowrap } home-entrance horizon-scene { transform: translateY(-88px) }'; document.head.append(s); })()` },
  memory: { url: '/', w: 1120, h: 700, secs: 14, fps: 12, width: 900, clip: '[data-film]', setup: only('[data-play=memory]') },
  editor: { url: '/', w: 1180, h: 900, secs: 20, fps: 8, speed: 1.3, width: 860, clip: '[data-film]', setup: only('#rebuild-window') },
  board: { url: '/vllm', w: 1120, h: 900, secs: 16, fps: 8, speed: 2.55, width: 860, clip: '[data-film]', setup: only('stage-board > :first-child', '[data-toggle] { visibility: hidden }') },
  kivi: { url: '/roadmap', w: 1120, h: 700, secs: 6.2, fps: 12, width: 480, clip: '[data-film]', setup: `(() => { const el = document.querySelector('footer kivi-student').parentElement; el.dataset.film = ''; el.style.padding = '1.6rem 1.2rem 1rem';
    const s = document.createElement('style'); s.textContent = '.site-header { display: none !important }'; document.head.append(s); scrollTo(0, 1e6); el.scrollIntoView({ block: 'center', behavior: 'instant' }); })()` },
  matmul: figure('/learn/m06/tiled-matmul', 'TiledMatmul'),
  batching: figure('/learn/m10/continuous-batching', 'BatchingTimeline'),
  radix: figure('/learn/m10/prefix-caching-radix', 'RadixTree'),
  roofline: figure('/learn/m03/roofline', 'RooflinePlot'),
};

const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.png': 'image/png', '.jpg': 'image/jpeg', '.json': 'application/json' };
mkdirSync(OUT, { recursive: true });
const server = http.createServer((q, r) => {
  let f = path.join(SITE, decodeURIComponent(new URL(q.url, 'http://x').pathname));
  if (existsSync(f) && statSync(f).isDirectory()) f = path.join(f, 'index.html');
  if (!existsSync(f) && existsSync(f + '.html')) f += '.html';
  if (!f.startsWith(SITE) || !existsSync(f)) return r.writeHead(404).end();
  r.writeHead(200, { 'content-type': TYPE[path.extname(f)] ?? 'application/octet-stream' }); createReadStream(f).pipe(r);
});
await new Promise((r) => server.listen(PORT + 50, '127.0.0.1', r));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), profile = mkdtempSync(path.join(OUT, 'profile-'));
const chrome = spawn('google-chrome-stable', ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, '--hide-scrollbars', '--no-first-run', '--enable-gpu', '--use-angle=gl', '--ignore-gpu-blocklist', 'about:blank'], { stdio: 'ignore' });
for (const sig of ['SIGTERM', 'SIGINT']) process.on(sig, () => { chrome.kill('SIGKILL'); process.exit(1); });
for (let i = 0; i < 60; i++) { await sleep(200); try { await fetch(`http://127.0.0.1:${PORT}/json/version`); break; } catch {} }

for (const name of arg('only', Object.keys(SHOTS).join(',')).split(',')) {
  const s = SHOTS[name], t = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' })).json(), ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0; const wait = new Map(); ws.onmessage = (e) => { const d = JSON.parse(e.data); wait.get(d.id)?.(d.result ?? d.error); wait.delete(d.id); };
  const c = (method, params = {}) => new Promise((r) => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const js = async (x) => { const r = await c('Runtime.evaluate', { expression: x, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(`${name}: ${r.exceptionDetails.exception?.description}`); return r.result?.value; };
  await c('Page.enable'); await c('Emulation.setFocusEmulationEnabled', { enabled: true });
  await c('Emulation.setDeviceMetricsOverride', { width: s.w, height: s.h, deviceScaleFactor: STILLS ? 1 : 1.5, mobile: false });
  await c('Page.addScriptToEvaluateOnNewDocument', { source: `localStorage.setItem('theme', 'dark');${readFileSync(path.join(here, 'clock.js'), 'utf8')}` });
  await c('Page.navigate', { url: `http://127.0.0.1:${PORT + 50}${s.url}` }); await sleep(1200);
  await js(`${s.setup}; undefined`); await sleep(500); await js('clock.freeze()');
  const box = s.clip ? await js(`(() => { const r = document.querySelector('${s.clip}').getBoundingClientRect(); return { x: r.left + scrollX, y: r.top + scrollY, width: r.width, height: Math.min(r.height, ${s.tall ?? 1e4}), scale: 1 }; })()`) : { x: 0, y: 0, width: s.w, height: s.h, scale: 1 };
  for (let i = 0; i < (s.warm ?? 0) * 30; i++) await js(`clock.tick(${1000 / 30})`);
  const n = Math.round((s.secs + (s.loop ?? 0)) * s.fps), every = STILLS ? Math.max(1, Math.floor(n / STILLS)) : 1, dir = path.join(OUT, name);
  rmSync(dir, { recursive: true, force: true }); mkdirSync(dir); let k = 0;
  for (let i = 0; i < n; i++) {
    const parts = Math.max(1, Math.round((60 / s.fps / 2) * (s.speed ?? 1)));
    for (let j = 0; j < parts; j++) await js(`clock.tick(${(1000 / s.fps / parts) * (s.speed ?? 1)})`);
    if (i % every === 0) writeFileSync(path.join(dir, `${String(k++).padStart(4, '0')}.png`), Buffer.from((await c('Page.captureScreenshot', { format: 'png', clip: box, captureBeyondViewport: false })).data, 'base64'));
  }
  console.log(name, k, 'frames', Math.round(box.width), 'x', Math.round(box.height));
  if (!STILLS) {
    const src = ['-framerate', String(s.fps), '-i', path.join(dir, '%04d.png')], size = `scale=${s.width}:-2:flags=lanczos`;
    // the end fades into the beginning, so the loop has no jump
    const join = s.loop ? `[0:v]split[a][b];[a]trim=${s.loop},setpts=PTS-STARTPTS,fps=${s.fps},settb=1/${s.fps}[x];[b]trim=0:${s.loop},setpts=PTS-STARTPTS,fps=${s.fps},settb=1/${s.fps}[y];[x][y]xfade=transition=fade:duration=${s.loop}:offset=${s.secs - s.loop},${size}` : `[0:v]${size}`;
    execFileSync('ffmpeg', ['-v', 'error', '-y', ...src, '-filter_complex', `${join},split[p][q];[p]${s.soft ? 'palettegen=max_colors=256:stats_mode=full[c];[q][c]paletteuse=dither=sierra2_4a' : 'palettegen=max_colors=128:stats_mode=diff[c];[q][c]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle'}`, path.join(OUT, `${name}.gif`)]);
    console.log(name, Math.round(statSync(path.join(OUT, `${name}.gif`)).size / 1024), 'KB');
  }
  await c('Page.close').catch(() => {}); ws.close();
}
chrome.kill(); server.close(); await sleep(400); rmSync(profile, { recursive: true, force: true }); process.exit(0);
