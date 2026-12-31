// Photographs the home page with the routing scene running, for public/og-home.jpg.
//   node video/promo/og-home.mjs http://localhost:4392/ OUT_DIR     then pick a frame and save it as 1200x630
// The menu, the buttons and the list of scenes are left out: nobody can press them in a picture.
import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
const [url, out] = process.argv.slice(2), port = 9812, W = 1040, H = 546;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const chrome = spawn('google-chrome-stable', ['--headless=new', '--enable-gpu', '--use-angle=gl', '--ignore-gpu-blocklist', '--hide-scrollbars', `--remote-debugging-port=${port}`, `--user-data-dir=${out}/profile`, 'about:blank'], { stdio: 'ignore' });
let tab;
for (let i = 0; i < 40 && !tab; i++) { await sleep(250); try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page'); } catch {} }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const waiting = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m.result ?? m.error); waiting.delete(m.id); };
const c = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
await c('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 2400 / W, mobile: false });
await c('Page.navigate', { url }); await sleep(2000);
const r = await c('Runtime.evaluate', { returnByValue: true, expression: `(() => {
  [...document.querySelectorAll('.tab')].find((b) => b.dataset.id === 'routing').click();
  const s = document.createElement('style');
  s.textContent = '.veil > a, .veil > div, .foot, #skip { display: none !important } .veil h1 { margin-top: 1.4rem !important; font-size: 5rem !important } .veil p { font-size: 1.3rem !important; max-width: 40rem !important }' +
    'home-entrance horizon-scene { transform: translateY(-102px) } header { border-color: transparent !important; background: none !important; backdrop-filter: none !important } header * { visibility: hidden } header a[href="/"], header a[href="/"] * { visibility: visible }';
  document.head.append(s); return !!document.querySelector('header a[href="/"]');
})()` });
if (!r.result?.value) console.log('the home link in the bar was not found', JSON.stringify(r).slice(0, 300));
await sleep(2500);
for (let k = 0; k < 16; k++) { writeFileSync(`${out}/frame-${String(k).padStart(2, '0')}.png`, Buffer.from((await c('Page.captureScreenshot', { format: 'png' })).data, 'base64')); await sleep(280); }
chrome.kill(); process.exit();
