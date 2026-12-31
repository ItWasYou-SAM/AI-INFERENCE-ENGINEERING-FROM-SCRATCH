// One clock for the film and for every page inside it. Runs before any other script, in every frame.
// It follows real time while the pages load. After clock.freeze(), time moves only when clock.tick() is called.
(() => {
  const real = { raf: requestAnimationFrame.bind(window), now: performance.now.bind(performance) };
  let c;
  if (window === top) {
    c = window.clock = { t: 0, frozen: false, wins: new Set(), born: new WeakMap(), errors: [] };
    c.run = (dt) => {
      c.t += dt;
      for (const w of [...c.wins]) {
        try { if (w.closed || (w !== top && !w.frameElement?.isConnected)) { c.wins.delete(w); continue; } } catch { c.wins.delete(w); continue; }
        const q = w.__q;
        const due = [...q.timers.values()].filter((x) => x.at <= c.t).sort((a, b) => a.at - b.at);
        for (const x of due) { if (!q.timers.has(x.id)) continue; if (x.every) x.at = Math.max(c.t, x.at + x.every); else q.timers.delete(x.id); try { typeof x.f === 'function' ? x.f(...x.a) : 0; } catch (e) { c.errors.push(String(e)); } }
        const frames = [...q.frames.values()]; q.frames.clear();
        for (const f of frames) try { f(c.t); } catch (e) { c.errors.push(String(e?.stack ?? e)); }
      }
    };
    /** CSS animations and transitions follow the same clock. */
    c.css = () => { for (const w of c.wins) { let all; try { all = w.document.getAnimations(); } catch { continue; } for (const a of all) {
      let b = c.born.get(a); if (b === undefined) { b = c.t - (Number(a.currentTime) || 0); c.born.set(a, b); }
      if (a.playState === 'finished' || a.playState === 'idle') continue;
      const held = a.effect?.target && w.getComputedStyle(a.effect.target, a.effect.pseudoElement ?? undefined).animationPlayState?.includes('paused') && a.animationName;
      if (held) { c.born.set(a, c.t - (Number(a.currentTime) || 0)); a.pause(); continue; }
      const at = c.t - b, end = Number(a.effect?.getComputedTiming().endTime ?? Infinity);
      try { if (at >= end) a.finish(); else { a.pause(); a.currentTime = at; } } catch {}
    } } };
    c.freeze = () => { c.frozen = true; c.css(); };
    c.tick = async (dt) => { c.run(dt); await null; c.css(); await new Promise((r) => real.raf(() => real.raf(r))); c.css(); return c.errors.splice(0); };
    let last = real.now(); const pump = () => { const n = real.now(); if (!c.frozen) { c.run(n - last); real.raf(pump); } last = n; }; real.raf(pump);
  } else { try { c = top.clock; } catch {} }
  if (!c) return;
  let id = 1e6; const q = (window.__q = { timers: new Map(), frames: new Map() }); c.wins.add(window);
  const timer = (f, ms, every, a) => { const k = ++id; q.timers.set(k, { id: k, f, a, at: c.t + Math.max(0, +ms || 0), every: every ? Math.max(1, +ms || 0) : 0 }); return k; };
  window.setTimeout = (f, ms, ...a) => timer(f, ms, false, a); window.setInterval = (f, ms, ...a) => timer(f, ms, true, a);
  window.clearTimeout = window.clearInterval = (k) => { q.timers.delete(k); };
  window.requestAnimationFrame = (f) => { const k = ++id; q.frames.set(k, f); return k; }; window.cancelAnimationFrame = (k) => { q.frames.delete(k); };
  performance.now = () => c.t;
})();
