import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionConfig } from 'motion/react';
import { horizon, type Horizon, type SceneId } from './horizon';

const WORLDS: { id: SceneId; name: string; line: string; hint: string; href: string; ch: string }[] = [
  { id: 'kernels', name: 'Kernels', line: 'The same matrix, computed one tile at a time.', hint: 'Move over the matrix to choose the tile.', href: '/learn/m06/tiled-matmul', ch: '6.1' },
  { id: 'attention', name: 'Attention', line: 'Every new token looks back at all the others.', hint: 'Move along the horizon to choose the token.', href: '/learn/m01/attention-step-by-step', ch: '1.3' },
  { id: 'kv', name: 'KV cache', line: 'What the model remembers, one column per conversation. It grows with every token, until memory runs out.', hint: 'Click a column to end that conversation and free its blocks.', href: '/learn/m09/kv-cache-size', ch: '9.1' },
  { id: 'batching', name: 'Batching', line: 'Many requests share each step, and none waits for the slowest.', hint: 'Move right to send more traffic.', href: '/learn/m10/continuous-batching', ch: '10.1' },
  { id: 'sampling', name: 'Sampling', line: 'Thousands of candidates, and one is drawn.', hint: 'Move over the field to light it up.', href: '/learn/m11/sampling-strategies', ch: '11.1' },
  { id: 'quantization', name: 'Quantization', line: 'Fewer bits for every weight. How few before you notice?', hint: 'Move right to take bits away.', href: '/learn/m12/number-formats', ch: '12.1' },
  { id: 'routing', name: 'Routing', line: 'Each request travels to the server that remembers it.', hint: 'Move over a city to send the traffic there.', href: '/learn/m15/load-balancing-policies', ch: '15.3' },
];

/** One horizon, seven ideas. */
export default function Worlds() {
  const [i, setI] = useState(2);
  const cv = useRef<HTMLCanvasElement>(null), hz = useRef<Horizon>(null), w = WORLDS[i];
  useEffect(() => { hz.current = horizon(cv.current!, 'kv', { top: 0.5 }); return () => hz.current?.destroy(); }, []);
  useEffect(() => { hz.current?.show(w.id); }, [w.id]);
  const go = (n: number, focus = false) => { const k = (n + WORLDS.length) % WORLDS.length; setI(k); if (focus) document.getElementById(`world-${k}`)?.focus(); };
  const onKey = (e: React.KeyboardEvent) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); go(i + d, true); } };
  return (
    <MotionConfig reducedMotion="user">
      <div className="relative h-[40rem] overflow-hidden bg-[#030407] text-[#f4f2ec] sm:h-[46rem]">
        <canvas ref={cv} className={`absolute inset-0 h-full w-full ${w.id === 'kv' ? 'cursor-pointer' : ''}`} aria-hidden="true" />
        <div id="world-panel" role="tabpanel" aria-labelledby={`world-${i}`} className="pointer-events-none absolute inset-x-0 top-0 flex h-1/2 flex-col items-center justify-end px-5 pb-10 text-center sm:pb-14">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div key={w.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.32, ease: [0.16, 1, 0.3, 1] }}>
              <h2 className="font-display text-5xl font-medium sm:text-6xl">{w.name}</h2>
              <p className="mx-auto mt-4 max-w-md text-lg leading-snug text-[#d6d4cd]">{w.line}</p>
              <a href={w.href} className="pointer-events-auto mt-4 inline-block font-mono text-xs text-[#f4f2ec] underline decoration-[#f4f2ec]/40 underline-offset-[6px] transition-colors hover:decoration-current">Chapter {w.ch}</a>
            </motion.div>
          </AnimatePresence>
        </div>
        <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#030407] via-[#030407]/80 to-transparent px-5 pt-20 pb-7 text-center">
          <p className="mb-4 hidden text-sm text-[#c4c2bb] [@media(pointer:fine)]:block">{w.hint}</p>
          <div role="tablist" aria-label="Ideas in the course" onKeyDown={onKey} className="flex flex-wrap justify-center gap-x-1 gap-y-1">
            {WORLDS.map((x, k) => (
              <button key={x.id} id={`world-${k}`} type="button" role="tab" aria-selected={k === i} aria-controls="world-panel" tabIndex={k === i ? 0 : -1} onClick={() => go(k)}
                className={`relative px-3 py-2 font-display text-base transition-colors ${k === i ? 'text-white' : 'text-[#a9a79f] hover:text-white'}`}>
                {x.name}
                {k === i && <motion.span layoutId="world-mark" className="absolute inset-x-3 bottom-1 h-px bg-white" transition={{ type: 'spring', stiffness: 420, damping: 38 }} />}
              </button>
            ))}
          </div>
        </div>
      </div>
    </MotionConfig>
  );
}
