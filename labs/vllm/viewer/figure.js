// The step-through figure on the website. It plays a recording of real vLLM. See StageFigure.astro.
import { draw, el, mark } from './pictures.js';

export function mount(root, { kind, plan, steps }) {
  const answered = new Set();
  const label = (fn) => (fn.includes(' ') ? fn : `${fn}()`);          // some stages are about a part of a function
  let at = 0, timer = null;
  let wanted = !matchMedia('(prefers-reduced-motion: reduce)').matches, seen = false;     // plays by itself until the reader takes over
  const say = el('div', 'v-say'), picture = el('div'), title = el('h4'), list = el('ol', 'v-plan'), note = el('p');
  const back = el('button', '', 'Back'), next = el('button', 'v-primary', 'Next step'), play = el('button', 'v-link', 'Play');
  const line = el('ol', 'v-steps'), total = el('span', 'v-total');
  for (const b of [back, next, play]) b.type = 'button';
  say.setAttribute('aria-live', 'polite');
  line.setAttribute('aria-label', 'Steps');
  const canvas = el('div', 'v-canvas', say, picture);
  const hasPlan = Object.keys(plan).length > 0;
  root.replaceChildren(el('div', 'v-sheet', hasPlan ? el('div', kind === 'chain' ? 'v-split v-stacked' : 'v-split', canvas, el('div', 'v-side', title, list, note)) : canvas,
    el('div', 'v-controls', line, el('div', 'v-buttons', back, next, play), total)));

  // a step with a question stays closed until the question is answered
  const wall = () => { const i = steps.findIndex((s, k) => s.ask && !answered.has(k)); return i < 0 ? steps.length : i; };
  const stop = () => { clearInterval(timer); timer = null; play.textContent = 'Play'; };

  // every step is shown first; a question about the next one opens only when the reader asks to go on
  const blocked = () => at + 1 < steps.length && at + 1 === wall();
  const forward = () => { if (blocked()) show({ asking: true }); else { at++; show(); } };

  function show({ correct = false, asking = false } = {}) {
    const step = steps[at], ask = asking ? steps[at + 1].ask : null;
    say.className = `v-say ${correct ? 'v-good' : ''}`;
    if (ask) {
      stop();
      const reply = el('p', 'v-extra');
      reply.setAttribute('role', 'status');
      const options = ask.options.map((text, i) => {
        const b = el('button', '', text);
        b.type = 'button';
        b.onclick = () => {
          if (i === ask.answer) { answered.add(at + 1); at++; show({ correct: true }); (next.disabled ? back : next).focus({ preventScroll: true }); follow(); }
          else { b.className = 'v-no'; reply.textContent = `Not that one. ${ask.no}`; }
        };
        return b;
      });
      say.replaceChildren(el('p', 'v-call', 'What happens next?'), el('p', '', ask.q), el('div', 'v-options', ...options), reply);
    } else say.replaceChildren(el('p', 'v-call', step.call), el('p', '', correct ? el('strong', '', 'Correct. ') : '', step.say));
    picture.replaceChildren(...draw(kind, step, { prev: steps[at - 1], steps, at }));
    if (hasPlan) {
      const fn = ask ? steps[at + 1].fn : step.fn;
      title.textContent = fn ? label(fn) : 'What you will see';
      list.replaceChildren(...(fn ? plan[fn] : Object.keys(plan).map(label)).map((text, i) => el('li', fn && !ask && step.ran.includes(i) ? 'v-ran' : '', text)));
      note.textContent = ask ? 'Read what the function does, then make your guess.' : fn ? 'The marked parts did something in this step.' : 'Step through to see each one work.';
    }
    back.disabled = at === 0;
    next.disabled = asking || at === steps.length - 1;
    next.textContent = asking ? 'Answer to go on' : 'Next step';
    play.hidden = asking;
    total.textContent = at ? `step ${at} of ${steps.length - 1}` : 'start';
    const focused = line.contains(document.activeElement);
    line.replaceChildren(...steps.map((s, i) => {
      const b = el('button', '', mark(s, i));
      b.type = 'button';
      b.disabled = i >= wall();
      if (i === at) b.setAttribute('aria-current', 'step');
      b.setAttribute('aria-label', `Step ${i}: ${s.call}${b.disabled ? ', opens after the question' : ''}`);
      b.onclick = () => { wanted = false; stop(); at = i; show(); };
      return el('li', '', b);
    }));
    if (focused) line.querySelector('[aria-current]').focus({ preventScroll: true });
  }
  const run = () => {
    if (timer || next.disabled) return;
    play.textContent = 'Pause';
    timer = setInterval(() => { forward(); if (next.disabled) stop(); }, 3400);
  };
  const follow = () => { if (wanted && seen) run(); else stop(); };
  back.onclick = () => { wanted = false; stop(); at--; show(); };
  next.onclick = () => {
    wanted = false; stop(); forward();
    // Next switches itself off at a question and at the end. Keyboard users should land on what comes next
    if (next.disabled) (say.querySelector('.v-options button') ?? back).focus({ preventScroll: true });
  };
  play.onclick = () => {
    if (timer) { wanted = false; return stop(); }
    wanted = true;
    if (at === steps.length - 1) { at = 0; show(); }
    run();
  };
  show();
  const eye = new IntersectionObserver(([e]) => { seen = e.intersectionRatio > 0.55 || e.intersectionRect.height > innerHeight * 0.5; follow(); }, { threshold: [0, 0.2, 0.4, 0.56, 0.8, 1] });
  eye.observe(root);
  return () => { eye.disconnect(); stop(); };
}
