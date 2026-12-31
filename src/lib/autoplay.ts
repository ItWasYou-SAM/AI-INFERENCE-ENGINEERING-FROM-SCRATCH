// Lets a figure play by itself while the reader looks at it. It works the figure's own controls, and stops as soon as the
// reader touches the figure. See src/data/tours.ts.
import { ownPlayer, tours, type Act } from '../data/tours';

const label = (e: Element) => (e.getAttribute('aria-label') || (e as HTMLElement).innerText || '').trim().replace(/\s+/g, ' ');
const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
class Stopped extends Error {}

export class Autoplay {
  #run = 0;            // changes on every start and stop, which ends the loop that is running
  #at = 0;             // the next act
  #wanted: boolean;    // false after the reader has paused it, or has taken over
  #seen = false;
  #off = new AbortController();
  #io?: IntersectionObserver;
  #name: string;
  #acts: Act[];

  constructor(private box: HTMLElement, private bar: HTMLElement) {
    this.#name = JSON.parse(box.querySelector('astro-island')?.getAttribute('opts') ?? '{}').name ?? '';
    this.#acts = tours[this.#name] ?? [];
    this.#wanted = !calm();
    if (this.#own || !this.#acts.length) bar.style.display = 'none';
    if (this.#own || this.#acts.length) this.#ready();
  }

  get #own() { return ownPlayer.includes(this.#name); }

  /** The controls do nothing before React has taken over the figure. */
  #ready() {
    const island = this.box.querySelector('astro-island')!;
    if (!island.hasAttribute('ssr')) return this.#listen();
    const wait = new MutationObserver(() => { if (!island.hasAttribute('ssr')) { wait.disconnect(); this.#listen(); } });
    wait.observe(island, { attributes: true });
    this.#off.signal.addEventListener('abort', () => wait.disconnect());
  }

  #listen() {
    if (this.#off.signal.aborted) return;
    const { signal } = this.#off, button = this.bar.querySelector('button')!;
    if (!this.#own) {
      this.bar.style.visibility = 'visible';
      button.addEventListener('click', () => { this.#wanted = !this.#run; this.#update(); }, { signal });
    }
    // events made by the player are not trusted, so only the reader's own ones end up here
    const mine = (e: Event) => {
      if (!e.isTrusted || this.bar.contains(e.target as Node)) return;
      const control = (e.target as Element).closest('button, input, select, label, svg');
      if (!control || (e instanceof KeyboardEvent && e.key === 'Tab')) return;
      this.#wanted = false;
      this.#update();
    };
    for (const type of ['pointerdown', 'keydown']) this.box.addEventListener(type, mine, { signal, capture: true });
    document.addEventListener('visibilitychange', () => this.#update(), { signal });
    // tall figures never fit on a phone, so it is enough to fill half of the screen
    this.#io = new IntersectionObserver(([e]) => {
      this.#seen = e.intersectionRatio > 0.55 || e.intersectionRect.height > innerHeight * 0.5;
      this.#update();
    }, { threshold: [0, 0.15, 0.3, 0.45, 0.56, 0.7, 0.85, 1] });
    this.#io.observe(this.box);

    // some figures are taller in some states. Keep the tallest height, so that the text below does not jump up and down
    let width = 0, tallest = 0;
    const size = new ResizeObserver(() => {
      if (this.box.clientWidth !== width) { width = this.box.clientWidth; tallest = 0; this.box.style.minHeight = ''; }
      const now = this.box.offsetHeight;
      if (now > tallest) this.box.style.minHeight = `${(tallest = now)}px`;
    });
    size.observe(this.box);
    signal.addEventListener('abort', () => size.disconnect());
  }

  #update() {
    const go = this.#wanted && this.#seen && !document.hidden;
    if (go && !this.#run) this.#loop(this.#run = performance.now());
    else if (!go && this.#run) { this.#run = 0; if (this.#own && this.#wanted) this.#press(/pause/i); }
    const button = this.bar.querySelector('button')!, playing = this.#wanted;
    button.querySelector('[data-sign]')!.textContent = playing ? '❚❚' : '▶';
    button.querySelector('[data-word]')!.textContent = playing ? 'Pause' : 'Play';
    this.bar.querySelector('[data-hint]')!.textContent = playing ? 'playing by itself · touch anything to take over' : 'your turn · press play to go on';
  }

  #press(name: RegExp) {
    const b = [...this.box.querySelectorAll('button')].find((x) => name.test(label(x)));
    b?.click();
    return !!b;
  }

  async #loop(run: number) {
    const wait = async (ms: number) => {
      const end = performance.now() + ms;
      while (performance.now() < end) {
        await new Promise((r) => setTimeout(r, Math.min(80, Math.max(0, end - performance.now()))));
        if (this.#run !== run) throw new Stopped();
      }
    };
    try {
      await wait(500);
      if (this.#own) {
        for (;;) {
          this.#press(/play/i);
          do await wait(300); while ([...this.box.querySelectorAll('button')].some((b) => /pause/i.test(label(b))));
          await wait(3500);
        }
      }
      for (;; this.#at = (this.#at + 1) % this.#acts.length) await this.#act(this.#acts[this.#at], wait);
    } catch (e) {
      if (!(e instanceof Stopped)) throw e;
    }
  }

  async #act(a: Act, wait: (ms: number) => Promise<void>) {
    if ('click' in a) {
      for (let i = 0; i < (a.times ?? 1); i++) { const b = this.button(a.click, a.nth); this.#show(b); b?.click(); await wait(a.ms ?? 1800); }
    } else if ('until' in a) {
      for (let i = 0; i < 60; i++) {
        const b = this.button(a.until);
        if (!b || b.disabled) break;
        this.#show(b); b.click();
        await wait(a.ms ?? 1500);
      }
      await wait(1200);
    } else if ('check' in a) {
      const c = this.box.querySelectorAll<HTMLInputElement>('input[type=checkbox]')[a.check];
      this.#show(c?.closest('label')); c?.click();
      await wait(a.ms ?? 1800);
    } else if ('stops' in a) {
      for (const v of a.at) { this.#set(a.stops, v); await wait(a.ms ?? 1600); }
    } else {
      const r = this.range(a.slide);
      if (!r) return console.warn(`${this.#name}: the tour found no slider ${a.slide}`);
      const from = +r.value, to = a.to === 'min' ? +r.min : a.to === 'max' ? +r.max : a.to, ms = a.ms ?? 1800, start = performance.now();
      for (let k = 0; k < 1;) {
        k = Math.min(1, (performance.now() - start) / ms);
        this.#set(a.slide, from + (to - from) * (k * k * (3 - 2 * k)));
        await new Promise(requestAnimationFrame);
        await wait(1);
      }
      await wait(1100);
    }
  }

  button(name: string, nth = 0) {
    const all = [...this.box.querySelectorAll('button')], same = all.filter((b) => label(b) === name);
    const b = (same.length ? same : all.filter((x) => label(x).toLowerCase().startsWith(name.toLowerCase())))[nth];
    if (!b) console.warn(`${this.#name}: the tour found no button "${name}"`);
    return b;
  }

  range(n: number) { return this.box.querySelectorAll<HTMLInputElement>('input[type=range]')[n]; }

  #set(n: number, value: number) {
    const r = this.range(n), before = r?.value;
    if (!r) return console.warn(`${this.#name}: the tour found no slider ${n}`);
    setValue.call(r, String(value));                  // the browser rounds it to a step of the slider
    if (r.value !== before) r.dispatchEvent(new Event('input', { bubbles: true }));
  }

  /** A short ring around the control that was just used, so the reader can see what changed. */
  #show(e?: Element | null) {
    e?.animate([{ boxShadow: '0 0 0 3px var(--highlight)' }, { boxShadow: '0 0 0 3px var(--highlight)', offset: 0.6 }, { boxShadow: '0 0 0 3px transparent' }], 900);
  }

  destroy() { this.#off.abort(); this.#io?.disconnect(); this.#run = 0; }
}
