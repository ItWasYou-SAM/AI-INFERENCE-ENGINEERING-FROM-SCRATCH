import { useMemo, useState } from 'react';

/**
 * 11.6: step through decoding under a token mask.
 * Grammar: {"name":"<a-z>{1,10}","age":<0-9>{1,3}}  — a sequence of literal and character-class segments.
 * The length caps keep every masked run finite: the stand-in model never chooses to stop on its own.
 * The "model" is a fixed pseudo-random scorer that knows nothing about JSON.
 */
type Seg = { lit: string } | { cls: RegExp; label: string; max: number };
const SEGS: Seg[] = [
  { lit: '{"name":"' },
  { cls: /[a-z]/, label: 'a name, a–z, up to 10 letters', max: 10 },
  { lit: '","age":' },
  { cls: /[0-9]/, label: 'an age, up to 3 digits', max: 3 },
  { lit: '}' },
];

// state: segment index, offset into a literal, or count of class characters so far
type St = { seg: number; off: number; n: number } | null;
const START: St = { seg: 0, off: 0, n: 0 };

function step(s: St, ch: string): St {
  if (!s) return null;
  let { seg, off, n } = s;
  for (;;) {
    if (seg >= SEGS.length) return null;
    const g = SEGS[seg];
    if ('lit' in g) {
      if (g.lit[off] === ch) return off + 1 === g.lit.length ? { seg: seg + 1, off: 0, n: 0 } : { seg, off: off + 1, n };
      return null;
    }
    if (g.cls.test(ch) && n < g.max) return { seg, off: 0, n: n + 1 };
    if (n === 0) return null; // a class needs at least one character
    seg += 1; off = 0; n = 0; // leave the class and try the next segment
  }
}
const walk = (s: St, t: string) => [...t].reduce<St>((a, ch) => step(a, ch), s);
const done = (s: St) => !!s && (s.seg === SEGS.length);

const VOCAB = [
  '{', '{"', '{"name', '"', '":', '":"', '","', '",', '"age', 'age', 'name', '"name":"', ' ', '\n', '}', '"}', ',',
  'ada', 'lo', 'vel', 'ace', 'Ada', ' Lovelace', 'ce', 'la', 'NAME', '3', '36', '7', '07', '-1', 'null', 'true', '..', '<eos>',
];
const EOS = VOCAB.length - 1;

function describe(s: St) {
  if (!s) return 'invalid';
  if (done(s)) return 'complete: only <eos> is allowed';
  const g = SEGS[s.seg];
  if ('lit' in g) return `inside the literal ${JSON.stringify(g.lit)}, ${s.off} of ${g.lit.length} characters matched`;
  return s.n === 0 ? `expecting ${g.label}` : `inside ${g.label} (${s.n} so far): more, or the next literal`;
}

// deterministic per-step scores: a hash of (step, token)
function scores(stepNo: number) {
  return VOCAB.map((t, i) => {
    let h = (stepNo + 1) * 2654435761 ^ (i * 40503);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    const noise = ((h >>> 0) % 1000) / 1000;
    const bias = /[A-Z\n ]|null|true|-1|\.\./.test(t) ? 0.35 : 0; // this "model" likes prose and capitals
    return noise + bias;
  });
}

export default function GrammarMask() {
  const [masked, setMasked] = useState(true);
  const [picks, setPicks] = useState<number[]>([]);

  const { text, state, failed } = useMemo(() => {
    let s: St = START, text = '', failed = false;
    for (const p of picks) {
      if (p === EOS) break;
      text += VOCAB[p];
      s = walk(s, VOCAB[p]);
      if (!s) failed = true;
    }
    return { text, state: s, failed };
  }, [picks]);

  const ended = picks.length > 0 && picks[picks.length - 1] === EOS;
  const allowed = VOCAB.map((t, i) => (i === EOS ? done(state) : !!walk(state, t)));
  const sc = scores(picks.length);
  const choice = (() => {
    let best = -1;
    VOCAB.forEach((_, i) => {
      if (masked && !allowed[i]) return;
      if (best < 0 || sc[i] > sc[best]) best = i;
    });
    return best;
  })();
  const nAllowed = allowed.filter(Boolean).length;
  const btn = 'rounded-md border px-2.5 py-1 font-mono text-xs transition-colors';

  return (
    <div className="not-prose text-ink">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button type="button" aria-pressed={masked} onClick={() => { setMasked(true); setPicks([]); }}
          className={`${btn} ${masked ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>mask on</button>
        <button type="button" aria-pressed={!masked} onClick={() => { setMasked(false); setPicks([]); }}
          className={`${btn} ${!masked ? 'border-ink bg-ink text-paper' : 'border-rule text-ink-soft hover:text-ink'}`}>mask off</button>
        <span className="mx-2 h-5 border-l border-rule" />
        <button type="button" disabled={ended || failed || choice < 0} onClick={() => setPicks([...picks, choice])}
          className={`${btn} border-blue text-blue disabled:opacity-40`}>next token →</button>
        <button type="button" disabled={ended || failed} onClick={() => {
          const out = [...picks];
          for (let k = 0; k < 80; k++) {
            let s: St = START;
            for (const p of out) if (p !== EOS) s = walk(s, VOCAB[p]);
            if (!s || out[out.length - 1] === EOS) break;
            const sck = scores(out.length);
            let best = -1;
            VOCAB.forEach((t, i) => {
              const ok = i === EOS ? done(s) : !!walk(s, t);
              if (masked && !ok) return;
              if (best < 0 || sck[i] > sck[best]) best = i;
            });
            out.push(best);
            if (!masked && best !== EOS && !walk(s, VOCAB[best])) break;
          }
          setPicks(out);
        }} className={`${btn} border-rule text-ink-soft hover:text-ink disabled:opacity-40`}>run to end</button>
        <button type="button" onClick={() => setPicks([])} className={`${btn} border-rule text-ink-soft hover:text-ink`}>reset</button>
      </div>

      <div className={`mb-3 min-h-[3rem] rounded-md border p-3 font-mono text-sm break-all ${failed ? 'border-red bg-red/5' : 'border-rule bg-paper'}`}>
        {picks.filter((p) => p !== EOS).map((p, k) => {
          const before = picks.slice(0, k).reduce<St>((s, q) => (q === EOS ? s : walk(s, VOCAB[q])), START);
          const bad = !walk(before, VOCAB[p]);
          return (
            <span key={k} className={`rounded-sm px-[1px] ${k % 2 ? 'bg-blue/10' : 'bg-amber/15'} ${bad ? 'text-red underline decoration-wavy' : ''}`}>
              {VOCAB[p].replace(/\n/g, '⏎').replace(/ /g, '·')}
            </span>
          );
        })}
        {ended && <span className="text-ink-faint"> ⟨eos⟩</span>}
        {!picks.length && <span className="text-ink-faint">(nothing generated yet)</span>}
      </div>
      <p className="mb-3 font-mono text-xs text-ink-soft">
        grammar state: <b className={failed ? 'text-red' : 'text-ink'}>{failed ? 'invalid: no completion can ever parse' : describe(state)}</b>
        {ended && !failed && <span className="text-green"> · parses</span>}
      </p>

      <p className="eyebrow mb-2">vocabulary at this step: {masked ? `${nAllowed} of ${VOCAB.length} allowed` : 'no mask: every token allowed'}</p>
      <div className="flex flex-wrap gap-1.5">
        {VOCAB.map((t, i) => {
          const ok = allowed[i];
          const isChoice = i === choice && !ended && !failed;
          return (
            <span key={i}
              className={`rounded border px-1.5 py-0.5 font-mono text-[0.7rem] transition-colors ${isChoice ? 'border-blue bg-blue text-paper' : ok ? 'border-blue/50 text-ink' : masked ? 'border-rule text-ink-faint line-through opacity-50' : 'border-red/40 text-red/80'}`}
              title={`score ${sc[i].toFixed(2)}`}>
              {t.replace(/\n/g, '⏎').replace(/ /g, '·')}
            </span>
          );
        })}
      </div>
      <p className="mt-3 text-sm text-ink-soft">
        The stand-in model scores tokens at random and likes capitals, spaces and newlines. With the mask on, only tokens that keep a
        valid completion possible can win, and every run parses. With the mask off, the same model goes wrong within a few tokens. Tokens
        like <code>","</code> cross from one part of the grammar into the next, which is why masks are computed by walking each token's
        characters.
      </p>
    </div>
  );
}
