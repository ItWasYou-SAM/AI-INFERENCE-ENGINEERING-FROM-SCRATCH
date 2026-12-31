// The pictures of the vLLM stages. Used by the live view (index.html) and by the website (StageFigure.astro).
// Every text goes in through textContent, so nothing from a learner's file is ever read as HTML.

const COLOR = { A: 'var(--v-a)', B: 'var(--v-b)', C: 'var(--v-c)', D: 'var(--v-d)', E: 'var(--v-e)' };
const badge = (name) => { const b = el('span', 'v-req', name); b.style.setProperty('--c', COLOR[name] ?? 'var(--ink-soft)'); return b; };

export function el(tag, cls, ...kids) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...kids.filter((k) => k !== null && k !== undefined && k !== ''));
  return e;
}
const names = (...c) => c.filter(Boolean).join(' ');
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const requests = (n) => (n === 1 ? '1 request' : `${n} requests`);

/* ---- pool: a grid of blocks and the free queue (stages 4 and 5) ---- */
function freeQueue(state, want, title) {
  const row = el('div', names('v-queue', want && 'v-bad'));
  state.free.forEach((b, i) =>
    row.append(el('span', names(state.labels[b] && 'v-kept', want && want.free[i] !== b && 'v-wrong'), String(b), state.labels[b] ? el('small', '', state.labels[b]) : null)));
  if (!state.free.length) row.append(el('em', '', 'empty'));
  return [el('div', 'v-head', el('b', '', title), el('span', '', 'kept longest')), row];
}

function lookup(step, want) {
  const hit = step.state.hit ?? [];
  const row = el('div', 'v-lookup', el('span', 'v-lookname', `Prompt ${step.show.request}`));
  step.show.look.forEach((b, i) => {
    const found = hit[i] !== undefined;
    const wrong = want && want.state.hit[i] !== hit[i];
    row.append(el('div', names('v-look', found && 'v-found', wrong && 'v-wrong'),
      el('span', 'v-tokens', b.tokens.join(' ')), el('b', '', found ? `${wrong ? '✕' : '✓'} block ${hit[i]}` : want && want.state.hit[i] !== undefined ? `✕ need block ${want.state.hit[i]}` : b.note === 'found' ? '✕' : b.note)));
  });
  return row;
}

function pool(step, { prev, want, own }) {
  const { state, show } = step;
  const w = want?.state;
  const out = [];
  if (show.look) out.push(lookup(step, want));
  const grid = el('div', 'v-pool');
  for (const [b, n] of Object.entries(state.refs)) {
    const needs = w && w.refs[b] !== n ? w.refs[b] : null;
    const badLabel = w && (w.labels[b] ?? '') !== (state.labels[b] ?? '');
    const change = prev ? n - prev.state.refs[b] : 0;
    const box = el('div', names('v-block', n === 0 && state.free.includes(+b) && 'v-free', show.hot.includes(+b) && 'v-hot', (needs !== null || badLabel) && 'v-wrong'));
    if (state.labels[b]) box.append(el('span', 'v-tab', state.labels[b]));
    box.append(
      el('div', 'v-row', el('span', 'v-id', `#${b}`), el('span', 'v-who', ...show.used_by[b].map((r) => {
        const o = el('span', 'v-req', r);
        o.style.setProperty('--c', COLOR[r]);
        return o;
      }))),
      el('div', 'v-slots', ...[0, 1, 2, 3].map((i) => el('i', i < show.tokens[b] ? 'v-full' : ''))),
      el('div', 'v-row', el('span', 'v-refs', el('span', 'v-word', 'refs '), el('b', '', String(n))),
        el('span', 'v-note', needs !== null ? `need ${needs}` : badLabel ? 'label?' : change ? `${change > 0 ? '+' : '−'}${Math.abs(change)}` : '')));
    grid.append(box);
  }
  out.push(grid);
  const queueWrong = w && !same(w.free, state.free);
  if (queueWrong) out.push(...freeQueue(w, null, "vLLM's free queue"));
  out.push(...freeQueue(state, queueWrong ? w : null, `${queueWrong ? '✕ ' : ''}${own ? 'Your free queue' : 'Free queue'}: next out`));
  return out;
}

function whyPool(mine, ref) {
  const [m, r] = [mine.state, ref.state];
  if (r.hit && !same(r.hit, m.hit)) return `It should find ${r.hit.length ? `block ${r.hit.join(' and ')}` : 'nothing'} here, but yours finds ${m.hit?.length ? `block ${m.hit.join(' and ')}` : 'nothing'}.`;
  if (r.hit_tokens !== m.hit_tokens) return `It should report ${r.hit_tokens} tokens found, but yours says ${m.hit_tokens}.`;
  const b = Object.keys(r.refs).find((k) => r.refs[k] !== m.refs[k]);
  if (b) return `Block ${b} should be used by ${requests(r.refs[b])}, but your count says ${m.refs[b]}.`;
  const l = Object.keys(r.refs).find((k) => (r.labels[k] ?? '') !== (m.labels[k] ?? ''));
  if (l) return r.labels[l] ? `Block ${l} should still be labelled ${r.labels[l]}, but the label is gone.` : `Block ${l} should have no label now, but it still says ${m.labels[l]}.`;
  const extra = m.free.find((k) => !r.free.includes(k));
  if (extra !== undefined) return `Block ${extra} is in your free queue, but it should not be.`;
  const gone = r.free.find((k) => !m.free.includes(k));
  if (gone !== undefined) return `Block ${gone} should be in the free queue, but it is missing from yours.`;
  return 'Your free queue has the right blocks in the wrong order.';
}

/* ---- list: a doubly linked list (stage 3) ---- */
function links(ids, want, hot, title, arrow, ends) {
  const row = el('div', names('v-links', want && 'v-bad'), el('span', 'v-end', ends[0]));
  ids.forEach((b, i) => row.append(el('i', 'v-arrow', arrow), el('span', names('v-node', hot.includes(b) && 'v-hot', want && want[i] !== b && 'v-wrong'), b === 'broken' ? '✕ no link' : String(b))));
  if (ids.at(-1) !== 'broken') row.append(el('i', 'v-arrow', arrow), el('span', 'v-end', ends[1]));
  return [el('div', 'v-head', el('b', '', title)), row];
}

function list(step, { want, own }) {
  const { state, show } = step;
  const w = want?.state;
  const out = [];
  const your = own ? 'Your links' : 'Links';
  const badF = w && !same(w.forward, state.forward);
  const badB = w && !same(w.backward, state.backward);
  if (badF) out.push(...links(w.forward, null, [], "vLLM's links, forward", '→', ['head', 'tail']));
  out.push(...links(state.forward, badF ? w.forward : null, show.hot, `${badF ? '✕ ' : ''}${your}, forward`, '→', ['head', 'tail']));
  // drawn in the same left-to-right order, so a healthy list shows the same blocks twice
  const back = [...state.backward].reverse();
  if (badB) out.push(...links([...w.backward].reverse(), null, [], "vLLM's links, backward", '←', ['head', 'tail']));
  out.push(...links(back.filter((b) => b !== 'broken'), badB ? [...w.backward].reverse() : null, show.hot, `${badB ? '✕ ' : ''}${your}, backward${state.backward.at(-1) === 'broken' ? ' (a link is missing)' : ''}`, '←', ['head', 'tail']));
  const outside = el('div', 'v-out', el('b', '', 'Taken out: '), ...(state.out.length ? state.out.map((b) => el('span', names('v-node', show.hot.includes(b) && 'v-hot', state.links_left.includes(b) && 'v-wrong'), String(b))) : [el('em', '', 'none')]));
  out.push(outside, el('p', names('v-count', w && w.count !== state.count && 'v-wrong'), `num_free_blocks = ${state.count}${w && w.count !== state.count ? `, need ${w.count}` : ''}`));
  return out;
}

function whyList(mine, ref) {
  const [m, r] = [mine.state, ref.state];
  if (!same(r.out, m.out)) return `The blocks taken out should be ${r.out.join(', ') || 'none'}, but yours are ${m.out.join(', ') || 'none'}.`;
  if (!same(r.forward, m.forward)) return 'Going from the head to the tail, your queue has different blocks or a different order.';
  if (!same(r.backward, m.backward)) return 'Forward is right, but going back from the tail is not. One block still has an old prev_free_block.';
  if (r.count !== m.count) return `num_free_blocks should be ${r.count}, but yours is ${m.count}.`;
  return `Block ${m.links_left.join(' and ')} has left the queue, but still has links to it. Clear both of its links.`;
}

/* ---- chain: tokens cut into blocks, each with a hash (stage 2) ---- */
function chain(step, { want, own }) {
  const { state, show } = step;
  const first = new Map();                                   // which request had this hash first
  const out = [];
  for (const [name, words] of Object.entries(show.tokens)) {
    const hashes = state.hashes[name] ?? [];
    const wanted = want?.state.hashes[name];
    const row = el('div', 'v-chain', el('span', 'v-req', name));
    row.firstChild.style.setProperty('--c', COLOR[name]);
    const n = Math.max(Math.ceil(words.length / show.size), hashes.length);
    for (let i = 0; i < n; i++) {
      const part = words.slice(i * show.size, (i + 1) * show.size);
      const h = hashes[i];
      const bad = want && wanted?.[i] !== h;
      const shared = h && first.has(h) && first.get(h) !== name;
      if (h && !first.has(h)) first.set(h, name);
      const hot = show.hot.some(([r, k]) => r === name && k === i);
      const box = el('div', names('v-hash', part.length < show.size && 'v-free', hot && 'v-hot', bad && 'v-wrong', shared && 'v-shared'), el('div', 'v-words', ...[0, 1, 2, 3].map((k) => el('span', part[k] ? '' : 'v-gap', part[k] ?? '')))
        , el('code', '', h ?? (part.length < show.size ? 'not full' : 'no hash yet')), el('small', '', bad ? (wanted?.[i] ? `need ${wanted[i]}` : 'should have no hash') : shared ? `same as ${first.get(h)}` : ''));
      if (i) row.append(el('i', 'v-arrow', '→'));
      row.append(box);
    }
    out.push(row);
  }
  if (own && !show.numbered) out.push(el('p', 'v-count', 'Hashes are long. Only the first 6 characters are shown.'));
  return out;
}

function whyChain(mine, ref) {
  for (const [name, r] of Object.entries(ref.state.hashes)) {
    const m = mine.state.hashes[name] ?? [];
    if (m.length !== r.length) return `Request ${name} should have ${r.length} hash${r.length === 1 ? '' : 'es'} here, but yours has ${m.length}.`;
    const i = r.findIndex((h, k) => h !== m[k]);
    if (i >= 0) return `Block ${i + 1} of request ${name} has the wrong hash. Something is missing from what you hash, or in a different order.`;
  }
  return 'Your hashes differ from vLLM.';
}

/* ---- calls: a tour through vLLM's files (stage 1) ---- */
function calls(step, { steps, at }) {
  const list = el('ol', 'v-calls');
  steps.slice(0, at + 1).forEach((s, i) => {
    const li = el('li', i === at ? 'v-now' : '', el('span', 'v-fn', `${s.show.name}()`), s.show.stage ? el('span', 'v-stage', `stage ${s.show.stage}`) : null, el('span', 'v-file', s.show.file));
    li.style.setProperty('--depth', s.show.depth);
    list.append(li);
  });
  return [list];
}

/* ---- queues: the same requests in two queues (stage 6) ---- */
function queueRow(title, ids, want, step) {
  const row = el('div', names('v-line', want && 'v-bad'));
  ids.forEach((r, i) => row.append(el('span', names('v-ticket', step.show.hot.includes(r) && 'v-hot', want && want[i] !== r && 'v-wrong'), badge(r), el('small', '', `priority ${step.show.priorities[r]}`))));
  if (!ids.length) row.append(el('em', '', 'empty'));
  return [el('div', 'v-head', el('b', '', title), el('span', '', 'last')), row];
}

function queues(step, { want, own }) {
  const out = [];
  for (const [key, name] of [['fcfs', 'first come, first served'], ['priority', 'by priority']]) {
    const mine = step.state[key], ref = want?.state[key], bad = want && !same(mine, ref);
    if (bad) out.push(...queueRow(`vLLM's queue, ${name}: next out`, ref, null, step));
    out.push(...queueRow(`${bad ? '✕ ' : ''}${own ? 'Your queue' : 'Queue'}, ${name}: next out`, mine, bad ? ref : null, step));
    const taken = step.state.taken[key];
    if (taken.length) out.push(el('p', names('v-count', want && !same(taken, want.state.taken[key]) && 'v-wrong'), `Taken out: ${taken.join(', ')}`));
  }
  return out;
}

function whyQueues(mine, ref) {
  const [m, r] = [mine.state, ref.state];
  if (!same(m.answer, r.answer)) return `peek_request should give ${r.answer?.join(' and ')}, but yours gives ${m.answer?.join(' and ')}.`;
  for (const [key, name] of [['fcfs', 'first come, first served'], ['priority', 'priority']]) {
    if (!same(m.taken[key], r.taken[key])) return `The ${name} queue should have given ${r.taken[key].join(', ') || 'nothing'}, but yours gave ${m.taken[key].join(', ') || 'nothing'}.`;
    if (!same(m[key], r[key])) return `The ${name} queue should be ${r[key].join(', ') || 'empty'}, but yours is ${m[key].join(', ') || 'empty'}.`;
  }
  return 'Your queues differ from vLLM.';
}

/* ---- sched: one bar per step of the scheduler (stages 7 to 10) ---- */
function budgetBar(entry, budget, label, cls) {
  const bar = el('div', 'v-bar');
  let used = 0;
  const words = [];
  for (const [r, n] of Object.entries(entry.tokens)) {
    const part = el('span', 'v-part', el('b', '', r), n / budget > 0.12 ? ` ${n}` : '');
    part.style.setProperty('--c', COLOR[r] ?? 'var(--ink-soft)');
    part.style.flexGrow = String(Math.max(n, 0));
    words.push(`${r} ${n} token${n === 1 ? '' : 's'}`);
    used += n;
    bar.append(part);
  }
  if (budget > used) {
    const rest = el('span', 'v-rest', (budget - used) / budget > 0.25 ? 'unused' : '');
    rest.style.flexGrow = String(budget - used);
    bar.append(rest);
  }
  // short parts have no number in the picture, so the whole bar gets a text
  bar.setAttribute('role', 'img');
  bar.setAttribute('aria-label', `${label}: ${words.join(', ') || 'nobody'}${budget > used ? `, ${budget - used} unused` : ''}`);
  return el('div', names('v-step', cls), el('span', 'v-stepname', label), bar, el('span', names('v-used', used > budget && 'v-over'), `${used}/${budget}`));
}

function group(title, ids, want, step) {
  const box = el('div', names('v-group', want && 'v-wrong'), el('b', '', title));
  for (const r of ids) {
    const [done, all] = step.state.progress[r] ?? [0, 0];
    const line = el('span', 'v-member', badge(r), el('span', 'v-prog', `${done} of ${all}`));
    const pr = step.show.priorities[r];
    if (pr !== undefined) line.append(el('small', '', `priority ${pr}`));
    if (step.state.preempted.includes(r)) line.append(el('small', 'v-lost', 'preempted'));
    box.append(line);
  }
  if (!ids.length) box.append(el('em', '', 'nobody'));
  if (want) box.append(el('small', 'v-need', `vLLM: ${want.join(', ') || 'nobody'}`));
  return box;
}

function sched(step, { want, own }) {
  const { state, show } = step;
  const w = want?.state;
  const out = [];
  if (show.title) out.push(el('p', 'v-count v-title', show.title));
  const ran = Object.keys(state.tokens).length > 0 || state.preempted.length > 0 || (w && Object.keys(w.tokens).length > 0);
  const past = show.history.slice(0, show.history.length - (ran ? 1 : 0));
  const bars = el('div', 'v-bars');
  past.forEach((h, i) => bars.append(budgetBar(h, show.budget, `step ${i + 1}`, 'v-past')));
  if (past.length < show.history.length) {
    const wrong = w && !same(w.tokens, state.tokens);
    if (wrong) bars.append(budgetBar(w, show.budget, 'vLLM', ''));
    bars.append(budgetBar(state, show.budget, wrong ? '✕ yours' : `step ${show.history.length}`, wrong ? 'v-wrong' : 'v-now'));
  }
  if (bars.childElementCount) out.push(el('div', 'v-head', el('b', '', 'Tokens computed in each step'), el('span', '', `budget ${show.budget}`)), bars);
  const differs = (k) => (w && !same(w[k], state[k]) ? w[k] : null);
  out.push(el('div', 'v-groups', group(own ? 'Running, in yours' : 'Running', state.running, differs('running'), step), group('Waiting', state.waiting, differs('waiting'), step),
    group('Finished', state.done, differs('done'), step)));
  const memory = el('div', names('v-memory', differs('free') !== null && 'v-wrong'), el('b', '', 'Memory '));
  const cells = el('span', 'v-cells');
  if (show.blocks <= 12) for (let i = 0; i < show.blocks; i++) cells.append(el('i', i < show.blocks - state.free ? 'v-full' : ''));
  memory.append(cells, state.free > show.blocks ? ` ${state.free} blocks are free, but there are only ${show.blocks}` : ` ${show.blocks - state.free} of ${show.blocks} blocks in use${differs('free') !== null ? `, vLLM has ${show.blocks - w.free}` : ''}`);
  out.push(memory);
  return out;
}

function whySched(mine, ref) {
  const [m, r] = [mine.state, ref.state];
  const list = (a) => a.join(', ') || 'nobody';
  if (!same(m.preempted, r.preempted)) return `${list(r.preempted)} should lose its memory in this step, but in yours it is ${list(m.preempted)}.`;
  for (const k of new Set([...Object.keys(r.tokens), ...Object.keys(m.tokens)])) {
    if (r.tokens[k] !== m.tokens[k]) return `${k} should compute ${r.tokens[k] ?? 0} token${r.tokens[k] === 1 ? '' : 's'} in this step, but yours gives it ${m.tokens[k] ?? 0}.`;
  }
  if (!same(m.running, r.running)) return `The running requests should be ${list(r.running)}, but yours are ${list(m.running)}.`;
  if (!same(m.waiting, r.waiting)) return `The waiting requests should be ${list(r.waiting)}, but yours are ${list(m.waiting)}.`;
  for (const [k, [done]] of Object.entries(r.progress)) {
    if (m.progress[k]?.[0] !== done) return `${k} should have ${done} tokens computed, but yours has ${m.progress[k]?.[0]}.`;
  }
  if (!same(m.done, r.done)) return `The finished requests should be ${list(r.done)}, but yours are ${list(m.done)}.`;
  if (m.free !== r.free) return `${r.free} blocks should be free now, but yours has ${m.free}.`;
  return 'The number of preemptions is not the same as in vLLM.';
}

const KINDS = { pool: [pool, whyPool], list: [list, whyList], chain: [chain, whyChain], calls: [calls, () => ''], queues: [queues, whyQueues], sched: [sched, whySched] };

/** The picture of one step. `want` is vLLM's version of the same step, if the learner's differs from it. */
export const draw = (kind, step, options = {}) => KINDS[kind][0](step, options);
/** One sentence that says what is different. */
export const why = (kind, mine, ref) => KINDS[kind][1](mine, ref);
/** The short text of a step in the timeline. */
export const mark = (step, i) => step.show?.request || String(i || '·');
