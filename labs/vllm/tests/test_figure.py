"""The website's step-through figure, run in Node with a tiny stand-in for the page. Skipped if Node is missing."""
import shutil
import subprocess
import unittest

from helpers import lab

SCRIPT = """
class E {
  constructor(tag) { this.tag = tag; this.kids = []; this.className = ''; this.attrs = {}; this.style = { setProperty() {} }; }
  append(...k) { this.kids.push(...k); }
  replaceChildren(...k) { this.kids = k; }
  setAttribute(k, v) { this.attrs[k] = v; }
  contains() { return false; }
  get childElementCount() { return this.kids.filter((k) => k instanceof E).length; }
  focus() { document.activeElement = this; }
  get textContent() { return this.kids.map((k) => (typeof k === 'string' ? k : k.textContent)).join(''); }
  set textContent(t) { this.kids = [t]; }
  all() { return [this, ...this.kids.flatMap((k) => (k instanceof E ? k.all() : []))]; }
  querySelector(q) { const c = q.split(' ')[0].slice(1); const box = this.all().find((e) => e.className.split(' ').includes(c));
    return q.includes(' ') ? box?.kids[0] ?? null : box ?? null; }
}
globalThis.matchMedia = () => ({ matches: false });
globalThis.IntersectionObserver = class { observe() {} disconnect() {} };
globalThis.document = { createElement: (t) => new E(t), activeElement: null };
const { mount } = await import(process.argv[1]);
const step = (n, ask = null) => ({ call: `call ${n}`, say: `text ${n}`, fn: '', ran: [], ask, state: {}, show: { name: 'f', file: 'x', depth: 0 } });
const ask = (q) => ({ q, options: ['wrong', 'right'], answer: 1, no: 'think' });
const root = new E('div');
mount(root, { kind: 'calls', plan: {}, steps: [step(0), step(1), step(2, ask('Q2?')), step(3, ask('Q3?'))] });
const next = root.querySelector('.v-primary'), text = () => root.querySelector('.v-say').textContent;
const options = () => root.querySelector('.v-options').kids;
const log = [text()];
next.onclick(); log.push(text());                 // step 1 is readable, although a question comes next
next.onclick(); log.push(text());                 // now the question
options()[0].onclick(); log.push(text());
options()[1].onclick(); log.push(text());         // the explanation is readable, although another question comes next
next.onclick(); log.push(text());
options()[1].onclick(); log.push(text(), String(next.disabled));
console.log(log.join('\\n'));
"""


ODD = SCRIPT.split("const { mount }")[0] + """
const { draw, why } = await import(process.argv[1].replace('figure.js', 'pictures.js'));
const show = { budget: 12, blocks: 4, history: [{ tokens: { A: 1, B: 7 }, preempted: [] }], title: '', priorities: {} };
const base = { tokens: { A: 1, B: 7 }, running: ['A'], waiting: [], preempted: [], free: 1, done: [], progress: { A: [1, 1] }, times_preempted: {} };
const step = (s) => ({ call: 'c', say: 's', state: { ...base, ...s }, show });
const all = (s, want) => { const d = new E('div'); d.append(...draw('sched', step(s), { want: want && step(want), own: true })); return d; };
const labels = all({}).all().map((e) => e.attrs['aria-label']).filter(Boolean);
console.log(labels.join(';'));
console.log(all({ free: 6 }, {}).textContent.includes('-2'));
console.log(why('sched', step({ done: ['A'] }), step({})));
const nothing = all({ tokens: {} }, {});
console.log(nothing.all().filter((e) => e.textContent === '✕ yours').length);
all({ tokens: { Q: -3, A: 99 }, running: ['Q', undefined], progress: {} }, {});
console.log('survived');
"""


@unittest.skipUnless(shutil.which("node"), "needs Node")
class OddStatesTest(unittest.TestCase):
    def test_scheduler_picture(self):
        p = subprocess.run(["node", "--input-type=module", "-e", ODD, str(lab.HERE / "viewer" / "figure.js")], capture_output=True, text=True, timeout=30)
        self.assertEqual(p.stderr, "")
        labels, negative, sentence, twice, survived = p.stdout.splitlines()
        self.assertIn("step 1: A 1 token, B 7 tokens, 4 unused", labels)
        self.assertEqual(negative, "false")
        self.assertIn("finished", sentence)
        self.assertEqual(twice, "1")
        self.assertEqual(survived, "survived")


@unittest.skipUnless(shutil.which("node"), "needs Node")
class FigureTest(unittest.TestCase):
    def test_every_step_can_be_read_before_and_after_a_question(self):
        p = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, str(lab.HERE / "viewer" / "figure.js")],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.stderr, "")
        out = p.stdout.splitlines()
        self.assertIn("text 1", out[1])
        self.assertIn("Q2?", out[2])
        self.assertIn("Not that one. think", out[3])
        self.assertIn("Correct. text 2", out[4])
        self.assertIn("Q3?", out[5])
        self.assertIn("Correct. text 3", out[6])
        self.assertEqual(out[7], "true")


if __name__ == "__main__":
    unittest.main()
