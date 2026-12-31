"""For maintainers: prove that the stages are worth trusting.

    python verify.py          every stage and every bug
    python verify.py 3 b1     only these
    python verify.py --record write the website's figures again, from vLLM's own code

For each stage: vLLM's own code passes every test, blanking each function alone makes at least one test fail, and our
simple answer in answers/ passes. For each bug: the hidden test fails with the bug and passes with vLLM's fix, and so does
our own, different fix. Fixes that only look right must fail. It also checks that the website's figures still show what vLLM does. Runs in throwaway copies, so your own files are never touched.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Semaphore

import bugs
import examples
import lab
from blank import blank, blank_block, function_source, marked, put, put_block, replace_in


SLOTS = Semaphore(4)                                   # every run loads vLLM, which takes about 1 GB of memory


def run_tests(*args, **kw):
    with SLOTS:
        return lab.run_tests(*args, **kw)


def simple_answer(track: dict, stage: str, on_top_of: dict[str, str] | None = None) -> dict[str, str]:
    """Our own short answer, put into vLLM's files (or into files that already hold other answers)."""
    answers, out = (lab.HERE / "answers" / f"stage_{stage}.py").read_text(), dict(on_top_of or {})
    for f, names in lab.stage_files(track, stage).items():
        out.setdefault(f, lab.released(track, f))
        for name in names:
            out[f] = put(out[f], name, function_source(answers, name))
        for b in lab.stage_blocks(track, stage, f):
            out[f] = put_block(out[f], b, marked(answers, b, stage))
    return out


def verify_together(track: dict, stage: str) -> tuple[bool, list[str]]:
    """Stage 10: all simple answers in one vLLM, with the tests of all stages."""
    s, sources, tests = lab.get_stage(track, stage), {}, set()
    for n, other in track["stages"].items():
        if n != stage:
            sources = simple_answer(track, n, sources)
            tests |= {t if "::" in t else f"{other['test_file']}::{t}" for t in other["tests"]}
    with lab.scratch_vllm(track) as root:
        for f, text in sources.items():
            (root / f).write_text(text)
        r = run_tests("", sorted(tests), tests_root=root, limit=600)
    result = f"{r.passed} of {r.passed + len(r.failed)} pass, {r.seconds:.0f} s"
    return not r.failed, [f"Stage {stage}: {s['title']}", f"  {'all simple answers together':<58} {'PROBLEM: ' if r.failed else ''}{result} {' '.join(r.failed)}"]


def verify(track: dict, stage: str) -> tuple[bool, list[str]]:
    if lab.get_stage(track, stage).get("combine"):
        return verify_together(track, stage)
    s, files = lab.get_stage(track, stage), lab.stage_files(track, stage)
    good, lines = True, [f"Stage {stage}: {s['title']}"]

    def note(what: str, ok: bool, result: str):
        nonlocal good
        good &= ok
        lines.append(f"  {what:<58} {result if ok else 'PROBLEM: ' + result}")

    with lab.scratch_vllm(track) as root:
        def write(sources):
            for f in files:
                (root / f).write_text(sources[f])

        released = {f: lab.released(track, f) for f in files}
        r = run_tests(s["test_file"], s["tests"], tests_root=root)
        note("vLLM as released", not r.failed, f"{r.passed} of {r.passed + len(r.failed)} pass, {r.seconds:.0f} s")
        write(simple_answer(track, stage))
        r = run_tests(s["test_file"], s["tests"], tests_root=root)
        note("our simple answer", not r.failed, ", ".join(r.failed) or f"passes, {r.seconds:.0f} s")
        for f, names in files.items():
            alone = [(n, blank(released[f], [n], stage)) for n in names]
            alone += [(f"'{b['name']}'", blank_block(released[f], b, stage)) for b in lab.stage_blocks(track, stage, f)]
            for name, text in alone:
                write({**released, f: text})
                r = run_tests(s["test_file"], s["tests"], stop_early=True, tests_root=root)
                note(f"blank {name}", bool(r.failed), f"caught by {next(iter(r.failed))}" if r.failed else "not caught")
    return good, lines


def verify_bug(track: dict, bug: str) -> tuple[bool, list[str]]:
    b, good = bugs.get_bug(bug), True
    lines = [f"Bug {bug}: {b['title']}"]
    broken, fixed = bugs.broken(track, bug), bugs.fixed(track, bug)
    ours = bugs.edited(broken, b["answer"])

    def note(what: str, ok: bool, result: str):
        nonlocal good
        good &= ok
        lines.append(f"  {what:<58} {result if ok else 'PROBLEM: ' + result}")

    right = lab.record_sources(bug, fixed)
    for name, sources, differs in (("the example shows the bug", broken, True), ("the example matches with our own fix", ours, False)):
        at = lab.first_difference(right, lab.record_sources(bug, sources))
        note(name, (at is not None) == differs, f"step {at}" if at is not None else "no difference")

    def play(job):
        name, sources, with_area, passes = job
        with lab.scratch_vllm(track) as root:
            for f, text in sources.items():
                (root / f).write_text(text)
            r = run_tests("", [*bugs.add_tests(root, bug), *(bugs.area_tests(track, bug) if with_area else [])], tests_root=root, limit=300)
        why = next(iter(r.failed.values()), "").strip().splitlines()
        good = not r.failed if passes else any("assert" in w for w in r.failed.values())      # a crash would prove nothing
        return name, good, f"{r.passed} of {r.passed + len(r.failed)} pass" + (f" ({why[0][:90]})" if why else "")

    def play_wrong(w):
        with lab.scratch_vllm(track) as root:
            for f, text in bugs.edited(broken, w["edits"]).items():
                (root / f).write_text(text)
            r = run_tests("", [*bugs.add_tests(root, bug), *bugs.area_tests(track, bug)], tests_root=root, stop_early=True, limit=300)
        return f"wrong fix: {w['name']}", bool(r.failed), f"caught by {next(iter(r.failed))}" if r.failed else "not caught"

    with ThreadPoolExecutor(3) as pool:
        for result in pool.map(play, [("hidden test, with the bug", broken, False, False), ("hidden test, with vLLM's fix", fixed, False, True),
                                      ("hidden test and tests around it, with our own fix", ours, True, True)]):
            note(*result)
        for result in pool.map(play_wrong, b["wrong"]):
            note(*result)
    return good, lines


FIGURES = lab.HERE.parents[1] / "src" / "data" / "vllm"


def figure(track: dict, stage: str) -> str:
    """The recording behind the website's figure for a stage, as JSON text."""
    if stage in bugs.load_bugs():
        sources = bugs.fixed(track, stage)
    else:
        sources = {f: lab.released(track, f) for f in (lab.stage_files(track, stage) if stage in track["stages"] else {})}
    trace = lab.record_sources(stage, sources)
    if trace["error"]:
        raise SystemExit(f"Stage {stage}: the example does not run on vLLM's own code: {trace['error']}")
    used = {s["fn"] for s in trace["steps"]} - {""}
    data = {"vllm": track["vllm"]["tag"], "kind": examples.KIND[stage],
            "plan": {fn: words for fn, words in examples.PLAN.items() if fn in used}, "steps": trace["steps"]}
    return json.dumps(data, indent=1) + "\n"


# Mistakes shown on the track's overview page: (name, what was forgotten, stage, file, function, vLLM's line, the wrong line)
UTILS, POOL = "vllm/v1/core/kv_cache_utils.py", "vllm/v1/core/block_pool.py"
MISTAKES = [
    ("Forgot the parent", "The hash of block 2 does not include the hash of block 1.", "2", UTILS, "hash_block_tokens",
     "(parent_block_hash, curr_block_token_ids_tuple", "(NONE_HASH, curr_block_token_ids_tuple"),
    ("Forgot a link", "A block leaves the queue, but only one of its two neighbours is updated.", "3", UTILS,
     "FreeKVCacheBlockQueue.remove", "next_block.prev_free_block = prev_block", "pass"),
    ("Forgot to count", "A second request shares a block, but the block's counter stays the same.", "4", POOL,
     "BlockPool.touch", "block.ref_cnt += 1", "pass"),
]


def mistakes(track: dict) -> str:
    """What the live view says about each mistake: the first step that differs, on vLLM's code and on the wrong code."""
    out = []
    for name, about, stage, file, fn, right, wrong in MISTAKES:
        source = lab.released(track, file)
        ref, mine = (lab.record_sources(stage, {file: text}) for text in (source, replace_in(source, fn, right, wrong)))
        at = lab.first_difference(ref, mine)
        if not at or at >= len(mine["steps"]):
            raise SystemExit(f"The mistake '{name}' no longer shows a picture.")
        out.append({"name": name, "about": about, "stage": stage, "kind": examples.KIND[stage], "at": at,
                    "steps": len(ref["steps"]), "mine": mine["steps"][at], "want": ref["steps"][at], "prev": mine["steps"][at - 1]})
    return json.dumps(out, indent=1) + "\n"


def main(stages: list[str]) -> int:
    track, all_bugs, good = lab.load_track(), bugs.load_bugs(), True
    if stages == ["--record"]:
        FIGURES.mkdir(parents=True, exist_ok=True)
        for n in examples.KIND:
            (FIGURES / f"stage-{n}.json").write_text(figure(track, n))
            print(f"wrote src/data/vllm/stage-{n}.json")
        (FIGURES / "mistakes.json").write_text(mistakes(track))
        print("wrote src/data/vllm/mistakes.json")
        return 0
    for n in stages or examples.KIND:
        file = FIGURES / f"stage-{n}.json"
        ok = file.exists() and file.read_text() == figure(track, n)
        good &= ok
        print(f"Figure {n}: {'up to date' if ok else 'PROBLEM: out of date. Run python verify.py --record'}", flush=True)
    if not stages:
        file = FIGURES / "mistakes.json"
        ok = file.exists() and file.read_text() == mistakes(track)
        good &= ok
        print(f"Mistakes: {'up to date' if ok else 'PROBLEM: out of date. Run python verify.py --record'}", flush=True)
    with ThreadPoolExecutor(4) as pool:            # each stage and each bug has its own copy
        for ok, lines in pool.map(lambda n: (verify_bug if n in all_bugs else verify)(track, n), stages or [*track["stages"], *all_bugs]):
            good &= ok
            print("\n".join(lines), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
