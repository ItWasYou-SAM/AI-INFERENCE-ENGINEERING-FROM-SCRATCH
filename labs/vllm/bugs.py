"""Real vLLM bugs to find and fix: 'python lab.py start b1' and so on. lab.py calls this file; do not run it yourself.

The bugs are described in bugs.toml. Most were fixed before our release, so we put them back with a few small edits.
b4 is still in the release. For that one, the fixed version is the release plus the merged pull request, which is
downloaded once. You get the broken version, and the original fix stays hidden until you pass.
"""
import ast
import difflib
import os
import shutil
import subprocess
import textwrap
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import lab
from blank import put, replace_in

BUGS = lab.HERE / "bugs"


def load_bugs() -> dict:
    return tomllib.loads((lab.HERE / "bugs.toml").read_text())


def get_bug(bug: str) -> dict:
    bugs = load_bugs()
    if bug not in bugs:
        raise SystemExit(f"There is no bug {bug}. Bugs: {', '.join(bugs)}.")
    return bugs[bug]


def my_test(bug: str) -> str:
    return f"tests/v1/core/test_my_{bug}.py"


# --------------------------------------------------------------------------------------- the broken and the fixed vLLM
def edited(sources: dict[str, str], edits: list[dict]) -> dict[str, str]:
    out = dict(sources)
    for e in edits:
        out[e["file"]] = replace_in(out[e["file"]], e["within"], e["old"], e["new"])
    return out


def broken(track: dict, bug: str) -> dict[str, str]:
    b = get_bug(bug)
    return edited({f: lab.released(track, f) for f in b["files"]}, b.get("edits", []))


def fixed(track: dict, bug: str) -> dict[str, str]:
    b = get_bug(bug)
    sources = {f: lab.released(track, f) for f in b["files"]}
    if not b.get("in_release"):
        return sources
    saved = lab.WORK / "fixes" / f"{b['fix']}.diff"
    if not saved.exists():
        change, _ = lab.split_diff(lab.download(f"https://github.com/{track['vllm']['repo']}/pull/{b['fix']}.diff"))
        saved.parent.mkdir(exist_ok=True)
        saved.write_text(change)
    with lab.scratch_folder() as d:
        for f, text in sources.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        # this folder sits inside the course's own git repository, so tell git not to look for that one
        lab.run(["git", "apply", saved.resolve()], cwd=d, env={**lab.ENV, "GIT_CEILING_DIRECTORIES": str(lab.WORK)}, capture_output=True, text=True)
        return {f: (d / f).read_text() for f in sources}


def change(before: dict[str, str], after: dict[str, str]) -> str:
    return "".join(line for f in before for line in difflib.unified_diff(
        before[f].splitlines(keepends=True), after[f].splitlines(keepends=True), f"broken/{f}", f"fixed/{f}"))


# ---------------------------------------------------------------------------------------------------------- start
def make_branch(track: dict, branch: str, message: str, files: dict[str, str]):
    """A new branch with the release and these files. It touches none of the learner's files, so it may stop at any moment.

    Its one commit has no parent. Otherwise 'git show' would print the bug."""
    with lab.scratch_folder() as d:
        env = {**lab.ENV, "GIT_INDEX_FILE": str(d.resolve() / "index")}

        def git(*args, text=None):
            return lab.run(["git", "-C", lab.CLONE, *args], env=env, input=text, capture_output=True, text=True).stdout.strip()

        git("read-tree", track["vllm"]["tag"])
        for f, text in files.items():
            git("update-index", "--add", "--cacheinfo", f"100644,{git('hash-object', '-w', '--stdin', text=text)},{f}")
        commit = git("-c", "user.name=lab", "-c", "user.email=lab@localhost", "-c", "commit.gpgsign=false", "commit-tree", "-m", message, git("write-tree"))
        git("update-ref", f"refs/heads/{branch}", commit)


def start(track: dict, bug: str):
    b, branch, mine = get_bug(bug), f"bug-{bug}", lab.CLONE / my_test(bug)
    if lab.git("status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit(f"You have unsaved changes in {lab.CLONE}.\nPlease commit them there first, so nothing is lost.")
    if lab.git("branch", "--list", branch).strip():
        lab.keep_commits(track)
        lab.git("switch", "-q", branch)
        print(f"Back on bug {bug}. Your earlier work is still here.")
    else:
        if mine.exists():
            raise SystemExit(f"There is already a file {mine}. Move it somewhere else first.")
        sources = broken(track, bug)                               # everything that can fail comes first
        fixed(track, bug)
        for test in b["strip"]:                                    # vLLM's own test for this bug would give it away
            f, name = test.split("::")
            sources[f] = put(sources.get(f) or lab.released(track, f), name, "")
        sources[my_test(bug)] = (BUGS / f"test_{bug}_start.py").read_text()
        lab.keep_commits(track)
        make_branch(track, branch, f"Bug {bug}: start", sources)
        lab.git("switch", "-q", branch)
    print(f"Bug {bug}: {b['title']}\n\n{b['report'].strip()}\n\n{textwrap.fill('What should happen: ' + b['expect'], 130)}\n\n"
          f"1. Write a test that fails because of the bug, in\n     {mine}\n"
          f"2. Find the bug and fix it. It is somewhere in\n     {lab.CLONE / 'vllm/v1/core'}\n"
          f"'python lab.py check {bug}' says how far you are. 'python lab.py watch {bug}' shows an example.")


# ---------------------------------------------------------------------------------------------------------- check
def my_tests(bug: str) -> list[str]:
    """The names of the learner's tests, or a message that says why there are none."""
    f = lab.CLONE / my_test(bug)
    if not f.exists():
        raise SystemExit(f"Your test file is gone: {f}\nTo get the empty one back: git -C {lab.CLONE} checkout bug-{bug} -- {my_test(bug)}")
    try:
        tree = ast.parse(f.read_text())
    except SyntaxError as e:
        raise SystemExit(f"Python cannot read your test file: {e.msg} (line {e.lineno}).\n  {f}")
    places = [("", tree.body), *((f"{c.name}::", c.body) for c in tree.body if isinstance(c, ast.ClassDef) and c.name.startswith("Test"))]
    found = [(where + n.name, n) for where, body in places for n in body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]
    if waits := [name for name, n in found if isinstance(n, ast.AsyncFunctionDef)]:
        raise SystemExit(f"Write {waits[0]} without async. Nothing in this test has to wait.\n  {f}")
    names = [name for name, _ in found]
    if not names:
        raise SystemExit(f"There is no test yet. Write a function whose name starts with test_ in\n  {f}")
    return names


@contextmanager
def tests_only(track: dict):
    """vLLM's tests without vLLM, so that they run on the learner's copy."""
    with lab.scratch_folder() as d:
        root = d / "tests-copy"
        shutil.copytree(lab.PRISTINE, root)
        yield root


def add_tests(root: Path, bug: str) -> list[str]:
    """Copy the hidden test, and the learner's if there is one, next to vLLM's. Returns the names of the hidden ones."""
    hidden = []
    for t in get_bug(bug)["hidden"]:
        if "::" in t:
            hidden.append(t)
            continue
        to = root / "tests/v1/core" / Path(t).name
        to.parent.mkdir(parents=True, exist_ok=True)
        text = (BUGS / Path(t).name).read_text()
        to.write_text(text)
        hidden += [f"{to.relative_to(root)}::{n.name}" for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if (lab.CLONE / my_test(bug)).exists():
        (root / my_test(bug)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(lab.CLONE / my_test(bug), root / my_test(bug))
    return hidden


def area_tests(track: dict, bug: str) -> list[str]:
    stages = [track["stages"][n] for n in get_bug(bug)["also"]]
    return sorted({t if "::" in t else f"{s['test_file']}::{t}" for s in stages for t in s["tests"]})


def reason(r) -> str:
    name, why = next(iter(r.failed.items()))
    return f"    {name.split('::')[-1]}: {(why.strip().splitlines() or ['failed'])[0]}"


def check(track: dict, bug: str):
    get_bug(bug)
    if lab.git("branch", "--show-current").strip() != f"bug-{bug}":
        raise SystemExit(f"Run 'python lab.py start {bug}' first.")
    progress = lab.load_progress()
    progress["passed"] = [n for n in progress["passed"] if n != bug]             # saved first, in case something stops us
    lab.save_progress(progress)
    mine = [f"{my_test(bug)}::{n}" for n in my_tests(bug)]

    def on(sources):
        with lab.scratch_vllm(track) as root:
            for f, text in sources.items():
                (root / f).write_text(text)
            add_tests(root, bug)
            return lab.run_tests("", mine, tests_root=root, limit=240)       # Python compiles this whole copy of vLLM first

    print("Running your test on vLLM with the bug, and on vLLM without it. This takes a moment.", flush=True)
    with ThreadPoolExecutor(2) as pool:
        with_bug, without = pool.map(on, (broken(track, bug), fixed(track, bug)))
    blind = [t for t in mine if t.split("::")[-1] not in {n.split("::")[-1] for n in with_bug.failed}]
    if skipped := [t for t, why in without.failed.items() if why.startswith("skipped:")]:
        raise SystemExit(f"  ✕ {skipped[0].split('::')[-1]} was skipped, so it says nothing about the bug. It has to run.")
    if without.failed:
        raise SystemExit(f"  ✕ Your test also fails when the bug is fixed, so it fails for another reason:\n{reason(without)}")
    if len(blind) == len(mine):
        raise SystemExit("  ✕ Your test passes even though the bug is there. It has to fail until the bug is fixed.\n"
                         "    Read the report again: in what situation does it go wrong?")
    print("  ✓ Your test is good: it fails with the bug, and passes without it.", flush=True)
    with tests_only(track) as root, ThreadPoolExecutor(3) as pool:
        hidden, area = add_tests(root, bug), area_tests(track, bug)
        own, other, around = pool.map(lambda tests: lab.run_tests("", tests, tests_root=root, limit=max(120, 10 * len(tests))), (mine, hidden, area))
    if own.failed:
        raise SystemExit(f"  ✕ It still fails on your vLLM. Now find the bug and fix it.\n{reason(own)}\n"
                         f"    Stuck? python lab.py hint {bug}")
    print("  ✓ It passes on your vLLM.")
    if other.failed:
        raise SystemExit(f"  ✕ But your fix is not complete. Another test fails:\n{reason(other)}")
    print("  ✓ A hidden test for the same bug passes too.")
    if around.failed:
        raise SystemExit(f"  ✕ But your change breaks something else:\n{reason(around)}")
    print(f"  ✓ {around.passed} of vLLM's tests around it still pass.")
    progress["passed"] = sorted({*progress["passed"], bug})
    lab.save_progress(progress)
    print(f"Bug {bug} is fixed. Well done.\n  See how vLLM fixed it: python lab.py diff {bug}\n"
          f"  Keep your work: git -C {lab.CLONE} commit -am 'Bug {bug} fixed'")


# ---------------------------------------------------------------------------------------------------------- the rest
def hint(track: dict, bug: str):
    lab.show_hint(bug, f"bug {bug}", get_bug(bug)["hints"])


def solution(track: dict, bug: str, anyway: bool = False):
    b = get_bug(bug)
    lab.require_passed(bug, anyway, "solution")
    print(f"# vLLM's fix: https://github.com/{track['vllm']['repo']}/pull/{b['fix']} (Apache-2.0)\n{b.get('note', '')}{change(broken(track, bug), fixed(track, bug))}")


def diff(track: dict, bug: str, anyway: bool = False):
    get_bug(bug)
    lab.require_passed(bug, anyway, "diff")
    if lab.git("branch", "--show-current").strip() != f"bug-{bug}":
        raise SystemExit(f"Run 'python lab.py start {bug}' first.")
    first = lab.git("rev-list", "--max-parents=0", "HEAD").split()[-1]           # the commit that 'start' made
    print(f"# Your fix\n{lab.git('diff', first, '--', 'vllm') or 'You have not changed anything yet.'}\n")
    solution(track, bug, anyway)


def watch(track: dict, bug: str):
    b = get_bug(bug)
    lab.show_live(f"bug-{bug}", bug, f"Bug {bug}: {b['title']}", b["files"], fixed(track, bug))


def status(track: dict):
    passed = lab.load_progress()["passed"]
    for n, b in load_bugs().items():
        state = "fixed" if n in passed else "started" if lab.git("branch", "--list", f"bug-{n}").strip() else "not started"
        print(f"  Bug {n}    {state:<12} {b['title']}")


COMMANDS = {"start": start, "watch": watch, "check": check, "hint": hint, "diff": diff, "solution": solution}
