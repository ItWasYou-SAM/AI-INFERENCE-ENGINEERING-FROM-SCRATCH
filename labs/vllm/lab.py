"""Rebuild parts of vLLM, and let vLLM's own tests check your work.

    python lab.py setup        download vLLM and install its CPU version (needs git and uv)
    python lab.py status       list the stages and show which ones you have passed

    python lab.py start 2      blank out the code for stage 2, ready for you to write
    python lab.py watch 2      see your code run next to vLLM's, updated on every save
    python lab.py check 2      grade your code with vLLM's own tests
    python lab.py hint 2       show one more hint
    python lab.py diff 2       compare your code with vLLM's, once you have passed
    python lab.py solution 2   show vLLM's code, once you have passed

    python lab.py start 10     put all the stages you passed together
    python lab.py run "Hi!"    let a small real model write, with your code inside vLLM

    python lab.py start b1     put a real vLLM bug back, ready for you to find
                               watch, check, hint, diff and solution work for b1 to b4 too

diff and solution also work before you pass if you add --anyway.
Everything is downloaded into .work/, next to this file. Delete that folder to undo setup.
Needs Linux and Python 3.11 or newer. Uses only the standard library.
"""
import atexit
import contextlib
import difflib
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    raise SystemExit("This needs Python 3.11 or newer.")

from blank import blank, blank_block, block_source, function_source, marked
from examples import KIND

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
CLONE = WORK / "vllm"                 # the learner's copy of vLLM
PRISTINE = WORK / "pristine"          # vLLM's original tests, used for grading
PY = WORK / "venv" / "bin" / "python"
NEED_GB = 6
MAX_TEST_DATA = 6 << 30               # bytes. vLLM's tests normally reserve under 3 GB
# vLLM reports usage by default. Learners' practice runs should not.
ENV = {**os.environ, "VLLM_NO_USAGE_STATS": "1"}
# If this is set, Python compiles all of vLLM again on every run, which takes far longer than the tests.
ENV.pop("PYTHONDONTWRITEBYTECODE", None)


def load_track() -> dict:
    return tomllib.loads((HERE / "track.toml").read_text())


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    """Run a command and stop with its name if it fails."""
    kw.setdefault("env", ENV)
    try:
        return subprocess.run([str(c) for c in cmd], check=True, **kw)
    except FileNotFoundError:
        raise SystemExit(f"'{cmd[0]}' is not installed. Install it and try again.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"This command failed: {' '.join(map(str, cmd))}\n{e.stderr or ''}".rstrip())


def download(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"GitHub answered with error {e.code}. Wait a few minutes and try again.\n{url}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"Could not reach {url}\nCheck your internet connection and try again. ({e})")


# ---------------------------------------------------------------------------------------------------------- setup
def free_gb() -> float:
    return shutil.disk_usage(WORK if WORK.exists() else HERE).free / 1e9


def size_gb(folder: Path) -> float:
    return sum(f.lstat().st_blocks * 512 for f in folder.rglob("*")) / 1e9 if folder.exists() else 0.0


def check_disk():
    need = NEED_GB - size_gb(WORK)                 # an earlier, interrupted setup may have done part of the work
    if free_gb() < need:
        raise SystemExit(f"Setup needs {NEED_GB} GB of free disk. {need:.1f} GB is still to come, "
                         f"and you have {free_gb():.1f} GB.")


def cpu_wheel_url(assets: list[dict], machine: str) -> str:
    """The release's prebuilt CPU package for this kind of computer."""
    for a in assets:
        if "+cpu-" in a["name"] and "manylinux" in a["name"] and a["name"].endswith(f"_{machine}.whl"):
            return a["browser_download_url"]
    raise SystemExit(f"vLLM has no prebuilt CPU package for Linux on {machine}.")


def ensure_clone(track: dict):
    if (CLONE / ".git" / "HEAD").exists():
        return
    if CLONE.exists():                             # finished once, so it may hold the learner's work
        raise SystemExit(f"{CLONE} looks damaged. Move it somewhere else, then run setup again.")
    partial = WORK / "vllm.partial"                # an unfinished download never holds anyone's work
    shutil.rmtree(partial, ignore_errors=True)
    WORK.mkdir(exist_ok=True)
    v = track["vllm"]
    run(["git", "-c", "advice.detachedHead=false", "clone", "--depth", "1", "--progress", "--branch", v["tag"],
         f"https://github.com/{v['repo']}.git", partial])
    partial.rename(CLONE)


def ensure_install(track: dict):
    """Install vLLM so that it runs the files in CLONE, with the release's prebuilt binaries: no compiler."""
    v, done = track["vllm"], WORK / "installed"
    if done.exists() and done.read_text() == v["tag"]:
        return
    if not PY.exists():
        run(["uv", "venv", "--python", v["python"], "--clear", WORK / "venv"])
    api = f"https://api.github.com/repos/{v['repo']}/releases/tags/{v['tag']}"
    url = cpu_wheel_url(json.loads(download(api))["assets"], platform.machine())
    env = {**ENV, "VLLM_USE_PRECOMPILED": "1", "VLLM_PRECOMPILED_WHEEL_VARIANT": "cpu", "VLLM_TARGET_DEVICE": "cpu",
           "VLLM_PRECOMPILED_WHEEL_LOCATION": url}
    run(["uv", "pip", "install", "--python", PY, "-e", CLONE, "--torch-backend", "cpu"], env=env)
    run(["uv", "pip", "install", "--python", PY, *v["test_deps"]])
    done.write_text(v["tag"])


def extract(track: dict, dest: Path, *paths: str):
    """Copy files of the release into `dest`, whatever state the learner's files are in."""
    tar = dest.with_suffix(".tar")
    run(["git", "-C", CLONE, "archive", "-o", tar, track["vllm"]["tag"], *paths])
    run(["tar", "-xf", tar, "-C", dest])
    tar.unlink()


def ensure_pristine(track: dict):
    if PRISTINE.exists():
        return
    partial = PRISTINE.with_name("pristine.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    extract(track, partial, "tests", "pyproject.toml")
    partial.rename(PRISTINE)                       # only a complete copy ever gets this name


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextlib.contextmanager
def scratch_folder():
    """A throwaway folder. Its name says who made it, so that those of runs that were killed can be removed here."""
    for old in WORK.glob("scratch-*-*"):
        if not is_running(int(old.name.split("-")[1])):
            shutil.rmtree(old, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix=f"scratch-{os.getpid()}-") as d:
        yield Path(d)


@contextlib.contextmanager
def scratch_vllm(track: dict):
    """A throwaway folder with the released vLLM and its tests. Tests run from here use this copy, not the learner's."""
    with scratch_folder() as d:
        root = d / "vllm-copy"
        shutil.copytree(PRISTINE, root)
        extract(track, root, "vllm")
        for name in git("ls-files", "-o", "-i", "--exclude-standard", "vllm").splitlines():
            if "__pycache__" not in name:          # the prebuilt binaries, which are not part of git
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).symlink_to(CLONE / name)
        yield root


def check_release(track: dict):
    done = WORK / "installed"
    if done.exists() and done.read_text() != track["vllm"]["tag"]:
        raise SystemExit(f"This folder was set up for vLLM {done.read_text()}, and the course now uses {track['vllm']['tag']}.\n"
                         f"Your work is in {CLONE}. Move {WORK} somewhere else, then run setup again.")


def cmd_setup():
    track, t0 = load_track(), time.time()
    check_release(track)
    if not (WORK / "installed").exists():
        check_disk()
    before = free_gb()
    print("1/4  Downloading vLLM", flush=True)
    ensure_clone(track)
    print("2/4  Installing the CPU version (the slowest part)", flush=True)
    ensure_install(track)
    print("3/4  Copying vLLM's tests", flush=True)
    ensure_pristine(track)
    print("4/4  Running a few tests to prove it works", flush=True)
    s, later = track["stages"]["2"], track["stages"]["6"]
    # the scheduler's tests fetch a small settings file from the internet once. Do it now, so that the rest works offline
    r = run_tests("", [f"{s['test_file']}::{t}" for t in s["tests"]] + [f"{later['test_file']}::{later['tests'][0]}"])
    if r.failed:
        raise SystemExit(f"vLLM's own code fails {', '.join(r.failed)}:\n{r.output[-2000:]}")
    print(f"Ready. Took {(time.time() - t0) / 60:.1f} minutes and {before - free_gb():.1f} GB of disk.")


# ---------------------------------------------------------------------------------------------------------- start
def git(*args) -> str:
    return run(["git", "-C", CLONE, *args], capture_output=True, text=True).stdout


def get_stage(track: dict, stage: str) -> dict:
    if stage not in track["stages"]:
        raise SystemExit(f"There is no stage {stage}. Stages: {', '.join(track['stages'])}.")
    return track["stages"][stage]


def stage_files(track: dict, stage: str) -> dict[str, list[str]]:
    """Which whole functions the learner writes, per file. A file with only blocks has an empty list."""
    if get_stage(track, stage).get("combine"):         # nothing new to write, but every file may hold earlier work
        return {f: [] for s in track["stages"].values() for f in s["files"]}
    return get_stage(track, stage)["files"]


def stage_blocks(track: dict, stage: str, file: str) -> list[dict]:
    return [b for b in get_stage(track, stage).get("blocks", []) if b["file"] == file]


def blanked_file(track: dict, stage: str, file: str) -> str:
    text = released(track, file)
    for b in stage_blocks(track, stage, file):         # by their text, so the order does not matter
        text = blank_block(text, b, stage)
    return blank(text, stage_files(track, stage)[file], stage)


def pieces(track: dict, stage: str):
    """Everything the learner writes in a stage: (file, name, how to find it in vLLM's file, how to find it in theirs)."""
    for f, names in stage_files(track, stage).items():
        for name in names:
            yield f, name, lambda s, n=name: function_source(s, n), lambda s, n=name: function_source(s, n)
        for b in stage_blocks(track, stage, f):
            yield f, f"{b['within']}, {b['name']}", lambda s, b=b: block_source(s, b), lambda s, b=b: marked(s, b, stage)


def require_stage(stage: str):
    if git("branch", "--show-current").strip() != f"stage-{stage}":
        raise SystemExit(f"Run 'python lab.py start {stage}' first.")


def keep_commits(track: dict):
    """Commits made on no branch would be lost when we switch away, so give them a branch."""
    head = git("rev-parse", "HEAD").strip()
    if git("branch", "--show-current").strip() or head == git("rev-parse", f"{track['vllm']['tag']}^{{commit}}").strip():
        return
    name = f"my-work-{head[:8]}"
    if not git("branch", "--list", name).strip():
        git("branch", name)
    print(f"Your earlier commits are saved on the branch {name}.")


def blanks_left(source: str) -> list[str]:
    """The names of the places that are still blank, such as "Stage 8: write 'who loses'"."""
    return re.findall(r'(?m)^\s*raise NotImplementedError\("(Stage \d+: write .+?)"\)', source)


def combine(track: dict, stage: str):
    """Merge the branches of all passed stages. Running it again adds newer work, and keeps what is already there."""
    others, progress = [n for n in track["stages"] if n != stage], load_progress()
    passed = [n for n in others if n in progress["passed"]]
    if not passed:
        raise SystemExit(f"You have not passed any stage yet. Stage {stage} puts the stages you passed together.")
    for n in passed:                                   # before anything changes
        there = git("branch", "--list", f"stage-{n}").strip()
        if not there or any(blanks_left(git("show", f"stage-{n}:{f}")) for f in stage_files(track, n)):
            raise SystemExit(f"Stage {n} passed, but your code for it is not committed on the branch stage-{n}.\n"
                             f"Run 'python lab.py start {n}', write it, check it, and commit it.")
    keep_commits(track)
    branch, here = f"stage-{stage}", git("branch", "--show-current").strip()
    back = here or git("rev-parse", "HEAD").strip()
    old = git("rev-parse", branch).strip() if git("branch", "--list", branch).strip() else None
    git("switch", "-q", *([branch] if old else ["-c", branch, track["vllm"]["tag"]]))
    me = ["-c", "user.name=lab", "-c", "user.email=lab@localhost", "-c", "commit.gpgsign=false"]
    for n in passed:
        p = subprocess.run(["git", "-C", str(CLONE), *me, "merge", "-q", "--ff", "--no-edit", f"stage-{n}"], env=ENV, capture_output=True,
                           text=True)
        if not p.returncode:
            continue
        files = git("diff", "--name-only", "--diff-filter=U").split()
        # undo everything: the folder was clean when we started, and stage-10 had the commit `old`
        subprocess.run(["git", "-C", str(CLONE), "merge", "--abort"], env=ENV, capture_output=True)
        git("reset", "-q", "--hard", old or track["vllm"]["tag"])
        git("switch", "-q", *([here] if here else ["--detach", back]))
        if not old:
            git("branch", "-q", "-D", branch)
        if files:
            raise SystemExit(f"Stage {n} changes the same place in {', '.join(files)} as something that is already together. Nothing was changed.\n"
                             f"'python lab.py hint {stage}' explains what to do.")
        raise SystemExit(f"Git could not add stage {n}. Nothing was changed. Git says:\n{(p.stderr or p.stdout).strip()}")
    progress["merged"] = passed
    save_progress(progress)
    missing = [n for n in others if n not in passed]
    print(f"Your code from stages {', '.join(passed)} is now together, on the branch {branch}.")
    if missing:
        print(f"vLLM's own code is still used for stages {', '.join(missing)}. Pass them, then run this again.")
    print(f"Grade it all:         python lab.py check {stage}\nSee it work:          python lab.py watch {stage}\n"
          f"Let a model use it:   python lab.py run \"Why is the sky blue?\"")


def start(track: dict, stage: str):
    s, branch, tag = get_stage(track, stage), f"stage-{stage}", track["vllm"]["tag"]
    if git("status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit(f"You have unsaved changes in {CLONE}.\nPlease commit them there first, so nothing is lost.")
    if s.get("combine"):
        return combine(track, stage)
    files = stage_files(track, stage)
    blanked = {f: blanked_file(track, stage, f) for f in files}        # first, because it can fail
    keep_commits(track)
    if git("branch", "--list", branch).strip():
        git("switch", "-q", branch)
        print(f"Back on stage {stage}. Your earlier work is still here.")
    else:
        git("switch", "-q", "-c", branch, tag)
        for f, text in blanked.items():
            (CLONE / f).write_text(text)
        git("-c", "user.name=lab", "-c", "user.email=lab@localhost", "-c", "commit.gpgsign=false", "commit", "-q",
            "--no-verify", "-m", f"Stage {stage}: start", "--", *files)
    print(f"Stage {stage}: {s['title']}")
    for f, names in files.items():
        todo = [*names, *(f"'{b['name']}' in {b['within']}" for b in stage_blocks(track, stage, f))]
        print(f"  Write  {', '.join(todo)}\n  in     {CLONE / f}")
    if get_stage(track, stage).get("blocks"):
        print(f"  Search the file for '>>> stage {stage}' to find each place. Keep those comment lines.")
    print(f"Then run 'python lab.py watch {stage}' to see it work, and 'python lab.py check {stage}' to grade it.")


# ---------------------------------------------------------------------------------------------------------- check
@dataclass
class Result:
    passed: int = 0
    failed: dict[str, str] = field(default_factory=dict)      # test name -> why it failed
    seconds: float = 0.0
    output: str = ""


def parse_junit(xml: str) -> Result:
    """Count test functions, not cases: a test that runs with several inputs passes only if all of them do."""
    seen, r = {}, Result()
    for case in ET.fromstring(xml).iter("testcase"):
        name = case.get("name").split("[")[0]
        seen.setdefault(name, None)
        for bad in (*case.iter("failure"), *case.iter("error")):
            why = bad.get("message") or "failed"
            if bad.tag == "error":                 # pytest only says "collection failure"; the reason is in the text
                reasons = [ln[1:].strip() for ln in (bad.text or "").splitlines() if ln.startswith("E ")]
                why = reasons[-1] if reasons else why
            seen[name] = seen[name] or why
        if (skip := case.find("skipped")) is not None:
            seen[name] = seen[name] or f"skipped: {skip.get('message')}"
    if not seen:
        raise SystemExit("Something is wrong with the setup: no tests ran. Try 'python lab.py setup' again.")
    r.failed = {n: why for n, why in seen.items() if why}
    r.passed = len(seen) - len(r.failed)
    return r


def limit_memory():
    """A loop that keeps adding to a list would otherwise freeze the whole computer."""
    resource.setrlimit(resource.RLIMIT_DATA, (MAX_TEST_DATA, MAX_TEST_DATA))


def run_tests(test_file: str, tests: list[str], stop_early: bool = False, tests_root: Path | None = None, limit: int = 120) -> Result:
    """Run vLLM's tests from an untouched copy, against the code in CLONE (or in tests_root, if vLLM is there)."""
    report, t0 = WORK / f"report-{os.getpid()}-{threading.get_ident()}.xml", time.time()        # two runs at once must not share it
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", *(["-x"] if stop_early else []),
           *[t if "::" in t else f"{test_file}::{t}" for t in tests]]           # a test may name another file
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=tests_root or PRISTINE, env=ENV, capture_output=True, text=True,
                           timeout=limit, preexec_fn=limit_memory)
    except subprocess.TimeoutExpired:
        why = (f"Your code did not finish in {limit} seconds. Look for a loop that never ends. "
               "If there is none, the computer was too busy: try again.")
        return Result(failed={t: why for t in tests}, seconds=time.time() - t0)
    if not report.exists():
        out = p.stdout + p.stderr                  # a long chain of imports, then the reason on lines that start with E
        reason = "\n".join(ln[1:] for ln in out.splitlines() if ln.startswith("E "))
        raise SystemExit(f"The tests could not start, because Python could not load a file:\n{reason or out[-2000:]}")
    r = parse_junit(report.read_text())
    report.unlink()
    r.seconds, r.output = time.time() - t0, p.stdout
    return r


def load_progress() -> dict:
    f = WORK / "progress.json"
    return json.loads(f.read_text()) if f.exists() else {"passed": [], "hints": {}}


def save_progress(p: dict):
    (WORK / "progress.json").write_text(json.dumps(p))


def merged_stages(track: dict, stage: str) -> list[str]:
    merged = [n for n in load_progress().get("merged", []) if n in track["stages"]]
    if not merged:
        raise SystemExit(f"Nothing has been put together yet. Run 'python lab.py start {stage}' first.")
    return merged


def stage_tests(track: dict, stage: str) -> tuple[str, list[str]]:
    s = get_stage(track, stage)
    if not s.get("combine"):
        return s["test_file"], s["tests"]
    merged = merged_stages(track, stage)
    included = git("branch", "--merged", "HEAD", "--format=%(refname:short)").split()
    for n in merged:
        if f"stage-{n}" not in included:
            print(f"Note: stage {n} has newer work that is not in here. 'python lab.py start {stage}' adds it.")
    return "", sorted({t if "::" in t else f"{track['stages'][n]['test_file']}::{t}" for n in merged for t in track["stages"][n]["tests"]})


def check(track: dict, stage: str):
    get_stage(track, stage)
    progress = load_progress()
    require_stage(stage)
    test_file, tests = stage_tests(track, stage)
    if not tests:
        raise SystemExit(f"Stage {stage} has no tests, so there is nothing to check.")
    passed_before = {*progress["passed"]} - {stage}
    progress["passed"] = sorted(passed_before)     # saved first: if the code does not even load, it no longer passes
    save_progress(progress)
    r = run_tests(test_file, tests, limit=max(120, 10 * len(tests)))      # stage 10 runs all of them
    if not r.failed:
        progress["passed"] = sorted({*passed_before, stage})
        save_progress(progress)
    print(f"Stage {stage}: {r.passed} of {r.passed + len(r.failed)} tests pass ({r.seconds:.0f} s)")
    if not r.failed:
        print("  All of vLLM's tests for this stage pass. Well done.")
        if track["stages"][stage].get("combine"):
            print('  Now let a model use your code: python lab.py run "Why is the sky blue?"')
        else:
            print(f"  Now compare your code with vLLM's: python lab.py diff {stage}\n"
                  f"  Commit it too, so that stage 10 can use it: git -C {CLONE} commit -am 'Stage {stage} done'")
        return
    name, why = next(iter(r.failed.items()))
    print(f"  First failure: {name}\n    {why.strip().splitlines()[0]}\n"
          f"  To see where it goes wrong: python lab.py watch {stage}")
    raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------- help
def hint(track: dict, stage: str):
    show_hint(stage, f"stage {stage}", get_stage(track, stage)["hints"])


def show_hint(stage: str, name: str, hints: list[str]):
    progress = load_progress()
    n = progress["hints"].get(stage, 0)
    if n >= len(hints):
        print(f"There are no more hints for {name}. Here is the last one again:\n  {hints[-1]}\n"
              f"Still stuck? python lab.py solution {stage} --anyway")
        return
    print(f"Hint {n + 1} of {len(hints)}: {hints[n]}")
    progress["hints"][stage] = n + 1
    save_progress(progress)


def require_passed(stage: str, anyway: bool, command: str):
    if not anyway and stage not in load_progress()["passed"]:
        raise SystemExit(f"This shows vLLM's answer, and you have not passed {'bug' if stage[0] == 'b' else 'stage'} {stage} yet.\n"
                         f"Try 'python lab.py hint {stage}' first, or add --anyway: python lab.py {command} {stage} --anyway")


def require_own_code(track: dict, stage: str):
    if get_stage(track, stage).get("combine"):
        raise SystemExit(f"There is nothing new to write in stage {stage}, so there is no answer to show. Use the number of an earlier stage.")


def diff(track: dict, stage: str, anyway: bool = False):
    require_own_code(track, stage)
    require_passed(stage, anyway, "diff")
    require_stage(stage)
    for f, name, in_vllm, in_mine in pieces(track, stage):
        a = in_vllm(released(track, f))
        try:
            b = in_mine((CLONE / f).read_text())
        except SyntaxError as e:
            raise SystemExit(f"Python cannot read your {Path(f).name}: {e.msg} (line {e.lineno}). Fix that first.")
        except ValueError as e:
            raise SystemExit(f"{e}: {CLONE / f}\nDid you rename or delete it?")
        print("".join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                           f"vLLM: {name}", f"yours: {name}", n=99)) or f"{name} is the same as vLLM's.")


def solution(track: dict, stage: str, anyway: bool = False):
    require_own_code(track, stage)
    require_passed(stage, anyway, "solution")
    for f, name, in_vllm, _ in pieces(track, stage):
        print(f"# {name}\n# {f}, vLLM {track['vllm']['tag']} (Apache-2.0)\n{in_vllm(released(track, f))}")


def status(track: dict):
    passed = load_progress()["passed"]
    for n, s in track["stages"].items():
        state = "passed" if n in passed else "started" if git("branch", "--list", f"stage-{n}").strip() else "not started"
        print(f"  Stage {n}  {state:<12} {s['title']}")


# ---------------------------------------------------------------------------------------------------------- compare
def released(track: dict, file: str) -> str:
    return git("show", f"{track['vllm']['tag']}:{file}")


def module_name(file: str) -> str:
    return file.removesuffix(".py").replace("/", ".")


def edited_files(track: dict) -> list[str]:
    """Every file that a stage or a bug may change."""
    bugs = tomllib.loads((HERE / "bugs.toml").read_text())
    return sorted({f for s in (*track["stages"].values(), *bugs.values()) for f in s["files"]})


class Recorder:
    """One warm vLLM process, started on first use. Importing vLLM takes many seconds, so we do it once."""

    def __init__(self):
        self.lock, self.p = threading.Lock(), None

    def play(self, stage: str, files: dict[str, Path]) -> dict:
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                self.close()
                # vLLM itself must start from the released files: the learner's may not even parse
                track, preload = load_track(), {}
                for f in edited_files(track):
                    copy = WORK / "released" / f
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    copy.write_text(released(track, f))
                    preload[module_name(f)] = str(copy)
                with open(WORK / "record.log", "w") as log:
                    self.p = subprocess.Popen([str(PY), str(HERE / "record.py"), json.dumps(preload)], env={**ENV, "HF_HUB_OFFLINE": "1"}, cwd=WORK, text=True,
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
                self.p.stdout.readline()                    # "ready", or nothing if vLLM could not start
            try:
                self.p.stdin.write(json.dumps({"stage": stage, "files": {module_name(f): str(p) for f, p in files.items()}}) + "\n")
                self.p.stdin.flush()
                return json.loads(self.p.stdout.readline())
            except (BrokenPipeError, json.JSONDecodeError):
                return {"steps": [], "error": f"vLLM could not start. See {WORK / 'record.log'}."}

    def close(self):
        if self.p is not None:
            self.p.kill()
            self.p.wait()
            self.p.stdin.close()
            self.p.stdout.close()
            self.p = None


RECORDER = Recorder()
atexit.register(RECORDER.close)


def record(stage: str, files: dict[str, Path]) -> dict:
    """Play the stage's example with these files in place of vLLM's own. Problems end up in the trace's "error"."""
    return RECORDER.play(stage, files)


def record_sources(stage: str, sources: dict[str, str]) -> dict:
    with tempfile.TemporaryDirectory() as d:
        files = {}
        for i, (f, text) in enumerate(sources.items()):
            files[f] = Path(d) / f"{i}.py"
            files[f].write_text(text)
        return record(stage, files)


def first_difference(ref: dict, mine: dict) -> int | None:
    """The first step where the learner's pool is not in the same state as vLLM's."""
    for i, step in enumerate(ref["steps"]):
        if i >= len(mine["steps"]) or step["state"] != mine["steps"][i]["state"]:
            return i
    return None


# ---------------------------------------------------------------------------------------------------------- watch
def make_server(stage: str, title: str, files: dict[str, Path], reference: dict, port: int) -> ThreadingHTTPServer:
    """A page for this computer only. A background thread plays the example again whenever a file is saved."""
    state = {}

    def refresh():
        mine = record(stage, files)
        state.update(version=state.get("version", 0) + 1, stage=stage, kind=KIND[stage], title=title, files=[str(p) for p in files.values()], reference=reference,
                     mine=mine, first_difference=first_difference(reference, mine))

    def saved_at():
        try:
            return [p.stat().st_mtime_ns for p in files.values()]
        except FileNotFoundError:                  # some editors replace the file when they save
            return None

    def follow():
        last = seen
        while not server.stopped:
            time.sleep(0.3)
            if (now := saved_at()) not in (None, last):
                last = now
                refresh()

    css = (HERE.parents[1] / "src" / "styles" / "global.css").read_text()
    pages = {"/": ("text/html", (HERE / "viewer" / "index.html").read_bytes()),
             "/pictures.js": ("text/javascript", (HERE / "viewer" / "pictures.js").read_bytes()),
             "/pictures.css": ("text/css", (HERE / "viewer" / "pictures.css").read_bytes()),
             "/theme.css": ("text/css", css[css.index(":root,"):css.index("@theme inline")].encode())}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # another website could point its own name at this computer; only answer to our own
            if self.headers.get("Host", "").rpartition(":")[0] not in ("127.0.0.1", "localhost"):
                return self.send_error(403)
            kind, body = pages.get(self.path, (None, b"Not found"))
            if self.path == "/trace.json":
                kind, body = "application/json", json.dumps(state).encode()
            self.send_response(200 if kind else 404)
            self.send_header("Content-Type", f"{kind or 'text/plain'}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        stopped = False

        def server_close(self):
            self.stopped = True
            super().server_close()

    server = Server(("127.0.0.1", port), Handler)
    seen = saved_at()
    refresh()
    threading.Thread(target=follow, daemon=True).start()
    return server


def watch(track: dict, stage: str):
    files = stage_files(track, stage)
    show_live(f"stage-{stage}", stage, f"Stage {stage}: {get_stage(track, stage)['title']}", files, {f: released(track, f) for f in files})


def show_live(branch: str, stage: str, title: str, names: list[str], right: dict[str, str]):
    """Compare the learner's files with `right`, on every save."""
    files = {f: CLONE / f for f in names}
    if git("branch", "--show-current").strip() != branch:
        raise SystemExit(f"Run 'python lab.py start {stage}' first.")
    print("Starting vLLM. This takes a few seconds.", flush=True)
    reference = record_sources(stage, right)
    if reference["error"]:
        raise SystemExit(f"The example does not run on vLLM's own code: {reference['error']}")
    server = make_server(stage, title, files, reference, 0)
    print(f"Open http://127.0.0.1:{server.server_address[1]} next to your editor. It updates when you save:", flush=True)
    for p in files.values():
        print(f"  {p}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


# ---------------------------------------------------------------------------------------------------------- run
def run_model(track: dict, prompt: str):
    """Let a small real model write, with whatever code is in CLONE now."""
    require_stage("10")
    left = [name for f in stage_files(track, "10") for name in blanks_left((CLONE / f).read_text())]
    if left:
        raise SystemExit(f"Some of the code is still blank ({left[0]}), so vLLM cannot run.")
    mine = [track["stages"][n] for n in merged_stages(track, "10")]           # only what the learner really wrote
    names = [f"{module_name(f)}:{x}" for s in mine for f, fns in s["files"].items() for x in fns]
    names += sorted({f"{module_name(b['file'])}:{b['within']}" for s in mine for b in s.get("blocks", [])})
    if not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
        raise SystemExit("This one command needs a C compiler, such as gcc. The stages themselves do not.")
    print("Starting a small model on your CPU. The first time, this downloads about 270 MB.", flush=True)
    log = WORK / "run.log"
    with open(log, "w") as f:                          # compilers and libraries are noisy
        p = subprocess.run([str(PY), str(HERE / "run_model.py"), prompt, json.dumps(names)], env=ENV, cwd=WORK, stderr=f)
    if p.returncode:
        raise SystemExit(f"The model did not finish: {(log.read_text().strip().splitlines() or ['no message'])[-1]}\nEverything it said is in {log}")


# ---------------------------------------------------------------------------------------------------------- bugs
def split_diff(diff: str) -> tuple[str, str]:
    """Split a pull request's diff into (changes to vLLM, changes to its tests)."""
    if not diff.startswith("diff --git "):
        raise SystemExit("GitHub sent something that is not a diff. Try again in a few minutes.")
    parts = [p for p in re.split(r"(?m)^(?=diff --git )", diff) if p]
    tests = [p for p in parts if p.startswith("diff --git a/tests/")]
    return "".join(p for p in parts if p not in tests), "".join(tests)


COMMANDS = {"start": start, "watch": watch, "check": check, "hint": hint, "diff": diff, "solution": solution, "run": run_model}


def main(argv: list[str]):
    if argv == ["setup"]:
        return cmd_setup()
    command, *rest = argv or [""]
    anyway = command in ("diff", "solution") and "--anyway" in rest
    if anyway:
        rest.remove("--anyway")
    if not (command == "status" and not rest or command in COMMANDS and len(rest) == 1):
        raise SystemExit(__doc__)
    if not (WORK / "installed").exists():
        raise SystemExit("Run 'python lab.py setup' first.")
    track = load_track()
    check_release(track)
    import bugs                                        # here, because that file needs this one
    if command == "status":
        status(track)
        return bugs.status(track)
    if re.fullmatch(r"b\d+", rest[0]) and command in bugs.COMMANDS:
        return bugs.COMMANDS[command](track, rest[0], *([True] if anyway else []))
    COMMANDS[command](track, rest[0], *([True] if anyway else []))


if __name__ == "__main__":
    main(sys.argv[1:])
