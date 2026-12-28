"""Play a stage's example, on vLLM's code or on the learner's, and report what happened after every step.

lab.py keeps this running inside the vLLM environment, because importing vLLM takes many seconds. It reads one request
per line, {"stage": "4", "files": {module name: path}}, and answers each with one line of JSON:
{"steps": [...], "error": null or text}. The examples themselves are in examples.py.

Each request is played in a forked child process, so code that crashes, hangs or eats memory cannot affect the next run.
The one argument of this program says which modules to load from released copies, because the learner's may be broken.
"""
import importlib
import importlib.util
import json
import os
import resource
import select
import signal
import sys
import time
import traceback

sys.path.insert(0, "pristine")                         # vLLM's own test helpers build the small scheduler
import examples  # noqa: E402

MAX_SECONDS = 8        # for one run of an example
EXTRA_MEMORY = 1 << 30 # bytes a run may use on top of what vLLM already uses


class Released:
    """An import hook: these modules always come from the released copies, not from the learner's files."""

    def __init__(self, paths: dict[str, str]):
        self.paths = paths

    def find_spec(self, name, path=None, target=None):
        return importlib.util.spec_from_file_location(name, self.paths[name]) if name in self.paths else None


def use_file(name: str, path: str):
    """Run `path` as the new version of an already loaded vLLM module, as if vLLM had started with it.

    The file runs inside the existing module, and every other vLLM module that had imported a class or function from it
    gets the new one."""
    module = sys.modules[name]
    with open(path) as f:
        code = compile(f.read(), path, "exec")
    old = {id(v): k for k, v in vars(module).items() if getattr(v, "__module__", None) == name}
    released = {k: v for k, v in vars(module).items() if not k.startswith("__")}       # also keeps the old objects alive
    for k in released:                                 # or vLLM's version would stand in for whatever the learner deleted
        delattr(module, k)
    exec(code, vars(module))
    for k in old.values():
        if not hasattr(module, k):
            raise examples.Broken(f"{k} is not in your file. Did you rename or delete it?")
    for other in [m for n, m in list(sys.modules.items()) if n.startswith(("vllm", "tests.")) and m is not module]:
        for k, v in list(vars(other).items()):
            if id(v) in old:
                setattr(other, k, getattr(module, old[id(v)]))


def explain(e: BaseException, files: dict[str, str]) -> str:
    """`files` maps each path to the name the learner knows it by."""
    if isinstance(e, examples.Broken):
        return str(e)
    if isinstance(e, SyntaxError):
        return f"SyntaxError: {e.msg} (line {e.lineno} of {files.get(e.filename, e.filename)})"
    lines = [f"line {f.lineno} of {files[f.filename]}" for f in traceback.extract_tb(e.__traceback__) if f.filename in files]
    return f"{type(e).__name__}: {e}" + (f" ({lines[-1]})" if lines else "")


def play(request: dict, send):
    """Runs in the child. Sends each step as soon as it is done, so the steps before a hang are not lost."""
    with open("/proc/self/statm") as f:
        used = int(f.read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (used + EXTRA_MEMORY,) * 2)
    error = None
    try:
        for name, path in request["files"].items():
            use_file(name, path)
        examples.STAGES[request["stage"]](send)
    except BaseException as e:                         # SystemExit too: the learner should see what happened
        error = explain(e, {path: name.split(".")[-1] + ".py" for name, path in request["files"].items()})
    send({"error": error})


def run_in_child(request: dict) -> dict:
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        with os.fdopen(w, "w") as out:
            play(request, lambda item: print(json.dumps(item), file=out, flush=True))
        os._exit(0)
    os.close(w)
    data, deadline, late = b"", time.monotonic() + MAX_SECONDS, False
    while True:
        ready, _, _ = select.select([r], [], [], max(0, deadline - time.monotonic()))
        if not ready:
            late = True
            os.kill(pid, signal.SIGKILL)
            break
        chunk = os.read(r, 1 << 16)
        if not chunk:
            break
        data += chunk
    os.close(r)
    os.waitpid(pid, 0)
    items = [json.loads(line) for line in data.decode().split("\n")[:-1]]     # a cut-off last line is dropped
    steps = [i for i in items if "call" in i]
    if late:
        error = "Your code did not finish. Look for a loop that never ends."
    elif len(items) == len(steps):
        error = "Your code stopped Python itself, so there is no error message."
    else:
        error = items[-1]["error"]
    return {"steps": steps, "error": error}


def main():
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                                      # anything the learner prints must not mix with the answers
    released = json.loads(sys.argv[1])
    sys.meta_path.insert(0, Released(released))        # before the first vLLM import, so that nothing sees other versions
    for name in (*released, "vllm.v1.request", "vllm.sampling_params"):
        importlib.import_module(name)                  # the slow part, done once
    print("ready", file=answers, flush=True)
    warm = False
    for line in sys.stdin:
        request = json.loads(line)
        if request["stage"] in examples.NEEDS_SCHEDULER and not warm:
            examples.make_scheduler(max_num_batched_tokens=64, num_blocks=20)      # slow the first time, then instant
            warm = True
        print(json.dumps(run_in_child(request)), file=answers, flush=True)


if __name__ == "__main__":
    main()
