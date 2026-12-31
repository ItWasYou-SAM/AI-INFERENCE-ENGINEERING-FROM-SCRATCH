"""Let a small real model write with the vLLM that is installed here, which includes the learner's code.

    python run_model.py "a prompt" '["module:Class.function", ...]'

Runs inside the vLLM environment. Everything stays in one process, so that we can count the calls to these functions.
"""
import functools
import importlib
import json
import logging
import os
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["TRITON_DEFAULT_BACKEND"] = "cpu"                      # or it picks the graphics card of a computer that has one
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")               # GB, plenty for a small model
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def count_calls(names: list[str]) -> dict[str, int]:
    calls = dict.fromkeys(names, 0)

    def counted(fn, name):
        @functools.wraps(fn)
        def wrapper(*args, **kw):
            calls[name] += 1
            return fn(*args, **kw)
        return wrapper

    for name in names:
        module, _, path = name.partition(":")
        owner = importlib.import_module(module)
        *classes, last = path.split(".")
        for c in classes:
            owner = getattr(owner, c)
        if not classes:                                # other modules may already hold their own reference to it
            old, new = getattr(owner, last), counted(getattr(owner, last), name)
            for m in [m for n, m in list(sys.modules.items()) if n.startswith("vllm")]:
                for k, v in list(vars(m).items()):
                    if v is old:
                        setattr(m, k, new)
            continue
        raw = vars(owner)[last]
        setattr(owner, last, classmethod(counted(raw.__func__, name)) if isinstance(raw, classmethod) else counted(raw, name))
    return calls


def main():
    prompt, names = sys.argv[1], json.loads(sys.argv[2])
    logging.disable(logging.WARNING)
    from vllm import LLM, SamplingParams
    calls = count_calls(names)
    llm = LLM(model=MODEL, max_model_len=2048, max_num_seqs=4, enforce_eager=True, block_size=32, disable_log_stats=True)
    others = ["Name three animals.", "What is two plus two?"]      # company, so that the scheduler has something to decide
    chats = [[{"role": "user", "content": p}] for p in (prompt, *others)]
    params = SamplingParams(temperature=0, max_tokens=80)
    print("Preparing it. The first time, small programs for your CPU are compiled, which takes a few minutes.", flush=True)
    llm.chat(chats[1:], SamplingParams(temperature=0, max_tokens=4), use_tqdm=False)
    calls.update(dict.fromkeys(calls, 0))
    t0 = time.time()
    out = llm.chat(chats, params, use_tqdm=False)
    seconds, tokens = time.time() - t0, sum(len(o.outputs[0].token_ids) for o in out)
    print(f"\nYou:   {prompt}\nModel: {out[0].outputs[0].text.strip()}\n")
    print(f"Three requests ran together: {tokens} tokens in {seconds:.1f} s. Your part of vLLM was called this often:")
    for name, n in sorted(calls.items(), key=lambda x: -x[1]):
        if n:
            print(f"  {n:>6} x  {name.partition(':')[2]}")
    print("It is a very small model, so do not trust what it says.")


if __name__ == "__main__":
    main()
