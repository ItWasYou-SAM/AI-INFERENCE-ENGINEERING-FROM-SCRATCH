"""The hidden test for bug 4. Written for this course.

make_scheduler() gives you vLLM's scheduler with priorities and the prompt cache, and 8 blocks with room for 4 tokens each.
One step may compute 12 tokens, and if several requests run, at most 6 for each.
request("A", tokens=[...], priority=9) makes a request, and step(scheduler) runs one step and returns what was scheduled.
cached_tokens(scheduler, r) says how many tokens of a new request r would come from the cache.
"""
import pytest

from tests.v1.core.utils import create_scheduler
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def make_scheduler():
    return create_scheduler(max_num_seqs=4, max_num_batched_tokens=12, max_model_len=64, long_prefill_token_threshold=6, num_blocks=9, block_size=4,
                            enable_prefix_caching=True, scheduling_policy="priority")


def request(name, tokens, priority):
    init_none_hash(sha256)
    params = SamplingParams(max_tokens=9, ignore_eos=True)
    params.update_from_generation_config({}, eos_token_id=2)
    request.count = getattr(request, "count", 0) + 1
    return Request(request_id=name, prompt_token_ids=tokens, sampling_params=params, pooling_params=None, priority=priority,
                   arrival_time=float(request.count), block_hasher=get_request_block_hasher(4, sha256))


def step(scheduler):
    output = scheduler.schedule()
    names = list(output.num_scheduled_tokens)
    wrote = [[7] if scheduler.requests[n].num_computed_tokens >= scheduler.requests[n].num_tokens else [] for n in names]
    scheduler.update_from_output(output, ModelRunnerOutput(req_ids=names, sampled_token_ids=wrote))
    return output.num_scheduled_tokens


def cached_tokens(scheduler, r):
    return scheduler.kv_cache_manager.get_computed_blocks(r)[1]


def test_blocks_that_were_never_computed_are_not_cached():
    scheduler, long_prompt = make_scheduler(), list(range(100, 122))
    a = request("A", long_prompt, priority=9)
    scheduler.add_request(a)
    assert step(scheduler) == {"A": 12}
    b = request("B", list(range(500, 512)), priority=0)
    scheduler.add_request(b)
    assert step(scheduler) == {"A": 6, "B": 6}
    assert step(scheduler) == {"B": 6}                 # A was scheduled first, then lost its memory to B
    assert a.num_preemptions == 1
    # A had computed 18 tokens, which is 4 full blocks. The fifth was labelled, but never computed
    assert cached_tokens(scheduler, request("C", [*long_prompt, 1, 2], priority=0)) == 16


def test_blocks_that_were_computed_stay_cached():
    scheduler, prompt = make_scheduler(), list(range(100, 108))
    scheduler.add_request(request("A", prompt, priority=9))
    step(scheduler)
    assert cached_tokens(scheduler, request("C", [*prompt, 1], priority=0)) == 8


def test_all_labels_after_the_computed_part_are_gone():
    scheduler, long_prompt = make_scheduler(), list(range(100, 126))
    a = request("A", long_prompt, priority=9)
    scheduler.add_request(a)
    step(scheduler)
    scheduler.add_request(request("B", list(range(500, 512)), priority=0))
    step(scheduler)
    assert step(scheduler) == {"B": 6}                 # A was to fill two more blocks in this step
    pool = scheduler.kv_cache_manager.block_pool
    labelled = [pool.get_cached_block(h, [0]) is not None for h in a.block_hashes]
    assert labelled == [True] * 4 + [False] * 2        # cached_tokens() would stop at the first gap, and miss the last one
