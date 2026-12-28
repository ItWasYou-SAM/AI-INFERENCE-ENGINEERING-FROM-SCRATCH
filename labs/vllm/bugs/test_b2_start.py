"""Your test for bug 2. It should fail now, and pass when the bug is fixed.

make_scheduler() gives you vLLM's scheduler with priorities, and 4 blocks of memory with room for 4 tokens each.
request("A", tokens=7, priority=1) makes a request, and run_model(scheduler, output) pretends that the model has run.
The names of the scheduled requests are in schedule().num_scheduled_tokens.
"""
import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test


def make_scheduler():
    return create_scheduler(max_num_batched_tokens=64, max_model_len=64, num_blocks=5, block_size=4, scheduling_policy="priority")


def request(name, tokens, priority):
    r = create_requests(1, num_tokens=tokens, max_tokens=9, block_size=4, req_ids=[name], ignore_eos=True)[0]
    r.priority = priority
    return r


def run_model(scheduler, output):
    names = list(output.num_scheduled_tokens)
    scheduler.update_from_output(output, ModelRunnerOutput(req_ids=names, sampled_token_ids=[[7] for _ in names]))
