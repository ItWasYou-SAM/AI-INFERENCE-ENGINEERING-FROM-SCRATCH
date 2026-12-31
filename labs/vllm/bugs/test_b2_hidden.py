"""The hidden test for bug 2. Written for this course.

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


def ids(output):
    return dict(output.num_scheduled_tokens)


@pytest.mark.parametrize("later", [1, 2])
def test_requests_after_the_one_that_gives_way_still_run(later):
    scheduler = make_scheduler()
    a, b = request("A", 3, 0), request("B", 3, 5)
    others = [request(f"C{i}", 1, 0) for i in range(later)]
    for r in (a, b):
        scheduler.add_request(r)
    run_model(scheduler, scheduler.schedule())
    for r in others:
        scheduler.add_request(r)
    run_model(scheduler, scheduler.schedule())
    out = scheduler.schedule()
    assert b.num_preemptions == 1
    assert ids(out) == {"A": 1, **{r.request_id: 1 for r in others}}


def test_with_no_memory_left_for_anybody_nobody_is_skipped_or_run_twice():
    scheduler = make_scheduler()
    for r in (request("A", 7, 0), request("B", 7, 5)):
        scheduler.add_request(r)
    run_model(scheduler, scheduler.schedule())
    run_model(scheduler, scheduler.schedule())
    assert ids(scheduler.schedule()) == {"A": 1}
