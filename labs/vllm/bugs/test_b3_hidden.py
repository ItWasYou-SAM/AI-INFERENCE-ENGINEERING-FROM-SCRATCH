"""The hidden test for bug 3. Written for this course.

request(cache_salt="x") and request(adapter="x") make requests with the same 4 tokens. Their hashes are in block_hashes.
"""
import pytest

from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys, get_request_block_hasher, init_none_hash, to_event_extra_keys
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def request(cache_salt=None, adapter=None):
    init_none_hash(sha256)
    lora = LoRARequest(lora_name=adapter, lora_int_id=1, lora_path="/some/path") if adapter else None
    return Request(request_id="r", prompt_token_ids=[1, 2, 3, 4], sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
                   lora_request=lora, cache_salt=cache_salt, block_hasher=get_request_block_hasher(4, sha256))


def key(**kw):
    return request(**kw).block_hashes[0]


def test_a_salt_and_an_adapter_never_share():
    kinds = [{}, {"cache_salt": "blue"}, {"adapter": "blue"}, {"cache_salt": "blue", "adapter": "blue"}]
    assert len({key(**k) for k in kinds}) == 4


@pytest.mark.parametrize("trick", ["lora:blue", "lora_blue", "lora=blue", "lorablue", "adapter:blue", "lora-blue"])
def test_nobody_can_choose_a_salt_that_looks_like_an_adapter(trick):
    assert key(cache_salt=trick) != key(adapter="blue")


@pytest.mark.parametrize("kind", ["cache_salt", "adapter"])
def test_the_same_still_share_and_others_do_not(kind):
    assert key(**{kind: "blue"}) == key(**{kind: "blue"})
    assert key(**{kind: "blue"}) != key(**{kind: "red"})


@pytest.mark.parametrize("kind", ["cache_salt", "adapter"])
def test_events_still_carry_the_plain_name(kind):
    keys, _ = generate_block_hash_extra_keys(request(**{kind: "blue"}), 0, 4, 0)
    assert to_event_extra_keys([keys]) == [("blue",)]
