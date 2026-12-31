"""Your test for bug 3. It should fail now, and pass when the bug is fixed.

request(cache_salt="x") and request(adapter="x") make requests with the same 4 tokens. Their hashes are in block_hashes.
"""
import pytest

from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def request(cache_salt=None, adapter=None):
    init_none_hash(sha256)
    lora = LoRARequest(lora_name=adapter, lora_int_id=1, lora_path="/some/path") if adapter else None
    return Request(request_id="r", prompt_token_ids=[1, 2, 3, 4], sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
                   lora_request=lora, cache_salt=cache_salt, block_hasher=get_request_block_hasher(4, sha256))
