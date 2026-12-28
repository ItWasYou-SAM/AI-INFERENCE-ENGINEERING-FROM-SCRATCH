"""The hidden test for bug 1. Written for this course.

A pool with the cache turned off:   BlockPool(num_gpu_blocks=9, enable_caching=False, hash_block_size=4)
"""
import pytest

from vllm.v1.core.block_pool import BlockPool

pytestmark = pytest.mark.cpu_test


def ids(blocks):
    return [b.block_id for b in blocks]


@pytest.mark.parametrize("n", [1, 3])
def test_freed_blocks_are_reused_first_without_caching(n):
    pool = BlockPool(num_gpu_blocks=9, enable_caching=False, hash_block_size=4)
    first = pool.get_new_blocks(n)
    pool.free_blocks(reversed(first))
    assert set(ids(pool.get_new_blocks(n))) == set(ids(first))
