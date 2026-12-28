"""Your test for bug 1. It should fail now, and pass when the bug is fixed.

A pool with the cache turned off:   BlockPool(num_gpu_blocks=9, enable_caching=False, hash_block_size=4)
"""
import pytest

from vllm.v1.core.block_pool import BlockPool

pytestmark = pytest.mark.cpu_test
