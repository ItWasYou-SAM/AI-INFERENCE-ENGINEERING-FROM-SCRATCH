"""A simple answer for stage 2, written for this course. verify.py proves that it passes."""


def hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids, extra_keys=None):
    parent = parent_block_hash or NONE_HASH  # noqa: F821
    return BlockHash(hash_function((parent, tuple(curr_block_token_ids), extra_keys)))  # noqa: F821


def get_request_block_hasher(hash_block_size, caching_hash_fn, num_hash_lookahead_tokens=0):
    def hasher(request):
        parent = request.block_hashes[-1] if request.block_hashes else None
        start = len(request.block_hashes) * hash_block_size
        new, mm_idx = [], 0
        while start + hash_block_size <= request.num_tokens:
            end = start + hash_block_size
            extra_keys, mm_idx = generate_block_hash_extra_keys(request, start, end, mm_idx)  # noqa: F821
            parent = hash_block_tokens(caching_hash_fn, parent, request.all_token_ids[start:end], extra_keys)
            new.append(parent)
            start = end
        return new

    return hasher
