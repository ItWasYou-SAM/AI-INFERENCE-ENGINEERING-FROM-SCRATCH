"""A simple answer for stage 3, written for this course. verify.py proves that it passes."""


class FreeKVCacheBlockQueue:
    def popleft(self):
        first = self.fake_free_list_head.next_free_block
        if first is self.fake_free_list_tail:
            raise ValueError("No free blocks available")
        self.remove(first)
        return first

    def popleft_n(self, n):
        return [self.popleft() for _ in range(n)]

    def remove(self, block):
        before, after = block.prev_free_block, block.next_free_block
        if before is None or after is None:
            raise RuntimeError(f"remove() called on an invalid block: {block}")
        before.next_free_block = after
        after.prev_free_block = before
        block.prev_free_block = block.next_free_block = None
        self.num_free_blocks -= 1

    def append_n(self, blocks):
        for block in blocks:
            self.append(block)

    def prepend_n(self, blocks):
        for block in reversed(blocks):
            head = self.fake_free_list_head
            first = head.next_free_block
            head.next_free_block = first.prev_free_block = block
            block.prev_free_block, block.next_free_block = head, first
            self.num_free_blocks += 1
