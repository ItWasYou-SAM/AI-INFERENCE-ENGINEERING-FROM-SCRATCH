"""Deliberately wrong versions of each stage, run on real vLLM. Skipped until `lab.py setup` has been run."""
import time
import unittest

from helpers import lab
from blank import blank, function_source, put, put_block, replace_in
from verify import simple_answer

READY = (lab.WORK / "installed").exists()
UTILS, POOL = "vllm/v1/core/kv_cache_utils.py", "vllm/v1/core/block_pool.py"
FIND, MANAGER = "vllm/v1/core/single_type_kv_cache_manager.py", "vllm/v1/core/kv_cache_manager.py"
Q = "FreeKVCacheBlockQueue"


@unittest.skipUnless(READY, "run 'python lab.py setup' first")
class StageCase(unittest.TestCase):
    stage = None

    @classmethod
    def setUpClass(cls):
        if cls.stage is None:
            raise unittest.SkipTest("shared code")
        cls.track = lab.load_track()
        cls.vllm = {f: lab.released(cls.track, f) for f in cls.track["stages"][cls.stage]["files"]}
        cls.ref = lab.record_sources(cls.stage, cls.vllm)

    def differs(self, file, source):
        mine = lab.record_sources(self.stage, {**self.vllm, file: source})
        return lab.first_difference(self.ref, mine), mine

    def assert_differs(self, step, file, name, old, new):
        at, mine = self.differs(file, replace_in(self.vllm[file], name, old, new))
        self.assertEqual(at, step, mine["error"])
        return mine

    def check_shared(self, steps):
        self.assertIsNone(self.ref["error"])
        self.assertEqual(len(self.ref["steps"]), steps)
        mine = lab.record_sources(self.stage, simple_answer(self.track, self.stage))
        self.assertIsNone(mine["error"])
        self.assertIsNone(lab.first_difference(self.ref, mine), "our simple answer must match vLLM")


class Stage2Test(StageCase):
    stage = "2"

    def test_blanked_code_names_the_function(self):
        at, mine = self.differs(UTILS, blank(self.vllm[UTILS], ["hash_block_tokens"], "2"))
        self.assertEqual(at, 1)
        self.assertIn("Stage 2: write hash_block_tokens", mine["error"])

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(7)
        h = self.ref["steps"][-1]["state"]["hashes"]
        self.assertEqual(h["A"][0], h["B"][0])
        self.assertNotEqual(h["A"][1], h["B"][1])
        self.assertFalse(set(h["A"]) & set(h["C"]))

    def test_a_deleted_or_renamed_function_is_noticed(self):
        for source in (put(self.vllm[UTILS], "hash_block_tokens", ""), self.vllm[UTILS].replace("def hash_block_tokens(", "def my_hash(")):
            at, mine = self.differs(UTILS, source)
            self.assertEqual(at, 0)
            self.assertIn("hash_block_tokens is not in your file", mine["error"])

    def test_a_deleted_import_is_noticed(self):
        at, mine = self.differs(UTILS, self.vllm[UTILS].replace("import hashlib\n", "").replace("import os\n", "", 1))
        self.assertIsNotNone(at)
        self.assertIn("NameError", mine["error"])

    def test_forgetting_the_parent(self):
        self.assert_differs(2, UTILS, "hash_block_tokens", "(parent_block_hash, curr_block_token_ids_tuple", "(NONE_HASH, curr_block_token_ids_tuple")

    def test_hashing_a_half_full_block(self):
        self.assert_differs(3, UTILS, "get_request_block_hasher", "if end_token_idx > num_tokens:", "if start_token_idx >= num_tokens:")


class Stage3Test(StageCase):
    stage = "3"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(8)
        self.assertEqual(self.ref["steps"][6]["state"]["forward"], [5, 4, 6, 1, 2, 3])
        self.assertEqual(self.ref["steps"][6]["state"]["backward"], [3, 2, 1, 6, 4, 5])

    def test_forgetting_return(self):
        mine = self.assert_differs(1, UTILS, f"{Q}.popleft", "        return first_block", "        first_block")
        self.assertIn("popleft() returned nothing", mine["error"])

    def test_one_way_link_is_noticed(self):
        self.assert_differs(3, UTILS, f"{Q}.remove", "next_block.prev_free_block = prev_block", "pass")

    def test_forgetting_the_count(self):
        self.assert_differs(1, UTILS, f"{Q}.popleft", "self.num_free_blocks -= 1", "pass")

    def test_links_left_on_a_removed_block(self):
        self.assert_differs(3, UTILS, f"{Q}.remove", "block.prev_free_block = block.next_free_block = None", "pass")

    def test_wrong_order_at_the_end(self):
        self.assert_differs(5, UTILS, f"{Q}.append_n", "for block in blocks:", "for block in reversed(blocks):")

    def test_a_half_finished_stage_shows_the_steps_that_work(self):
        at, mine = self.differs(UTILS, blank(self.vllm[UTILS], [f"{Q}.remove", f"{Q}.append_n"], "3"))
        self.assertEqual(at, 3)
        self.assertIn(f"Stage 3: write {Q}.remove", mine["error"])


class Stage4Test(StageCase):
    stage = "4"
    TOUCH, FREE = "BlockPool.touch", "BlockPool.free_blocks"

    def bad_touch(self, line):
        return self.differs(POOL, replace_in(self.vllm[POOL], self.TOUCH, "block.ref_cnt += 1", line))

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(11)
        self.assertEqual(self.ref["steps"][6]["state"]["free"], [3, 6, 7, 8, 2])
        self.assertIn("ask-A", self.ref["steps"][9]["state"]["labels"].values())
        self.assertNotIn("ask-A", self.ref["steps"][10]["state"]["labels"].values())

    def test_forgetting_the_count(self):
        self.assertEqual(self.bad_touch("pass")[0], 3)

    def test_forgetting_the_free_queue(self):
        self.assert_differs(7, POOL, self.TOUCH, "self.free_block_queue.remove(block)", "pass")

    def test_returning_to_one_end(self):
        self.assert_differs(6, POOL, self.FREE, "self.free_block_queue.prepend_n(blocks_to_evict_first)",
                            "self.free_block_queue.append_n(blocks_to_evict_first)")

    def test_a_queue_that_loops_is_reported(self):
        at, mine = self.bad_touch("block.ref_cnt += 1; block.next_free_block = block; "
                                  "self.free_block_queue.fake_free_list_head.next_free_block = block")
        self.assertEqual(at, 3)
        self.assertIn("loops back", mine["error"])

    def test_code_that_never_ends_is_stopped(self):
        at, mine = self.bad_touch("while True: pass")
        self.assertEqual(at, 3)                    # the steps before the hang are kept
        self.assertIn("did not finish", mine["error"])

    def test_code_that_eats_memory_is_stopped(self):
        at, mine = self.bad_touch("x = [0] * 10**10")
        self.assertEqual(at, 3)
        self.assertIn("MemoryError", mine["error"])

    def test_code_that_exits_is_reported(self):
        at, mine = self.bad_touch("raise SystemExit")
        self.assertEqual(at, 3)
        self.assertIn("SystemExit", mine["error"])

    def test_one_bad_run_does_not_affect_the_next(self):
        self.bad_touch("import os; os._exit(3)")
        self.assertIsNone(self.differs(POOL, self.vllm[POOL])[0])

    def test_a_new_run_is_quick_once_warm(self):
        t0 = time.time()
        lab.record_sources("4", self.vllm)
        self.assertLess(time.time() - t0, 3)

    def test_syntax_error_is_reported_with_its_line(self):
        at, mine = self.bad_touch("block.ref_cnt +=")
        self.assertEqual(at, 0)
        self.assertRegex(mine["error"], r"SyntaxError.*line \d+ of block_pool.py")

    def test_a_helper_function_and_an_import_work(self):
        source = replace_in(self.vllm[POOL], self.TOUCH, "block.ref_cnt += 1", "self._one_more(block)")
        source = put(source, "BlockPool.is_block_writable",
                     function_source(source, "BlockPool.is_block_writable") + "\n    def _one_more(self, block):\n"
                     "        import operator\n        block.ref_cnt = operator.add(block.ref_cnt, 1)\n")
        self.assertIsNone(self.differs(POOL, source)[0])


class Stage5Test(StageCase):
    stage = "5"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(6)
        self.assertEqual([s["state"].get("hit_tokens") for s in self.ref["steps"]], [None, 0, None, 8, 4, 0])

    def test_ignoring_the_limit(self):
        self.assert_differs(4, FIND, "FullAttentionManager.find_longest_cache_hit",
                            "itertools.islice(full_block_hashes, max_length // block_size)", "full_block_hashes")

    def test_errors_name_the_file(self):
        mine = self.assert_differs(1, MANAGER, "KVCacheManager.get_computed_blocks",
                                   "request.get_max_cache_hit_length(max_cache_hit_length)", "1 / 0")
        self.assertRegex(mine["error"], r"line \d+ of kv_cache_manager.py")

    def test_reusing_every_token(self):
        self.assert_differs(4, MANAGER, "KVCacheManager.get_computed_blocks",
                            "request.get_max_cache_hit_length(max_cache_hit_length)", "request.num_tokens")


QUEUE, SCHED = "vllm/v1/core/sched/request_queue.py", "vllm/v1/core/sched/scheduler.py"


class Stage6Test(StageCase):
    stage = "6"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(6)

    def test_first_come_in_the_priority_queue(self):
        self.assert_differs(2, QUEUE, "PriorityRequestQueue.add_request", "heapq.heappush(self._heap, request)", "self._heap.append(request)")

    def test_iterating_must_not_empty_the_queue(self):
        at, mine = self.differs(QUEUE, replace_in(self.vllm[QUEUE], "PriorityRequestQueue.__iter__", "self._heap[:]", "self._heap"))
        self.assertEqual(at, 1)
        self.assertIn("Looking at the priority queue changed it", mine["error"])

    def test_preempted_request_at_the_wrong_end(self):
        self.assert_differs(5, QUEUE, "FCFSRequestQueue.prepend_request", "self.appendleft(request)", "self.append(request)")


class Stage7Test(StageCase):
    stage = "7"
    FN = "Scheduler._preempt_request"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(6)
        self.assertEqual(self.ref["steps"][3]["state"]["preempted"], ["B"])
        self.assertEqual(self.ref["steps"][3]["state"]["waiting"], ["B", "C"])
        self.assertEqual(self.ref["steps"][5]["state"]["tokens"], {"B": 9, "C": 3})

    def test_keeping_the_progress(self):
        self.assert_differs(3, SCHED, self.FN, "request.num_computed_tokens = 0", "pass")

    def test_not_giving_back_the_memory(self):
        at, mine = self.differs(SCHED, replace_in(self.vllm[SCHED], self.FN, "self._free_request_blocks(request)", "pass"))
        self.assertEqual(at, 3)

    def test_back_of_the_queue_instead_of_the_front(self):
        self.assert_differs(3, SCHED, self.FN, "self.waiting.prepend_request(request)", "self.waiting.add_request(request)")

    def test_forgetting_to_queue_it_again(self):
        self.assert_differs(3, SCHED, self.FN, "self.waiting.prepend_request(request)", "pass")


class BlockCase(StageCase):
    """Stages that blank blocks: write a wrong block in the place of vLLM's."""

    def with_block(self, name, new):
        block = next(b for b in self.track["stages"][self.stage]["blocks"] if b["name"] == name) if self.stage else None
        return self.differs(SCHED, put_block(self.vllm[SCHED], block, new))


class Stage8Test(BlockCase):
    stage = "8"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(9)
        self.assertEqual([s["state"]["preempted"] for s in self.ref["steps"][6:]], [[], ["E"], ["C"]])

    def test_forgetting_the_budget(self):
        self.assertEqual(self.with_block("how many tokens", "num_new_tokens = request.num_tokens_with_spec - request.num_computed_tokens\n")[0], 2)

    def test_always_the_last_one_loses(self):
        self.assertEqual(self.with_block("who loses", "preempted_req = self.running[-1]\n")[0], 8)

    def test_equal_priority_must_look_at_the_arrival(self):
        self.assertEqual(self.with_block("who loses", "preempted_req = max(self.running, key=lambda r: r.priority)\n")[0], 7)

    def test_not_taking_tokens_off_the_budget(self):
        self.assertEqual(self.with_block("write it down", "num_scheduled_tokens[request_id] = num_new_tokens\nreq_index += 1\n")[0], 2)

    def test_a_loop_that_never_moves_on(self):
        at, mine = self.with_block("write it down", "num_scheduled_tokens[request_id] = 0\n")
        self.assertEqual(at, 2)
        self.assertIn("did not finish", mine["error"])

    def test_an_empty_block_names_the_task(self):
        at, mine = self.differs(SCHED, lab.blanked_file(self.track, "8", SCHED))
        self.assertEqual(at, 2)
        self.assertIn("write 'how many tokens'", mine["error"])


class Stage9Test(BlockCase):
    stage = "9"

    def test_vllm_and_our_simple_answer(self):
        self.check_shared(7)

    def test_ignoring_that_chunks_are_off(self):
        self.assertEqual(self.with_block("the size of the chunk", "num_new_tokens = min(num_new_tokens, request_token_budget)\n")[0], 5)

    def test_not_taking_tokens_off_the_budget(self):
        good = "num_scheduled_tokens[request_id] = num_new_tokens\nrequest.status = RequestStatus.RUNNING\nrequest.num_computed_tokens = num_computed_tokens\n"
        self.assertEqual(self.with_block("let it in", good)[0], 1)


if __name__ == "__main__":
    unittest.main()
