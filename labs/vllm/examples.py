"""One small example per stage. It runs inside the vLLM environment, on vLLM's code or on the learner's.

Every step is a dict:
  call      what was called
  say       what should happen, in plain words
  fn, ran   which function this was, and which lines of its PLAN ran in this step
  state     what is compared with vLLM: the first step whose state differs is where the learner's code goes wrong
  show      extra things the picture needs. Never compared
  ask       sometimes: a question to guess the next step, for the website
"""
import sys

KIND = {"1": "calls", "2": "chain", "3": "list", "4": "pool", "5": "pool", "6": "queues", "7": "sched", "8": "sched", "9": "sched", "10": "sched",
        "b1": "pool", "b2": "sched", "b3": "chain", "b4": "pool"}
NEEDS_SCHEDULER = {"1", "7", "8", "9", "10", "b2", "b4"}      # these build a whole scheduler, so the recorder warms one up first

# The functions of each stage, as steps in words. The website shows these instead of the code, to not give it away.
PLAN = {
    "hash_block_tokens": ["Take the parent block's hash", "First block? Use the fixed starting hash instead",
                          "Put parent, tokens and extra keys together", "Hash them, and return the result"],
    "request_block_hasher": ["Skip the blocks that already have a hash", "Is there another full block of tokens?",
                             "Yes: hash it, with the previous hash as its parent", "No: stop, and return only the new hashes"],
    "popleft": ["Find the block after the fake head", "None left? Raise an error", "Link the head to the block behind it",
                "Clear the block's own links", "Count one block less"],
    "popleft_n": ["Walk n blocks from the head", "Clear each block's own links", "Link the head to the block that comes next",
                  "Count n blocks less"],
    "remove": ["Find the neighbours on both sides", "Link the neighbours to each other", "Clear the block's own links",
               "Count one block less"],
    "append": ["Find the last block, before the fake tail", "Link it to the new block, both ways",
               "Link the new block to the tail, both ways", "Count one block more"],
    "append_n": ["Start at the last block, before the fake tail", "Link each new block behind the one before",
                 "Link the final one to the tail, both ways", "Count n blocks more"],
    "prepend_n": ["Remember the first block", "Link each new block behind the head, in order",
                  "Link the final one to the old first block", "Count n blocks more"],
    "get_new_blocks": ["Not enough free blocks? Raise an error", "Take n blocks from the front of the free queue",
                       "Does a block still have a label? Remove the label", "Set each count to 1"],
    "touch": ["For each block:", "Is its count 0? Take it out of the free queue", "Add 1 to its count"],
    "free_blocks": ["Take 1 off each block's count", "Count still above 0? Leave the block alone",
                    "No label: put it at the front of the free queue", "Labelled: put it at the back of the free queue"],
    "get_computed_blocks": ["Is prefix caching off? Return nothing", "Leave at least one token to compute",
                            "Look up the longest cached prefix", "Return the blocks and how many tokens they cover"],
    "find_longest_cache_hit": ["Take the next block hash, in order", "Is a block with this hash in the cache?",
                               "Yes: keep it, and go on", "No: stop. Nothing after it can match"],
    "add_request": ["First come, first served: put it at the end", "Priority: put it in the heap, which keeps the smallest first"],
    "peek_request": ["Is the queue empty? Raise an error", "Return the next request, and leave it in the queue"],
    "pop_request": ["Take out the next request, and return it"],
    "prepend_request": ["First come, first served: put it at the front", "Priority: just add it. Its priority decides its place"],
    "_preempt_request": ["Give back all of its memory", "Mark it as preempted", "Forget its progress, but keep the tokens it wrote",
                         "Put it back at the front of the waiting queue"],
    "schedule, running requests": ["For each running request, oldest first:", "How many tokens does it need, and how many may it have?",
                                   "No memory left? Choose who loses, and try again", "Write down its tokens, and take them off the budget"],
    "schedule, waiting requests": ["For each waiting request, in order, while there is budget:", "How many tokens does it need, and how many may it have?",
                                   "Its prompt must run in one piece, but does not fit? Stop here", "Let it in: write down its tokens, and take them off the budget"],
}


class Broken(Exception):
    """The learner's code left things in a state we cannot draw. The message is for the learner."""


def _got(result, function: str):
    if result is None:
        raise Broken(f"{function}() returned nothing. Did you forget 'return'?")
    return result


def _hasher(size):
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    kv_cache_utils.init_none_hash(sha256)
    return _got(kv_cache_utils.get_request_block_hasher(size, sha256), "get_request_block_hasher")


def _request(name, tokens, hasher, max_tokens=17, **kw):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, eos_token_id=100)
    return Request(request_id=name, prompt_token_ids=tokens, sampling_params=params, pooling_params=None, block_hasher=hasher, **kw)


# --------------------------------------------------------------------------------- stage 1: a tour, traced from a real run
# (function, the stage that rebuilds it, what it does). The order is checked against what vLLM really calls.
TOUR = [
    ("Request.update_block_hashes", "2", "The prompt has 10 tokens. vLLM cuts it into blocks of 4, and gives each full block a hash. The hash is how others will find it later."),
    ("Scheduler.add_request", None, "The request joins the waiting queue. Nothing runs yet."),
    ("Scheduler.schedule", None, "The engine starts a step. The scheduler decides which requests run, and how many tokens each one may compute."),
    ("KVCacheManager.get_computed_blocks", "5", "First question for a new request: has another request already computed the start of this prompt?"),
    ("FullAttentionManager.find_longest_cache_hit", "5", "It looks up the block hashes, one by one. This is the first request, so nothing is found."),
    ("KVCacheManager.allocate_slots", None, "The request needs memory for all 10 tokens. That is 3 blocks of 4."),
    ("BlockPool.get_new_blocks", "4", "The block pool hands out 3 free blocks, and marks each one as used by one request."),
    ("FreeKVCacheBlockQueue.popleft_n", "3", "The blocks come off the front of the free queue."),
    ("BlockPool.cache_full_blocks", None, "The two full blocks are labelled with their hashes. From now on, other requests can find them."),
    ("Scheduler.update_from_output", None, "The model has run, and gives back one new token. The scheduler adds it to the request."),
    ("Request.update_block_hashes", "2", "New token, so vLLM checks again: is another block full? Not yet, so there is no new hash."),
    ("Scheduler.schedule", None, "The next step. The request now needs only one token at a time."),
    ("Scheduler.update_from_output", None, "The second token arrives. That is all this request asked for, so it is finished."),
    ("KVCacheManager.free", None, "The request gives back its blocks."),
    ("BlockPool.free_blocks", "4", "No other request uses them, so every count goes to 0. The two labelled blocks keep their contents, in case someone needs them."),
    ("FreeKVCacheBlockQueue.append_n", "3", "The labelled blocks join the back of the free queue, to be kept as long as possible."),
]


def stage_1(send):
    from tests.v1.core.utils import create_requests
    from vllm.v1.outputs import ModelRunnerOutput
    scheduler = make_scheduler(max_num_batched_tokens=64, num_blocks=20, enable_prefix_caching=True)
    calls, depth = [], 0

    def trace(frame, event, arg):
        nonlocal depth
        code = frame.f_code
        name = code.co_qualname
        if name not in names:
            return
        if event == "call":
            calls.append((name, sys.modules[frame.f_globals["__name__"]].__name__.replace(".", "/") + ".py", depth))
            depth += 1
        elif event == "return":
            depth -= 1

    names = {name for name, _, _ in TOUR}
    sys.setprofile(trace)
    try:
        request, = create_requests(num_requests=1, num_tokens=10, max_tokens=2, block_size=4)
        scheduler.add_request(request)
        for _ in range(2):
            output = scheduler.schedule()
            scheduler.update_from_output(output, ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[5]]))
    finally:
        sys.setprofile(None)
    at = 0
    for name, stage, say in TOUR:                      # calls we do not mention may come in between, but never out of order
        while at < len(calls) and calls[at][0] != name:
            at += 1
        if at == len(calls):
            raise Broken(f"The tour is out of date: vLLM did not call {name} in this order.")
        _, file, level = calls[at]
        at += 1
        send({"call": f"{name}()", "say": say, "fn": "", "ran": [], "ask": None, "state": {},
              "show": {"file": file, "name": name, "depth": level, "stage": stage}})


# ------------------------------------------------------------------------------------------- stage 2: hashes in a chain
def stage_2(send):
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils as u
    SIZE = 4
    words = {}

    def ids(text):
        return [words.setdefault(w, len(words) + 1) for w in text.split()]

    texts = {"A": "You are a helpful bot . What is a GPU ?", "B": "You are a helpful bot . Tell me a joke now",
             "C": "We are a helpful bot . What is a GPU ?"}
    hashes, tokens = {}, {}

    def snap(call, say, fn="", ran=(), hot=(), ask=None):
        send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask,
              "state": {"hashes": {k: [h.hex()[:6] if isinstance(h, bytes) else repr(h)[:12] for h in v] for k, v in hashes.items()}},
              "show": {"tokens": {k: list(v) for k, v in tokens.items()}, "size": SIZE, "hot": list(hot)}})

    hasher = _hasher(SIZE)
    a = texts["A"].split()
    tokens["A"], hashes["A"] = a, []
    snap("Before any hashing", "Request A has 11 tokens. They are cut into blocks of 4, so there are two full blocks and one with room for one more.")
    first = _got(u.hash_block_tokens(sha256, None, ids(texts["A"])[:4]), "hash_block_tokens")
    hashes["A"] = [first]
    snap("hash_block_tokens(no parent, block 1)", "The first block has no block before it, so its parent is a fixed starting hash.",
         "hash_block_tokens", [0, 1, 2, 3], [["A", 0]])
    hashes["A"] = [first, u.hash_block_tokens(sha256, first, ids(texts["A"])[4:8])]
    snap("hash_block_tokens(block 1's hash, block 2)", "Block 2 mixes in the hash of block 1. So its hash stands for all 8 tokens up to here, not just its own 4.",
         "hash_block_tokens", [0, 2, 3], [["A", 1]])
    ra = _request("A", ids(texts["A"]), hasher)
    hashes["A"] = list(ra.block_hashes)
    snap("hasher(request A)", "The hasher does the same for a whole request. It gives two hashes. The last 3 tokens are not a full block, so they get none yet.",
         "request_block_hasher", [1, 2, 3], [["A", 0], ["A", 1]])
    ra.append_output_token_ids(ids("A"))
    tokens["A"], hashes["A"] = [*a, "A"], list(ra.block_hashes)
    snap("hasher(request A) after one new token", "A writes one more token, and block 3 is now full. The hasher skips the two blocks it already did, and returns only the new hash.",
         "request_block_hasher", [0, 1, 2, 3], [["A", 2]])
    rb = _request("B", ids(texts["B"]), hasher)
    tokens["B"], hashes["B"] = texts["B"].split(), list(rb.block_hashes)
    snap("hasher(request B)", "B starts with the same 4 tokens, so its first hash is the same as A's. Its second block has a different token, so that hash differs.",
         "request_block_hasher", [1, 2, 3], [["B", 0], ["B", 1]])
    rc = _request("C", ids(texts["C"]), hasher)
    tokens["C"], hashes["C"] = texts["C"].split(), list(rc.block_hashes)
    snap("hasher(request C)", "C differs from A in one word only, the first. But every later hash has the first one inside it, so none of C's hashes match A's.",
         "request_block_hasher", [1, 2, 3], [["C", 0], ["C", 1]],
         {"q": "Request C is the same as A, except for its very first word. How many of C's hashes will match A's?",
          "options": ["None", "One", "Two"], "answer": 0, "no": "Each hash has the hash before it mixed in. What does that do to block 2?"})


# --------------------------------------------------------------------------------------------- stage 3: the linked list
def stage_3(send):
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock
    N = 6
    blocks = {i: KVCacheBlock(i) for i in range(1, N + 1)}
    q = FreeKVCacheBlockQueue(list(blocks.values()))
    out = []

    def walk(start, end, link, way):
        ids, b = [], getattr(start, link)
        while b is not end:
            if b is None:
                return [*ids, "broken"]
            ids.append(b.block_id)
            if len(ids) > N:
                raise Broken(f"Going {way}, your queue loops back on itself and never reaches the end.")
            b = getattr(b, link)
        return ids

    def snap(call, say, fn="", ran=(), hot=(), ask=None):
        head, tail = q.fake_free_list_head, q.fake_free_list_tail
        inside = set(walk(head, tail, "next_free_block", "forward"))
        send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask,
              "state": {"forward": walk(head, tail, "next_free_block", "forward"),
                        "backward": walk(tail, head, "prev_free_block", "backward"), "count": q.num_free_blocks,
                        "out": list(out),
                        "links_left": [i for i, b in blocks.items() if i not in inside
                                       and (b.prev_free_block is not None or b.next_free_block is not None)]},
              "show": {"hot": list(hot)}})

    def ids(got):
        return [b.block_id for b in got]

    snap("Before anything", "Six free blocks in a row. Each one knows the block before it and the block after it. A fake head and a fake tail mark the ends.")
    out += ids([_got(q.popleft(), "popleft")])
    snap("popleft()", "Block 1 leaves from the front. The head now points at block 2, and block 2 points back at the head.",
         "popleft", [0, 2, 3, 4], [1])
    out += ids(_got(q.popleft_n(2), "popleft_n"))
    snap("popleft_n(2)", "Blocks 2 and 3 leave together. The head now points at block 4.", "popleft_n", [0, 1, 2, 3], [2, 3])
    q.remove(blocks[5])
    out.append(5)
    snap("remove(block 5)", "Block 5 leaves from the middle. Its neighbours 4 and 6 now point at each other. No other block changes, however long the queue is.",
         "remove", [0, 1, 2, 3], [5],
         {"q": "Block 5 sits between 4 and 6. When it leaves from the middle, which blocks must change their links?",
          "options": ["Only 4 and 6 (and 5 itself)", "Every block behind it", "The head and the tail"], "answer": 0,
          "no": "Each block only knows its two neighbours."})
    q.append(blocks[1])
    out.remove(1)
    snap("append(block 1)", "Block 1 comes back, at the end of the queue. vLLM left this function in place for you, as an example.",
         "append", [0, 1, 2, 3], [1])
    q.append_n([blocks[2], blocks[3]])
    out.remove(2), out.remove(3)
    snap("append_n([2, 3])", "Blocks 2 and 3 join the end, in this order.", "append_n", [0, 1, 2, 3], [2, 3])
    q.prepend_n([blocks[5]])
    out.remove(5)
    snap("prepend_n([5])", "Block 5 goes to the front, so it will be the next one out.", "prepend_n", [0, 1, 2, 3], [5])
    out += ids(q.popleft_n(6))
    snap("popleft_n(6)", "All six leave. The head and the tail point at each other, and the count is 0.", "popleft_n", [0, 1, 2, 3], [5, 4, 6, 1, 2, 3])


# --------------------------------------------------------------------------------------------- stages 4 and 5: the pool
def _free_ids(pool, limit):
    """Follow the links of the free queue, and give up if they never reach the end."""
    ids, block = [], pool.free_block_queue.fake_free_list_head.next_free_block
    while block is not None and block.next_free_block is not None:
        ids.append(block.block_id)
        if len(ids) > limit:
            raise Broken("Your free queue loops back on itself.")
        block = block.next_free_block
    return ids


def _pool_state(pool, read_label):
    blocks = [b for b in pool.blocks if not b.is_null]
    return {"refs": {str(b.block_id): b.ref_cnt for b in blocks},
            "labels": {str(b.block_id): read_label(b.block_hash) for b in blocks if b.block_hash is not None},
            "free": _free_ids(pool, len(blocks))}


def stage_4(send):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash, get_block_hash, make_block_hash_with_group_id
    pool = BlockPool(num_gpu_blocks=9, enable_caching=True, hash_block_size=4)      # vLLM keeps block 0 for itself
    users = {str(i): [] for i in range(1, 9)}
    tokens = dict.fromkeys(users, 0)

    def snap(call, say, who="", fn="", ran=(), hot=(), ask=None):
        send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask,
              "state": _pool_state(pool, lambda h: get_block_hash(h).decode()),
              "show": {"request": who, "hot": [b.block_id for b in hot], "used_by": {k: list(v) for k, v in users.items()},
                       "tokens": dict(tokens)}})

    def get(who, sizes, say, ran, ask=None):
        new = _got(pool.get_new_blocks(len(sizes)), "get_new_blocks")
        for b, n in zip(new, sizes):
            users[str(b.block_id)], tokens[str(b.block_id)] = [who], n
        snap(f"get_new_blocks({len(sizes)}) for {who}", say, who, "get_new_blocks", ran, new, ask)
        return new

    def label(who, pairs, say):
        for b, text in pairs:
            pool._insert_block_hash(make_block_hash_with_group_id(BlockHash(text.encode()), 0), b, None)
        snap(f"cache_full_blocks() for {who}", say, who, hot=[b for b, _ in pairs])

    def touch(who, blocks, say, ran, ask=None):
        pool.touch(blocks)
        for b in blocks:
            users[str(b.block_id)].append(who)
        snap(f"touch({[b.block_id for b in blocks]}) for {who}", say, who, "touch", ran, blocks, ask)

    def free(who, blocks, say, ran, ask=None):
        pool.free_blocks(blocks)
        for b in blocks:
            users[str(b.block_id)].remove(who)
        snap(f"free_blocks({[b.block_id for b in blocks]}) from {who}", say, who, "free_blocks", ran, blocks, ask)

    snap("Before any request", "Eight free blocks wait in the free queue. New blocks always come from the front.")
    a = get("A", [4, 4, 2], "Request A arrives and needs 3 blocks. They come off the front, each now used by one request.", [1, 3])
    a0, a1, a2 = (b.block_id for b in a)
    label("A", [(a[0], "sys"), (a[1], "ask-A")],
          f"A's first two blocks are full, so vLLM labels them. Later requests can find them by label. Block {a2} is only half full, so it gets none.")
    touch("B", [a[0]], f"Request B starts with the same system prompt, so it shares block {a0}. Two requests use it now, and nothing is recomputed.", [0, 2])
    b = get("B", [4, 3], "B takes 2 new blocks for the part of its prompt that differs.", [1, 3])
    label("B", [(b[0], "ask-B")], "B's full block gets a label too.")
    free("A", [a[2], a[1], a[0]],
         f"A is done. Block {a0} stays, because B still uses it. Unlabelled block {a2} goes to the front to be reused first. Labelled block {a1} goes to the back, to be kept longest.",
         [0, 1, 2, 3], {"q": f"A finishes and gives back blocks {a2}, {a1} and {a0}. Which one stays in use?",
                        "options": [f"Block {a0}", f"Block {a1}", f"Block {a2}"], "answer": 0, "no": "Check who else is using that block."})
    touch("C", [a[0], a[1]], f"Request C sends A's prompt again. Block {a1} is free but still labelled, so C pulls it out of the queue and reuses it.", [0, 1, 2])
    c = get("C", [2], "C takes one new block from the front of the queue.", [1, 3])
    free("C", [c[0], a[1], a[0]], "C is done. Its blocks go back exactly where they were after A left.", [0, 1, 2, 3])
    get("D", [4] * 5, f"D takes the whole queue. Block {a1} was last, so it survived longest, but now its label is removed. A's prompt must be computed again next time.",
        [1, 2, 3], {"q": "D needs 5 blocks. Which label will be lost?", "options": ["sys", "ask-A", "ask-B"], "answer": 1,
                    "no": "Only blocks waiting in the free queue can be taken. Is that one in it?"})


def stage_5(send):
    import torch
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_block_hash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    SIZE = 4
    spec = AttentionSpec(block_size=SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
    group = KVCacheGroup({"layer": spec}, FullAttentionManager.config(), SIZE, spec.dcp_sharded)
    manager = KVCacheManager(
        KVCacheConfig(num_blocks=9, kv_cache_tensors=[], kv_cache_groups=[group]),
        max_model_len=64, enable_caching=True, hash_block_size=SIZE, scheduler_block_size=SIZE)
    pool, names = manager.block_pool, {}
    users = {str(i): [] for i in range(1, 9)}
    tokens = dict.fromkeys(users, 0)
    hasher = _hasher(SIZE)
    prompts = {"A": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "B": [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13], "C": [1, 2, 3, 4, 5, 6, 7, 8],
               "D": [20, 21, 22, 23, 5, 6, 7, 8, 9]}

    def snap(call, say, who="", fn="", ran=(), look=None, hit=None, count=None, hot=(), ask=None):
        state = _pool_state(pool, lambda h: names.get(get_block_hash(h), "?"))
        if hit is not None:
            state |= {"hit": hit, "hit_tokens": count}
        send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask, "state": state,
              "show": {"request": who, "hot": list(hot), "used_by": {k: list(v) for k, v in users.items()}, "tokens": dict(tokens),
                       "look": look}})

    def ask_cache(who, say, note, ran, ask=None, fn="find_longest_cache_hit"):
        r = _request(who, prompts[who], hasher)
        for i, h in enumerate(r.block_hashes):
            names.setdefault(h, f"{who}{i + 1}")
        found, count, _ = _got(manager.get_computed_blocks(r), "get_computed_blocks")
        hit = [b.block_id for b in found.blocks[0]]
        n = -(-len(prompts[who]) // SIZE)
        look = [{"tokens": prompts[who][i * SIZE:(i + 1) * SIZE], "block": hit[i] if i < len(hit) else None, "note": note[i]} for i in range(n)]
        snap(f"get_computed_blocks({who})", say, who, fn, ran, look, hit, count, hit, ask)
        return r, found, count

    snap("Before any request", "The cache is empty. All 8 blocks are free, and none has a label.")
    a, found, count = ask_cache("A", "Request A looks up its first block. Nothing is cached yet, so the search stops at once: 0 tokens found.",
                                ["not found", "not checked", "not full"], [0, 1, 3])
    new = manager.allocate_slots(a, len(prompts["A"]), count, found)
    for b, n in zip(new.blocks[0], [4, 4, 2]):
        users[str(b.block_id)], tokens[str(b.block_id)] = ["A"], n
    snap("allocate_slots(A)", "A gets 3 new blocks and fills them. The two full ones are labelled A1 and A2, so others can find them.", "A",
         hot=[b.block_id for b in new.blocks[0]])
    ask_cache("B", "B starts with the same 8 tokens. Both full blocks are found, so B can skip 8 tokens of work.",
              ["found", "found", "not full"], [0, 1, 2])
    ask_cache("C", "C has exactly those 8 tokens, yet only 4 are used. vLLM must compute at least one token to have something to continue from, and it reuses whole blocks only.",
              ["found", "left to compute"], [1, 2, 3],
              {"q": "C's prompt is exactly the 8 cached tokens. How many of them will it reuse?", "options": ["8", "4", "0"], "answer": 1,
               "no": "The model needs at least one token to run, or there is no next token. And only whole blocks can be reused."},
              fn="get_computed_blocks")
    ask_cache("D", "D's second block has the same tokens as A2, but its first block differs. The first lookup fails, and the search stops there.",
              ["not found", "not checked", "not full"], [0, 1, 3],
              {"q": "D has different tokens in block 1, but the same tokens as A in block 2. What is found?",
               "options": ["Only block 2", "Nothing", "Both blocks"], "answer": 1, "no": "Remember stage 2: what is mixed into block 2's hash?"})


# ------------------------------------------------------------------------------------------------ stage 6: two queues
def stage_6(send):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
    fcfs, priority = create_request_queue(SchedulingPolicy.FCFS), create_request_queue(SchedulingPolicy.PRIORITY)
    info = {"A": 2, "B": 0, "C": 1, "D": 0}
    r = {name: _request(name, [1, 2, 3], None, priority=p, arrival_time=float(i)) for i, (name, p) in enumerate(info.items())}
    taken = {"fcfs": [], "priority": []}

    def names(queue, which):
        first, again = ([x.request_id for x in queue] for _ in range(2))
        if first != again:
            raise Broken(f"Looking at the {which} queue changed it. Your __iter__ must not take requests out.")
        return first

    def snap(call, say, fn="", ran=(), hot=(), ask=None, answer=None):
        send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask,
              "state": {"fcfs": names(fcfs, "first come, first served"), "priority": names(priority, "priority"),
                        "taken": {k: list(v) for k, v in taken.items()}, "answer": answer},
              "show": {"priorities": info, "hot": list(hot)}})

    snap("Before any request", "Two empty queues. The top one is first come, first served. The bottom one is by priority, and a smaller number is more important.")
    for q in (fcfs, priority):
        q.add_request(r["A"])
    snap("add_request(A)", "Request A arrives first, with priority 2.", "add_request", [0, 1], ["A"])
    for name in "BCD":
        for q in (fcfs, priority):
            q.add_request(r[name])
    snap("add_request(B), then C, then D", "Three more arrive: B and D with priority 0, and C with priority 1. One queue keeps the order of arrival. In the other, B is now first. D has the same priority, but came later.",
         "add_request", [0, 1], ["B", "C", "D"],
         {"q": "B (priority 0), C (priority 1) and D (priority 0) arrive after A (priority 2). Who is first in the priority queue?",
          "options": ["A, it came first", "B", "D"], "answer": 1, "no": "The smallest number wins. If two are equal, the earlier one wins."})
    nxt = [_got(q.peek_request(), "peek_request").request_id for q in (fcfs, priority)]
    snap("peek_request()", "Look at who is next, without taking them out. The scheduler does this to see if the next request fits.", "peek_request", [1], nxt, answer=nxt)
    for k, q in (("fcfs", fcfs), ("priority", priority)):
        taken[k].append(_got(q.pop_request(), "pop_request").request_id)
    snap("pop_request()", "Take the next one out. The first queue gives A, the other one B.", "pop_request", [0], ["A", "B"])
    fcfs.prepend_request(r["A"])
    priority.prepend_request(r["B"])
    taken["fcfs"].remove("A"), taken["priority"].remove("B")
    snap("prepend_request()", "The requests that were taken out could not run after all, and come back. In the first queue, A goes to the front. In the other, B's priority puts it first again.",
         "prepend_request", [0, 1], ["A", "B"])


# ------------------------------------------------------------------------------------- stages 7 to 9: a small scheduler
def make_scheduler(**kw):
    from pathlib import Path

    from tests.v1.core.utils import create_scheduler
    return create_scheduler(model=str(Path(__file__).parent / "tiny-model"), skip_tokenizer_init=True, max_num_seqs=4, max_model_len=64,
                            block_size=4, **kw)


class Engine:
    """vLLM's scheduler, with a pretend model that always writes the same token."""

    def __init__(self, send, budget, blocks=40, title="", **kw):
        self.send, self.budget, self.title, self.requests, self.history = send, budget, title, {}, []
        self.scheduler = make_scheduler(max_num_batched_tokens=budget, num_blocks=blocks + 1, **kw)      # vLLM keeps one
        self.blocks = blocks
        self.hasher = _hasher(4) if kw.get("enable_prefix_caching") else None

    def add(self, name, prompt, write, priority=0):
        self.requests[name] = r = _request(name, list(range(1, prompt + 1)), self.hasher, write, priority=priority, arrival_time=float(len(self.requests)))
        self.scheduler.add_request(r)

    def snap(self, call, say, tokens=None, preempted=(), fn="", ran=(), ask=None):
        s, kv = self.scheduler, self.scheduler.kv_cache_manager
        if tokens is not None:
            self.history.append({"tokens": tokens, "preempted": list(preempted)})
        self.send({"call": call, "say": say, "fn": fn, "ran": list(ran), "ask": ask,
                   "state": {"tokens": tokens or {}, "running": [r.request_id for r in s.running], "waiting": [r.request_id for r in s.waiting],
                             "preempted": list(preempted), "free": kv.block_pool.get_num_free_blocks(),
                             "done": [n for n, r in self.requests.items() if r.is_finished()],
                             "progress": {n: [r.num_computed_tokens, r.num_tokens] for n, r in self.requests.items()},
                             "times_preempted": {n: r.num_preemptions for n, r in self.requests.items() if r.num_preemptions}},
                   "show": {"budget": self.budget, "blocks": self.blocks, "history": list(self.history), "title": self.title,
                            "priorities": {n: r.priority for n, r in self.requests.items()} if len({r.priority for r in self.requests.values()}) > 1 else {}}})

    def step(self, say, fn="", ran=(), ask=None):
        """One engine step: schedule, draw, then let the pretend model write."""
        from vllm.v1.outputs import ModelRunnerOutput
        out = self.scheduler.schedule()
        tokens = dict(out.num_scheduled_tokens)
        self.snap(f"schedule(), step {len(self.history) + 1}", say, tokens, sorted(out.preempted_req_ids or ()), fn, ran, ask)
        wrote = [[7] if self.requests[n].num_computed_tokens >= self.requests[n].num_tokens else [] for n in tokens]
        self.scheduler.update_from_output(out, ModelRunnerOutput(req_ids=list(tokens), sampled_token_ids=wrote))


def stage_7(send):
    e = Engine(send, budget=16, blocks=4, enable_prefix_caching=False)
    fn = "_preempt_request"
    e.add("A", 7, 4)
    e.add("B", 7, 4)
    e.add("C", 3, 2)
    e.snap("Before the first step", "Three requests wait. There are only 4 blocks of memory, with room for 4 tokens each.")
    e.step("A and B each have a prompt of 7 tokens, and get 2 blocks. All the memory is in use now, so C must wait.")
    e.step("A and B compute one token each. Their blocks are full now.")
    e.step("A needs a third block, and there is none. So B, the last one that came in, must give back its memory. Its progress is 0 again. It goes to the front of the queue, before C, because it has waited before.",
           fn, [0, 1, 2, 3], {"q": "Both running requests need one more block, and no block is free. What does vLLM do?",
                              "options": ["Both wait", "The last one that came in gives back its memory", "It writes over old tokens"], "answer": 1,
                              "no": "If both wait, nobody ever gives memory back, and nothing moves again."})
    e.step("A goes on alone. B needs 3 blocks to start again, and only 1 is free. So it waits, and C waits behind it.")
    e.step("A is done, and its memory is free. B starts again. It computes its 7 prompt tokens and the 2 it had already written, all at once: 9 tokens. The user of B sees only a short pause. C comes in too.")


def stage_8(send):
    fn = "schedule, running requests"
    e = Engine(send, budget=12, enable_prefix_caching=False)
    e.add("A", 5, 9)
    e.add("B", 20, 3)
    e.snap("Before the first step", "In every step, the model may compute 12 tokens in total. That is the budget. A has a short prompt, B a long one.")
    e.step("A takes 5 tokens. B needs 20, but only 7 are left, so it gets a first piece. Letting them in is stage 9.")
    e.step("Now both are running. A is writing, so it needs only 1 token. B is still reading its prompt, and gets the other 11.", fn, [0, 1, 3],
           {"q": "The budget is 12. A is writing, and needs 1 token. B still has 13 tokens of its prompt to read. How many does B get?",
            "options": ["13", "11", "12"], "answer": 1, "no": "A comes first, and takes its token off the budget."})
    e.step("B needs only its last 2 tokens. The rest of the budget stays unused, because nobody is waiting.", fn, [0, 1, 3])
    p = Engine(send, budget=12, blocks=5, title="A new example: requests with priorities", enable_prefix_caching=False, scheduling_policy="priority")
    p.add("C", 7, 5, priority=1)
    p.snap("A second scheduler, by priority", "Now requests have priorities, and a smaller number is more important. C has priority 1. There are only 5 blocks of memory, with room for 4 tokens each.")
    p.step("C is alone, and computes its prompt of 7 tokens.")
    p.add("D", 7, 5, priority=0)
    p.add("E", 3, 5, priority=1)
    p.step("Two more arrive: D with priority 0, and E with priority 1. C writes 1 token, D and E read their prompts. All 5 blocks are in use now.", fn, [0, 1, 3])
    p.step("C needs a new block, and none is free. C and E are equally important, but E came later. So E loses its memory, and C gets the block.", fn, [0, 1, 2, 3])
    p.step("Now D needs a block, and again none is free. D came later than C, but C is less important. So C loses its memory, and D goes on.", fn, [0, 1, 2, 3],
           {"q": "C (priority 1) came first. D (priority 0) came later. D needs a block, and none is free. Who loses its memory?",
            "options": ["D, the last one that came in", "C, the less important one", "Both"], "answer": 1, "no": "This scheduler goes by priority, not by who came first."})


def stage_9(send):
    fn = "schedule, waiting requests"
    e = Engine(send, budget=12, enable_prefix_caching=False)
    e.add("A", 5, 4)
    e.add("B", 20, 2)
    e.add("C", 4, 2)
    e.snap("Before the first step", "Three requests wait. The budget is 12 tokens for each step.")
    e.step("A comes in with all 5 tokens. B is too long for what is left, so it comes in with a chunk of 7. The budget is used up, and C must wait.", fn, [0, 1, 3],
           {"q": "A needs 5 tokens, B needs 20 and C needs 4. The budget is 12. What happens to C in the first step?",
            "options": ["It runs, because it is short", "It waits, because B takes the rest of the budget", "It takes B's place"], "answer": 1,
            "no": "Requests come in one after the other. B is before C, and may take a part of what it needs."})
    e.step("Running requests go first: 1 token for A, and 11 more for B. Again nothing is left for C.")
    e.step("B needs only 2 more tokens. Now there is room, and C comes in with its whole prompt.", fn, [0, 1, 3])
    n = Engine(send, budget=64, title="A new example: chunked prefill is off", enable_prefix_caching=False, enable_chunked_prefill=False)
    n.add("D", 40, 2)
    n.add("E", 40, 2)
    n.snap("A second scheduler, without chunks", "Now a prompt must run in one piece. The budget is 64 tokens. D and E have 40 each.")
    n.step("D comes in. For E, 24 tokens are left, and it needs 40. It may not be cut, so it waits.", fn, [0, 1, 2, 3])
    n.step("D writes 1 token. Now 63 are left, so E fits in one piece.", fn, [0, 1, 3])


def stage_10(send):
    e = Engine(send, budget=16, blocks=6, enable_prefix_caching=True)
    e.add("A", 9, 6)
    e.add("B", 6, 6)
    e.snap("Before the first step", "Everything at once: a budget of 16 tokens, 6 blocks of memory, and a cache for prompts. A and B wait. In this example, all prompts begin with the same tokens.")
    e.step("A computes its 9 tokens. B has 6, but its first block is the same as A's. So it shares that block, and computes only 2. The hashes, the cache search, the block pool and the scheduler all did their part.")
    e.step("Both write, one token each.")
    e.step("And one more.")
    e.add("C", 11, 2)
    e.step("C arrives with 11 tokens. Two of its blocks are already in the cache, so it computes only 3. Now all the memory is in use.",
           ask={"q": "C has a prompt of 11 tokens, and the same beginning as A. Blocks hold 4 tokens. How many tokens must C compute?",
                "options": ["11", "7", "3"], "answer": 2, "no": "Whole blocks of the prompt that A has already computed can be shared."})
    e.step("A needs one more block, and nothing is free. C came in last, so it loses its memory, and goes back to the queue.")
    e.step("A and B write their last tokens. C waits.")
    e.step("A and B are done. C comes back with 12 tokens to compute. But the first 8 are still in the cache, so it needs only 4. Being preempted cost it very little.")


# ------------------------------------------------------------------------------- the bugs: what should happen in each report
def bug_1(send):
    from vllm.v1.core.block_pool import BlockPool
    pool = BlockPool(num_gpu_blocks=9, enable_caching=False, hash_block_size=4)
    users, tokens = {str(i): [] for i in range(1, 9)}, {str(i): 0 for i in range(1, 9)}

    def snap(call, say, who="", hot=(), ask=None):
        send({"call": call, "say": say, "fn": "", "ran": [], "ask": ask, "state": _pool_state(pool, str),
              "show": {"request": who, "hot": [b.block_id for b in hot], "used_by": {k: list(v) for k, v in users.items()}, "tokens": dict(tokens)}})

    def get(who, sizes, say, ask=None):
        new = _got(pool.get_new_blocks(len(sizes)), "get_new_blocks")
        for b, n in zip(new, sizes):
            users[str(b.block_id)], tokens[str(b.block_id)] = [who], n
        snap(f"{who} arrives", say, who, new, ask)
        return new

    snap("Before any request", "The prompt cache is turned off, so no block will ever get a label. Eight free blocks wait in the free queue.")
    a = get("A", [4, 4, 2], "Request A gets 3 blocks from the front of the queue.")
    pool.free_blocks(reversed(a))
    for b in a:
        users[str(b.block_id)].remove("A")
    snap("A is done", "A's 3 blocks are free again. Nobody can find their contents later, so there is no reason to keep them. They go to the front of the queue, to be used again first.", "A", a,
         {"q": "A is done. Its 3 blocks have no labels. Where should they go in the free queue?", "options": ["To the front", "To the back"], "answer": 0,
          "no": "The back is for blocks worth keeping. Can anybody still find these?"})
    get("B", [4, 1], "Request B gets blocks that were in use a moment ago. The other blocks have never been touched.")


def bug_2(send):
    e = Engine(send, budget=64, blocks=4, enable_prefix_caching=False, scheduling_policy="priority")
    e.add("A", 3, 6, priority=0)
    e.add("B", 3, 6, priority=5)
    e.snap("Before the first step", "There are 4 blocks of memory, with room for 4 tokens each. A is important, with priority 0. B is a long report, with priority 5.")
    e.step("Both come in, and get one block each.")
    e.add("C", 2, 6, priority=0)
    e.step("C arrives. It is important too, and gets the third block. A and B write one token each, and their blocks are full now.")
    e.step("A needs a second block, and takes the last free one. B needs one too, and there is none. B is the least important, so B itself loses its memory. C still has room in its block, so it goes on in the same step.",
           ask={"q": "A takes the last free block. B needs one too, but B is the least important request, so it loses its memory. C needs no new block. What happens to C in this step?",
                "options": ["It goes on", "It waits for the next step"], "answer": 0, "no": "C has all the memory it needs, and there is budget left. Is there any reason to wait?"})
    e.step("A and C write one more token each.")


def bug_3(send):
    from vllm.lora.request import LoRARequest
    hasher, words, ids = _hasher(4), "What is a GPU ?".split()[:4], [1, 2, 3, 4]
    seen, tokens, hashes = [], {}, {}

    def ask(who, say, question=None, **kw):
        got = [seen.index(h) if h in seen else seen.append(h) or len(seen) - 1 for h in _request(who, ids, hasher, **kw).block_hashes]
        tokens[who], hashes[who] = words, [f"hash {i + 1}" for i in got]     # numbered, because any good fix may give other hashes
        send({"call": f"Request {who}", "say": say, "fn": "", "ran": [], "ask": question, "state": {"hashes": {k: list(v) for k, v in hashes.items()}},
              "show": {"tokens": dict(tokens), "size": 4, "hot": [[who, 0]], "numbered": True}})

    ask("A", "Request A uses no adapter and no salt. Its block gets the first hash.")
    ask("B", "Request B has the same tokens, but it uses the adapter 'blue'. An adapter changes what the model computes, so B needs its own hash.",
        lora_request=LoRARequest(lora_name="blue", lora_int_id=1, lora_path="/adapters/blue"))
    ask("C", "Request C uses no adapter, but its cache salt is the word 'blue'. It has nothing to do with B, so it gets a third hash.",
        {"q": "Request C has the same tokens, no adapter, and the salt 'blue'. May it share a block with B, which uses the adapter 'blue'?",
         "options": ["Yes, the word is the same", "No, never"], "answer": 1, "no": "B's results were computed with an adapter. C did not ask for it."}, cache_salt="blue")
    ask("D", "Request D has the salt 'blue' too. It is from the same customer as C, so these two may share.", cache_salt="blue")


def bug_4(send):
    from vllm.v1.core.kv_cache_utils import get_block_hash
    from vllm.v1.outputs import ModelRunnerOutput
    scheduler = make_scheduler(max_num_batched_tokens=12, num_blocks=9, long_prefill_token_threshold=6, enable_prefix_caching=True, scheduling_policy="priority")
    manager, hasher, names, requests = scheduler.kv_cache_manager, _hasher(4), {}, {}
    blocks_of = manager.coordinator.single_type_managers[0].req_to_blocks
    tokens = {str(i): 0 for i in range(1, 9)}

    def new(name, prompt, priority):
        r = _request(name, prompt, hasher, 9, priority=priority, arrival_time=float(len(requests)))
        requests[name] = r
        for i, h in enumerate(r.block_hashes):
            names.setdefault(h, f"{name}{i + 1}")
        return r

    def snap(call, say, who="", hot=(), ask=None, look=None, hit=None, count=None):
        state = _pool_state(manager.block_pool, lambda h: names.get(get_block_hash(h), "?"))
        if hit is not None:
            state |= {"hit": hit, "hit_tokens": count}
        used = {str(i): [n for n in requests if any(b.block_id == i for b in blocks_of.get(n, ()))] for i in range(1, 9)}
        send({"call": call, "say": say, "fn": "", "ran": [], "ask": ask, "state": state,
              "show": {"request": who, "hot": list(hot), "used_by": used, "tokens": dict(tokens), "look": look}})

    def step(call, say, who, ask=None):
        out = scheduler.schedule()
        ran = list(out.num_scheduled_tokens)
        for n in ran:                                  # what the model really computes, block by block
            for i, b in enumerate(blocks_of[n]):
                tokens[str(b.block_id)] = max(0, min(4, requests[n].num_computed_tokens - 4 * i))
        snap(call, say, who, [b.block_id for n in ran for b in blocks_of[n]], ask)
        wrote = [[7] if requests[n].num_computed_tokens >= requests[n].num_tokens else [] for n in ran]
        scheduler.update_from_output(out, ModelRunnerOutput(req_ids=ran, sampled_token_ids=wrote))

    prompt = list(range(20, 42))
    snap("Before any request", "Eight free blocks, with room for 4 tokens each. The scheduler goes by priority, and the prompt cache is on.")
    scheduler.add_request(new("A", prompt, 9))
    step("Step 1", "Request A has 22 tokens and is not important. The model computes the first 12. That fills 3 blocks, and they get labels.", "A")
    scheduler.add_request(new("B", list(range(60, 72)), 0))
    step("Step 2", "The more important request B arrives. A and B compute 6 tokens each. A has 18 now: 4 full blocks, and half of a fifth.", "B")
    step("Step 3", "A is scheduled first, for its last 4 tokens. Then B needs a block, and none is free. So A loses its memory, before the model has run. Four of its blocks were really computed, and keep their labels. The fifth is only half done, so it has none.", "B",
         {"q": "A was scheduled to fill its fifth block. But it loses its memory before the model runs. May that block keep a label?",
          "options": ["Yes, A was scheduled", "No, it was never computed"], "answer": 1, "no": "A label is a promise: whoever finds this block can use what is in it."})
    c = new("C", [*prompt, 1, 2], 0)
    found, count, _ = _got(manager.get_computed_blocks(c), "get_computed_blocks")
    hit = [b.block_id for b in found.blocks[0]]
    look = [{"tokens": c.prompt_token_ids[i * 4:(i + 1) * 4], "block": hit[i] if i < len(hit) else None, "note": "found" if i < len(hit) else "not found" if i == 4 else "not checked"}
            for i in range(6)]
    snap("C looks in the cache", "Request C starts with the same prompt as A. It finds the 4 blocks that were computed, which is 16 tokens, and computes the rest itself.", "C", hit, None, look, hit, count)


STAGES = {"1": stage_1, "2": stage_2, "3": stage_3, "4": stage_4, "5": stage_5, "6": stage_6, "7": stage_7, "8": stage_8, "9": stage_9, "10": stage_10,
          "b1": bug_1, "b2": bug_2, "b3": bug_3, "b4": bug_4}
