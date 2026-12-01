"""10.7 Lab: an OpenAI-compatible server around the mini engine, in the standard library.

The same shape as vLLM's API server (10.5): an asyncio HTTP front end that applies the chat template, tokenizes and streams,
and an engine loop on its own thread that only sees token ids. They meet at two queues.

    python server.py --port 8000
    curl localhost:8000/v1/models
    curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \\
         -d '{"model": "smollm2-135m", "messages": [{"role": "user", "content": "What is a GPU?"}], "stream": true}'

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, GET /metrics (Prometheus text).
Supported request fields: messages / prompt, max_tokens (or max_completion_tokens), temperature, stream, ignore_eos (an
extension vLLM also accepts), and stream_options.include_usage. Others are accepted and ignored.
"""
import argparse
import asyncio
import json
import os
import queue
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from workload import BLOCK, Config, Engine, Model  # noqa: E402

MODEL_NAME = "smollm2-135m"
DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def chat_template(messages: list[dict]) -> str:
    """SmolLM2's ChatML template, as in its tokenizer_config.json."""
    out = ""
    if not messages or messages[0]["role"] != "system":
        out += f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n"
    for m in messages:
        content = m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"])
        out += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


class EngineThread:
    """Runs Engine.step() in a loop on its own thread. The asyncio side talks to it only through queues."""

    def __init__(self, engine: Engine, loop: asyncio.AbstractEventLoop):
        self.engine, self.loop = engine, loop
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[int, tuple[asyncio.Queue, object]] = {}
        self.stats = dict(prompt_tokens=0, generation_tokens=0, requests_finished=0)
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, prompt_ids, max_tokens, temperature, ignore_eos) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.inbox.put((prompt_ids, max_tokens, temperature, ignore_eos, q, time.perf_counter()))
        return q

    def run(self):
        eng = self.engine
        while True:
            block = not eng.has_work()
            try:
                while True:
                    p, n, t, ign, q, arrived = self.inbox.get(block=block)
                    block = False
                    r = eng.add_request(p, n, ignore_eos=ign, temperature=t, arrival=arrived)
                    self.streams[r.rid] = (q, r)
                    self.stats["prompt_tokens"] += len(p)
            except queue.Empty:
                pass
            sent = {rid: len(r.output) for rid, (q, r) in self.streams.items()}
            finished = eng.step()
            for rid, (q, r) in list(self.streams.items()):
                new = r.output[sent[rid]:]
                done = r in finished
                if new or done:
                    self.loop.call_soon_threadsafe(q.put_nowait, (list(new), r.finish_reason if done else None))
                    self.stats["generation_tokens"] += len(new)
                if done:
                    del self.streams[rid]
                    self.stats["requests_finished"] += 1


class Detokenizer:
    """Incremental detokenization: decode everything so far, emit what is new. A token can end mid-character (byte-level BPE),
    so text ending in U+FFFD is held back until the next token completes it."""

    def __init__(self, tok, eos_id: int):
        self.tok, self.eos_id, self.ids, self.sent = tok, eos_id, [], 0

    def push(self, ids: list[int]) -> str:
        self.ids += [i for i in ids if i != self.eos_id]
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


class Server:
    def __init__(self, engine: Engine, max_model_len: int):
        self.engine, self.tok, self.max_model_len = engine, engine.model.tok, max_model_len
        self.et: EngineThread | None = None

    # ---------------------------------------------------------------- HTTP plumbing
    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                method, path, _ = line.decode().split(" ", 2)
                headers = {}
                while (h := await reader.readline()) not in (b"\r\n", b"\n", b""):
                    k, _, v = h.decode().partition(":")
                    headers[k.strip().lower()] = v.strip()
                body = await reader.readexactly(int(headers.get("content-length", 0)))
                keep = headers.get("connection", "keep-alive").lower() != "close"
                await self.route(method, path.split("?")[0], body, writer, keep)
                if not keep:
                    break
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def send(self, writer, status: int, obj, ctype="application/json", keep=True):
        data = obj if isinstance(obj, bytes) else (json.dumps(obj) if ctype == "application/json" else obj).encode()
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "OK")
        writer.write(f"HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(data)}\r\n"
                     f"Connection: {'keep-alive' if keep else 'close'}\r\n\r\n".encode() + data)
        await writer.drain()

    def error(self, msg: str):
        return {"error": {"message": msg, "type": "invalid_request_error", "code": None}}

    async def route(self, method, path, body, writer, keep):
        if method == "GET" and path == "/health":
            return await self.send(writer, 200, b"", "text/plain", keep)
        if method == "GET" and path == "/v1/models":
            return await self.send(writer, 200, {"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "course", "max_model_len": self.max_model_len}]}, keep=keep)
        if method == "GET" and path == "/metrics":
            return await self.send(writer, 200, self.metrics(), "text/plain; version=0.0.4", keep)
        if method == "POST" and path in ("/v1/chat/completions", "/v1/completions"):
            try:
                req = json.loads(body)
            except json.JSONDecodeError:
                return await self.send(writer, 400, self.error("body is not JSON"), keep=keep)
            return await self.complete(req, chat=path.endswith("chat/completions"), writer=writer, keep=keep)
        return await self.send(writer, 404, self.error(f"no route for {method} {path}"), keep=keep)

    # ---------------------------------------------------------------- the OpenAI API
    async def complete(self, req: dict, chat: bool, writer, keep):
        if chat:
            if not isinstance(req.get("messages"), list) or not req["messages"]:
                return await self.send(writer, 400, self.error("'messages' must be a non-empty list"), keep=keep)
            text = chat_template(req["messages"])
        else:
            text = req.get("prompt", "")
            if not isinstance(text, str):
                return await self.send(writer, 400, self.error("'prompt' must be a string here"), keep=keep)
        ids = self.tok.encode(text).ids
        max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 256)
        if len(ids) + max_tokens > self.max_model_len:
            return await self.send(writer, 400, self.error(
                f"prompt ({len(ids)} tokens) + max_tokens ({max_tokens}) exceeds max_model_len {self.max_model_len}"), keep=keep)
        temperature = float(req.get("temperature", 1.0))
        q = self.et.submit(ids, max_tokens, temperature, bool(req.get("ignore_eos", False)))
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        created, obj = int(time.time()), "chat.completion" if chat else "text_completion"
        detok = Detokenizer(self.tok, self.engine.eos_id)
        n_out = 0

        def choice(delta_text, finish, final=False):
            if chat:
                key = "message" if final else "delta"
                return {"index": 0, key: ({"role": "assistant", "content": delta_text} if final else {"content": delta_text}),
                        "finish_reason": finish, "logprobs": None}
            return {"index": 0, "text": delta_text, "finish_reason": finish, "logprobs": None}

        usage = lambda: {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out}

        if not req.get("stream"):
            out, finish = "", None
            while finish is None:
                new, finish = await q.get()
                n_out += len(new)
                out += detok.push(new)
            return await self.send(writer, 200, {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                                                 "choices": [choice(out, finish, final=True)], "usage": usage()}, keep=keep)

        # streaming: server-sent events, one JSON chunk per engine step that produced text
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                     b"Connection: close\r\n\r\n")
        chunk_obj = "chat.completion.chunk" if chat else "text_completion"
        event = lambda c: f"data: {json.dumps({'id': rid, 'object': chunk_obj, 'created': created, 'model': MODEL_NAME, **c})}\n\n".encode()
        if chat:
            writer.write(event({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}))
        finish = None
        try:
            while finish is None:
                new, finish = await q.get()
                n_out += len(new)
                delta = detok.push(new)
                if delta or finish:
                    writer.write(event({"choices": [choice(delta, finish)]}))
                    await writer.drain()
            if (req.get("stream_options") or {}).get("include_usage"):
                writer.write(event({"choices": [], "usage": usage()}))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except ConnectionError:
            pass            # the client left; a real server would abort the request in the engine here
        writer.close()

    def metrics(self) -> str:
        e, s = self.engine, self.et.stats
        used = 1 - e.pool.num_free() / e.pool.num_blocks
        lines = [
            ("num_requests_running", "gauge", len(e.sched.running)),
            ("num_requests_waiting", "gauge", len(e.sched.waiting)),
            ("kv_cache_usage_perc", "gauge", round(used, 4)),
            ("num_preemptions_total", "counter", e.sched.num_preemptions),
            ("prompt_tokens_total", "counter", s["prompt_tokens"]),
            ("generation_tokens_total", "counter", s["generation_tokens"]),
            ("request_success_total", "counter", s["requests_finished"]),
        ]
        return "".join(f"# TYPE mini:{n} {t}\nmini:{n} {v}\n" for n, t, v in lines)   # vLLM uses the prefix vllm:


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--enable-prefix-caching", action="store_true")
    a = ap.parse_args()
    cfg = Config(num_blocks=a.num_blocks, max_num_seqs=a.max_num_seqs, token_budget=a.max_num_batched_tokens,
                 prefix_caching=a.enable_prefix_caching)
    engine = Engine(cfg, Model(a.num_blocks))
    srv = Server(engine, a.max_model_len)
    srv.et = EngineThread(engine, asyncio.get_running_loop())
    server = await asyncio.start_server(srv.handle, a.host, a.port)
    print(f"serving {MODEL_NAME} on http://{a.host}:{a.port} ({engine.model.device}, KV pool {a.num_blocks * BLOCK:,} tokens)", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
