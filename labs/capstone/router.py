"""Capstone C.3: a small router in front of several OpenAI-compatible servers. Standard library only.

Policy: a request with an X-Session-ID prefers the server its session hashes to (its prefix cache is there), unless that
server has clearly more requests in flight than the idlest one. Everything else goes to the least-loaded server.
Failures: a server that fails 3 times in a row is left out for 5 seconds (circuit breaker); a request is retried on another
server as long as nothing has been sent to the client.

    python labs/capstone/router.py --port 9000 --servers http://127.0.0.1:8001 http://127.0.0.1:8002
"""
import argparse
import asyncio
import hashlib
import time
from urllib.parse import urlparse


class Server:
    def __init__(self, url):
        u = urlparse(url)
        self.url, self.host, self.port = url, u.hostname, u.port or 80
        self.inflight = self.served = self.failed = self.streak = 0
        self.open_until = 0.0

    def available(self):
        return time.monotonic() >= self.open_until

    def result(self, ok):
        self.streak = 0 if ok else self.streak + 1
        self.served += ok
        self.failed += not ok
        if self.streak >= 3:                                 # stays >= 3 until a success, so one failed trial reopens it
            self.open_until = time.monotonic() + 5


class Router:
    def __init__(self, urls, slack):
        self.servers, self.slack = [Server(u) for u in urls], slack

    def pick(self, session, tried):
        ok = [s for s in self.servers if s.available() and s not in tried] or [s for s in self.servers if s not in tried]
        if not ok:
            return None
        idle = min(ok, key=lambda s: s.inflight)
        if session:                                          # rendezvous hashing: only a failed server's sessions move
            home = max(ok, key=lambda s: hashlib.sha256(f"{session}|{s.url}".encode()).digest())
            if home.inflight <= idle.inflight + self.slack:
                return home
        return idle

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin1").split("\r\n")
            hdr = {k.lower(): v.strip() for k, _, v in (x.partition(":") for x in lines[1:] if x)}
            body = await reader.readexactly(int(hdr.get("content-length", 0)))
            if lines[0].startswith("GET /router"):
                text = "".join(f"{s.url} inflight={s.inflight} served={s.served} failed={s.failed} {'up' if s.available() else 'OPEN'}\n" for s in self.servers)
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {len(text)}\r\nConnection: close\r\n\r\n{text}".encode())
                return await writer.drain()
            keep = [x for x in lines[1:] if x and not x.lower().startswith("connection:")]
            raw = "\r\n".join([lines[0], *keep, "Connection: close"]).encode("latin1") + b"\r\n\r\n" + body
            tried = []
            while s := self.pick(hdr.get("x-session-id"), tried):
                tried.append(s)
                if await self.forward(s, raw, writer):
                    return
            msg = b'{"error": {"message": "no server available", "type": "server_error"}}'
            writer.write(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                         + str(len(msg)).encode() + b"\r\n\r\n" + msg)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def forward(self, s, raw, client):
        """True if the client got a response (even a broken one); False if it is safe to try another server."""
        s.inflight += 1
        up, sent = None, False
        try:
            r, up = await asyncio.wait_for(asyncio.open_connection(s.host, s.port), 2)
            up.write(raw)
            await up.drain()
            first = await r.read(65536)
            if not first or first.split(b" ", 2)[1][:1] == b"5":          # died before answering, or a 5xx
                s.result(False)
                return False
            while first:
                client.write(first)
                sent = True
                await client.drain()                         # raises if the client left: the finally block closes upstream
                first = await r.read(65536)
            s.result(True)
            return True
        except (OSError, asyncio.TimeoutError):
            if not client.is_closing():
                s.result(False)
            return sent or client.is_closing()
        finally:
            s.inflight -= 1
            if up:
                up.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--servers", nargs="+", required=True)
    ap.add_argument("--slack", type=int, default=4, help="extra requests in flight tolerated to keep a session on its server")
    a = ap.parse_args()
    server = await asyncio.start_server(Router(a.servers, a.slack).handle, "127.0.0.1", a.port, limit=1 << 24)
    print(f"routing http://127.0.0.1:{a.port} -> {', '.join(a.servers)}   (state: GET /router)", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
