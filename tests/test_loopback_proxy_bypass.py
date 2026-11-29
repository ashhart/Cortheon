"""Regression tests for bypassing HTTP(S)_PROXY on loopback backends.

Local inference servers (localhost, 127.0.0.0/8, IPv6 loopback including
``[::1]``) must not be routed through an environment proxy. Remote upstreams
must still honor ``HTTP_PROXY`` / ``HTTPS_PROXY``.
"""

from __future__ import annotations

import asyncio
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi.testclient import TestClient

from flash_forge.client import ModelCapabilities, TensorFoldClient, _is_loopback_url
from flash_forge.proxy import create_app


_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_NO_PROXY_KEYS = ("NO_PROXY", "no_proxy")


def test_is_loopback_url_localhost_and_ip_literals() -> None:
    assert _is_loopback_url("http://127.0.0.1:8080/v1")
    assert _is_loopback_url("http://127.1.2.3:9/v1")
    assert _is_loopback_url("HTTP://LocalHost:8080/v1")
    assert _is_loopback_url("http://localhost/v1")
    assert _is_loopback_url("http://user:pass@127.0.0.1:8080/v1")
    assert _is_loopback_url("http://[::1]:8080/v1")
    assert _is_loopback_url("http://[::1]/v1")
    assert _is_loopback_url("http://[0:0:0:0:0:0:0:1]:8080/v1")
    assert _is_loopback_url("http://[::ffff:127.0.0.1]/v1")

    assert not _is_loopback_url("https://api.example.com/v1")
    assert not _is_loopback_url("http://10.0.0.1:8080/v1")
    assert not _is_loopback_url("http://192.168.1.1/v1")
    assert not _is_loopback_url("http://0.0.0.0:8080/v1")
    assert not _is_loopback_url("http://[::]:8080/v1")
    assert not _is_loopback_url("http://localhost.localdomain/v1")
    assert not _is_loopback_url("http://[::1")
    assert not _is_loopback_url("")
    assert not _is_loopback_url("not a url")


def test_client_trust_env_matches_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    for key in _NO_PROXY_KEYS:
        monkeypatch.delenv(key, raising=False)

    cases = (
        ("http://127.0.0.1:8080/v1", False),
        ("http://localhost:8080/v1", False),
        ("http://[::1]:8080/v1", False),
        ("https://api.example.com/v1", True),
        ("http://10.1.2.3:8080/v1", True),
    )
    for url, expect_trust_env in cases:
        client = TensorFoldClient(base_url=url)
        try:
            assert client._http.trust_env is expect_trust_env, url
        finally:
            asyncio.run(client.close())


def test_passthrough_trust_env_for_stream_and_nonstream(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[bool | None] = []

    class _FakeResp:
        status_code = 200
        headers = {"content-type": "application/json"}
        content = b'{"id":"chatcmpl-x","choices":[{"message":{"content":"ok"}}]}'

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            # Patching httpx.AsyncClient also replaces TensorFoldClient's client.
            # Passthrough clients are the ones constructed without headers.
            if "headers" not in kwargs:
                captured.append(kwargs.get("trust_env"))

        async def __aenter__(self) -> "_FakeAsyncClient":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        async def aclose(self) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any] | None = None) -> _FakeResp:
            return _FakeResp()

        def stream(self, method: str, url: str, json: dict[str, Any] | None = None) -> "_FakeAsyncClient":
            return self

        async def aiter_bytes(self):  # type: ignore[no-untyped-def]
            yield b'data: {"ok":true}\n\n'

    async def _fake_probe(self: TensorFoldClient) -> ModelCapabilities:
        return ModelCapabilities(model_id="local-model")

    monkeypatch.setattr("flash_forge.client.TensorFoldClient.probe", _fake_probe)
    monkeypatch.setattr("flash_forge.proxy.httpx.AsyncClient", _FakeAsyncClient)

    payload = {
        "model": "raw-model",
        "tools": [{"type": "function", "function": {"name": "noop"}}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    cases = (
        ("http://127.0.0.1:8080/v1", False),
        ("http://localhost:8080/v1", False),
        ("http://[::1]:8080/v1", False),
        ("https://api.example.com/v1", True),
        ("http://203.0.113.10/v1", True),
    )
    for url, expect_trust_env in cases:
        captured.clear()
        app = create_app(upstream_url=url, auto_rescue=False)
        with TestClient(app) as tc:
            nonstream = tc.post("/v1/chat/completions", json=payload)
            assert nonstream.status_code == 200
            stream = tc.post("/v1/chat/completions", json={**payload, "stream": True})
            assert stream.status_code == 200
            assert b"ok" in stream.content
        assert captured == [expect_trust_env, expect_trust_env], url


def _read_http_message(conn: socket.socket) -> bytes:
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf += chunk
        if len(buf) > 1_000_000:
            break
    header, _, rest = buf.partition(b"\r\n\r\n")
    length = 0
    for line in header.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1].strip() or b"0")
    while len(rest) < length:
        chunk = conn.recv(4096)
        if not chunk:
            break
        rest += chunk
    return header + b"\r\n\r\n" + rest[:length]


class _RecordingProxy:
    """Minimal HTTP proxy that records requests and returns a canned upstream body."""

    def __init__(self) -> None:
        self.seen: list[bytes] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(32)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                pass
        except OSError:
            pass
        self._sock.close()
        self._thread.join(timeout=3)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(2)
            try:
                req = _read_http_message(conn)
            except OSError:
                return
            self.seen.append(req)
            if req.lower().startswith(b"post "):
                body = (
                    b'{"id":"chatcmpl-proxy","choices":[{"index":0,"message":'
                    b'{"role":"assistant","content":"from-proxy"},"finish_reason":"stop"}]}'
                )
            else:
                body = b'{"object":"list","data":[{"id":"proxied-model"}]}'
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                b"Connection: close\r\n\r\n" + body
            )
            try:
                conn.sendall(resp)
            except OSError:
                return


class _Origin:
    def __init__(self, host: str) -> None:
        self.requests: list[tuple[str, str]] = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                self.server.seen.append((self.command, self.path, raw))  # type: ignore[attr-defined]
                if self.command == "GET":
                    return b'{"object":"list","data":[{"id":"origin-model"}]}'
                return (
                    b'{"id":"chatcmpl-origin","choices":[{"index":0,"message":'
                    b'{"role":"assistant","content":"from-origin"},"finish_reason":"stop"}]}'
                )

            def do_GET(self) -> None:  # noqa: N802
                self._respond(self._body())

            def do_POST(self) -> None:  # noqa: N802
                self._respond(self._body())

            def _respond(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        if ":" in host:
            class Server(ThreadingHTTPServer):
                address_family = socket.AF_INET6
        else:
            Server = ThreadingHTTPServer
        self._httpd = Server((host, 0), Handler)
        self._httpd.seen = self.requests  # type: ignore[attr-defined]
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3)


@pytest.fixture
def loopback_net(monkeypatch: pytest.MonkeyPatch):
    proxy = _RecordingProxy()
    origin4 = _Origin("127.0.0.1")
    origin6 = _Origin("::1")
    proxy.start()
    origin4.start()
    origin6.start()
    proxy_url = f"http://127.0.0.1:{proxy.port}"
    for key in _PROXY_ENV_KEYS:
        monkeypatch.setenv(key, proxy_url)
    for key in _NO_PROXY_KEYS:
        monkeypatch.delenv(key, raising=False)
    try:
        yield {"proxy": proxy, "origin4": origin4, "origin6": origin6}
    finally:
        origin4.stop()
        origin6.stop()
        proxy.stop()


def _probe_model(url: str) -> str:
    async def _run() -> str:
        client = TensorFoldClient(base_url=url, timeout_s=5)
        try:
            return (await client.probe()).model_id
        finally:
            await client.close()

    return asyncio.run(_run())


def _passthrough(url: str, *, stream: bool) -> bytes:
    app = create_app(upstream_url=url, auto_rescue=False)
    payload = {
        "model": "raw-model",
        "tools": [{"type": "function", "function": {"name": "noop"}}],
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
    }
    with TestClient(app) as tc:
        resp = tc.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.content


def test_loopback_client_bypasses_recording_proxy(loopback_net: dict[str, Any]) -> None:
    origin4 = loopback_net["origin4"]
    origin6 = loopback_net["origin6"]
    proxy = loopback_net["proxy"]
    before = len(proxy.seen)
    assert _probe_model(f"http://127.0.0.1:{origin4.port}/v1") == "origin-model"
    assert _probe_model(f"http://localhost:{origin4.port}/v1") == "origin-model"
    assert _probe_model(f"http://[::1]:{origin6.port}/v1") == "origin-model"
    assert len(proxy.seen) == before
    paths = [path for _method, path, _raw in origin4.requests + origin6.requests]
    assert any(path.startswith("/v1/models") for path in paths)


def test_remote_client_still_uses_recording_proxy(loopback_net: dict[str, Any]) -> None:
    proxy = loopback_net["proxy"]
    assert _probe_model("http://203.0.113.10/v1") == "proxied-model"
    assert any(b"203.0.113.10" in req and b"/v1/models" in req for req in proxy.seen)


def test_proxy_passthrough_loopback_bypasses_recording_proxy(loopback_net: dict[str, Any]) -> None:
    origin4 = loopback_net["origin4"]
    origin6 = loopback_net["origin6"]
    proxy = loopback_net["proxy"]
    urls = (
        f"http://127.0.0.1:{origin4.port}/v1",
        f"http://localhost:{origin4.port}/v1",
        f"http://[::1]:{origin6.port}/v1",
    )
    for url in urls:
        before = len(proxy.seen)
        for stream in (False, True):
            body = _passthrough(url, stream=stream)
            assert b"from-origin" in body
        assert len(proxy.seen) == before, url


def test_proxy_passthrough_remote_still_uses_recording_proxy(loopback_net: dict[str, Any]) -> None:
    proxy = loopback_net["proxy"]
    url = "http://203.0.113.10/v1"
    for stream in (False, True):
        body = _passthrough(url, stream=stream)
        assert b"from-proxy" in body
    assert any(b"203.0.113.10" in req and b"/chat/completions" in req for req in proxy.seen)
