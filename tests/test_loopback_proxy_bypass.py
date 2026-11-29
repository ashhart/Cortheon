"""Loopback inference bypasses environment proxies; remote inference does not."""

import asyncio
import errno
import json
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from flash_forge.client import TensorFoldClient, _is_loopback_url
from flash_forge.proxy import create_app


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.1.2.3:8080/v1", True),
        ("HTTP://LocalHost:8080/v1", True),
        ("http://[::1]:8080/v1", True),
        ("http://[0:0:0:0:0:0:0:1]/v1", True),
        ("http://[::ffff:127.0.0.1]/v1", True),
        ("http://[::ffff:10.0.0.1]/v1", False),
        ("https://api.example.com/v1", False),
        ("http://10.0.0.1:8080/v1", False),
        ("http://0.0.0.0/v1", False),
        ("http://[::]/v1", False),
        ("http://localhost.example.com/v1", False),
        ("http://[::1", False),
        ("", False),
    ],
)
def test_is_loopback_url(url, expected):
    assert _is_loopback_url(url) is expected


@contextmanager
def _endpoint(host, marker):
    """Serve fake model responses for either direct or HTTP proxy requests."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._send("application/json", json.dumps({"data": [{"id": marker}]}))

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({"choices": [{"message": {"content": marker}}]})
            if payload.get("stream"):
                self._send("text/event-stream", f"data: {body}\n\ndata: [DONE]\n\n")
            else:
                self._send("application/json", body)

        def _send(self, content_type, body):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_args):
            pass

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

    with Server((host, 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture
def env_proxy(monkeypatch):
    with _endpoint("127.0.0.1", "from-proxy") as port:
        url = f"http://127.0.0.1:{port}"
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, url)
            monkeypatch.setenv(name.lower(), url)
        for name in ("NO_PROXY", "no_proxy", "REQUEST_METHOD"):
            monkeypatch.delenv(name, raising=False)
        yield


def _check_routing(url, marker):
    async def probe():
        client = TensorFoldClient(base_url=url, timeout_s=5)
        try:
            return (await client.probe()).model_id
        finally:
            await client.close()

    assert asyncio.run(probe()) == marker
    payload = {
        "model": "raw-model",
        "tools": [{"type": "function", "function": {"name": "noop"}}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    with TestClient(create_app(upstream_url=url, auto_rescue=False)) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == marker
        response = client.post("/v1/chat/completions", json={**payload, "stream": True})
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        assert marker in response.text


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_loopback_bypasses_env_proxy(host, env_proxy):
    bind_host = "::1" if host == "[::1]" else "127.0.0.1"
    try:
        with _endpoint(bind_host, "from-origin") as port:
            _check_routing(f"http://{host}:{port}/v1", "from-origin")
    except OSError as exc:
        if host == "[::1]" and exc.errno in {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}:
            pytest.skip(f"IPv6 loopback unavailable: {exc}")
        raise


def test_remote_upstream_preserves_env_proxy(env_proxy):
    _check_routing("http://inference.example.invalid/v1", "from-proxy")
