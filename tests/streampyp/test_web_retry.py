"""
Web._post retries only when the request did not reach the website (issue 174).

A read timeout means the website got the request and may still carry it out; sending a
slurm_sbatch again then submits the same job twice. Uses a local mock server only.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import http.client

import pytest
import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError, ProtocolError

from pyp.streampyp import web


class _Server:
    """A local JSON-RPC server that counts requests and can stall before answering."""

    def __init__(self, delay=0.0):
        self.count = 0
        self.delay = delay
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.count += 1
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # not time.sleep: the tests replace it to skip the retry waits
                threading.Event().wait(outer.delay)
                out = json.dumps({"jsonrpc": "2.0", "result": "job-id", "id": body["id"]}).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                except OSError:
                    pass  # the client gave up

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def client(monkeypatch):
    """Returns a function that makes a Web for a url, with a 1 s timeout and no waiting."""

    real_post = requests.post

    def post(*args, **kwargs):
        kwargs["timeout"] = 1
        return real_post(*args, **kwargs)

    monkeypatch.setattr(web.requests, "post", post)
    monkeypatch.setattr(web.time, "sleep", lambda s: None)

    def make(url):
        monkeypatch.setenv("NEXTPYP_WEBHOST", url)
        monkeypatch.setenv("NEXTPYP_TOKEN", "token")
        monkeypatch.setenv("NEXTPYP_WEBID", "webid")
        return web.Web()

    return make


def test_read_timeout_is_sent_once(client):
    server = _Server(delay=2.5)
    try:
        result = client(server.url)._request("slurm_sbatch", webid="webid")
        threading.Event().wait(3)  # let the stalled handler finish, so a retry would have been counted
        assert result is None
        assert server.count == 1
    finally:
        server.close()


def test_answer_is_returned(client):
    server = _Server()
    try:
        assert client(server.url)._request("ping") == "job-id"
        assert server.count == 1
    finally:
        server.close()


def test_connection_error_is_retried(client, monkeypatch):
    server = _Server()
    try:
        w = client(server.url)
        timed_post = web.requests.post
        calls = {"n": 0}

        def flaky_post(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                # what requests raises for a refused connection
                raise requests.exceptions.ConnectionError(
                    MaxRetryError(None, "/pyp", NewConnectionError(None, "refused"))
                )
            return timed_post(*args, **kwargs)

        monkeypatch.setattr(web.requests, "post", flaky_post)
        assert w._request("slurm_sbatch", webid="webid") == "job-id"
        assert calls["n"] == 3
        assert server.count == 1
    finally:
        server.close()


def test_refused_connection_gives_up_after_deadline(client, monkeypatch):
    # nothing listens on this port: a real refused connection
    w = client("http://127.0.0.1:9")
    clock = {"t": 0.0}

    def monotonic():
        clock["t"] += 100.0
        return clock["t"]

    monkeypatch.setattr(web.time, "monotonic", monotonic)
    assert w._request("slurm_sbatch", webid="webid") is None
    # deadline is 300 s after the start; each attempt advances the clock 100 s
    assert clock["t"] > 300.0


def test_dropped_connection_is_not_retried(client, monkeypatch):
    # the website may have received the request before the connection dropped
    w = client("http://127.0.0.1:9")
    calls = {"n": 0}

    def dropped_post(*args, **kwargs):
        calls["n"] += 1
        raise requests.exceptions.ConnectionError(
            ProtocolError("Connection aborted.", http.client.RemoteDisconnected("closed"))
        )

    monkeypatch.setattr(web.requests, "post", dropped_post)
    assert w._request("slurm_sbatch", webid="webid") is None
    assert calls["n"] == 1


def test_slurm_sbatch_uses_the_long_timeout(monkeypatch):
    monkeypatch.setenv("NEXTPYP_WEBHOST", "http://127.0.0.1:9")
    monkeypatch.setenv("NEXTPYP_TOKEN", "token")
    monkeypatch.setenv("NEXTPYP_WEBID", "webid")
    seen = []

    class Response:
        def __init__(self, id):
            self.id = id

        def json(self):
            return {"jsonrpc": "2.0", "result": "job-id", "id": self.id}

    def fake_post(url, data, headers, timeout):
        seen.append(timeout)
        return Response(json.loads(data)["id"])

    monkeypatch.setattr(web.requests, "post", fake_post)
    w = web.Web()
    commands = web.Web.CommandsScript(["echo hi"])
    assert w.slurm_sbatch("name", "cluster", commands, dir=".") == "job-id"
    assert w.ping() == "job-id"
    assert seen == [web.Web.SBATCH_TIMEOUT, web.Web.TIMEOUT]
    assert web.Web.SBATCH_TIMEOUT[1] >= 900


def test_slow_slurm_sbatch_waits_for_the_job_id(monkeypatch):
    # a stall longer than an ordinary call's timeout still returns the id, sent once
    server = _Server(delay=2.0)
    try:
        monkeypatch.setattr(web.Web, "TIMEOUT", 1)
        monkeypatch.setattr(web.Web, "SBATCH_TIMEOUT", (1, 5))
        monkeypatch.setenv("NEXTPYP_WEBHOST", server.url)
        monkeypatch.setenv("NEXTPYP_TOKEN", "token")
        monkeypatch.setenv("NEXTPYP_WEBID", "webid")
        commands = web.Web.CommandsScript(["echo hi"])
        assert web.Web().slurm_sbatch("name", "cluster", commands, dir=".") == "job-id"
        assert server.count == 1
    finally:
        server.close()
