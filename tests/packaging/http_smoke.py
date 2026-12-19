import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx

import lre


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert self.path == "/api/chat" and body["messages"][0]["content"] == "probe"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"model":"probe","message":{"content":"OK"},"done":true}\n')


with tempfile.TemporaryDirectory() as cwd, HTTPServer(("127.0.0.1", 0), Handler) as provider:
    threading.Thread(target=provider.serve_forever, daemon=True).start()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    token = secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LRE_")}
    env.update(
        LRE_HOST="127.0.0.1",
        LRE_PORT=str(port),
        LRE_API_AUTH_TOKEN=token,
        LRE_OLLAMA_BASE_URL="http://127.0.0.1:" + str(provider.server_port),
        LRE_OLLAMA_MODEL="probe",
    )
    p = subprocess.Popen([sys.executable, "-m", "lre.api"], cwd=cwd, env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c:
            for _ in range(70):
                try:
                    assert c.get("/health").status_code == 401
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Server did not start")
            c.headers["Authorization"] = "Bearer " + token
            assert c.get("/health").json()["status"] == "ok"
            data = {"provider": "ollama", "messages": [{"role": "user", "content": "probe"}]}
            assert c.post("/generate", json=data).json()["content"] == "OK"
            stream = c.post("/generate/stream", json=data).text
            assert "event: completed" in stream and "OK" in stream
            print(lre.__version__, lre.__file__, "HTTP OK")
    finally:
        p.terminate()
        p.wait()
        provider.shutdown()
