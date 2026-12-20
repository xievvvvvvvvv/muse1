"""本地冒烟：假模型（HTTP）+ 假评测端（WebSocket 客户端）真跑 serve.py。

假模型第一轮声明交付物并调 write_file 写报告，第二轮自报完成；
假评测端在临时目录里执行 exec/read_file/write_file。
断言：交付物落盘、内容正确、收到 done 且 final_message 含总结。
这只验证协议入口能跑通，不等于官方 kit check，也不测模型质量。
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_PORT = 18765
SERVE_PORT = 18766
calls = {"n": 0}


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        json.loads(self.rfile.read(length) or b"{}")
        calls["n"] += 1
        if calls["n"] == 1:
            message = {
                "role": "assistant",
                "content": "DELIVERABLE: /app/report.md\nWriting it now.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({
                            "path": "/app/report.md",
                            "content": "# Smoke report\n\n"
                                       "Beam deflection is 12.5 mm.\n",
                        }),
                    },
                }],
            }
        else:
            message = {
                "role": "assistant",
                "content": "Done. Wrote /app/report.md; "
                           "deflection 12.5 mm.",
            }
        body = json.dumps({
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


async def fake_evaluator(workdir):
    import websockets

    async with websockets.connect(f"ws://127.0.0.1:{SERVE_PORT}",
                                  max_size=16 * 2**20) as ws:
        await ws.send(json.dumps({
            "type": "task", "protocol": 1, "session": "smoke",
            "instruction": "Write the smoke report to /app/report.md.",
            "workdir": "/app",
            "limits": {"agent_timeout_sec": 600, "exec_timeout_sec": 60,
                       "max_output_bytes": 100000,
                       "max_write_bytes": 10000000},
            "mcp_servers": [],
        }))
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            kind = msg.get("type")
            if kind == "done":
                return msg
            if kind == "error":
                raise AssertionError(f"serve.py sent error: {msg}")
            if kind in ("log", "usage"):
                print(f"  [{kind}] {msg}")
                continue
            rid = msg["id"]
            if kind == "exec":
                cmd = msg["command"].replace("/app/", str(workdir) + "/")
                proc = subprocess.run(["bash", "-c", cmd],
                                      capture_output=True, text=True)
                reply = {"type": "result", "id": rid,
                         "exit_code": proc.returncode,
                         "output": proc.stdout + proc.stderr,
                         "truncated": False, "timed_out": False}
            elif kind == "write_file":
                path = workdir / Path(msg["path"]).name
                data = base64.b64decode(msg["content_b64"])
                path.write_bytes(data)
                reply = {"type": "result", "id": rid, "ok": True,
                         "size": len(data)}
            elif kind == "read_file":
                path = workdir / Path(msg["path"]).name
                if path.exists():
                    data = path.read_bytes()
                    reply = {"type": "result", "id": rid, "ok": True,
                             "content_b64": base64.b64encode(data).decode(),
                             "size": len(data), "truncated": False}
                else:
                    reply = {"type": "result", "id": rid, "ok": False,
                             "error": "no such file"}
            else:
                raise AssertionError(f"unexpected frame: {msg}")
            await ws.send(json.dumps(reply))


def main():
    model_server = HTTPServer(("127.0.0.1", MODEL_PORT), FakeModel)
    threading.Thread(target=model_server.serve_forever, daemon=True).start()
    env = {
        **os.environ,
        "PORT": str(SERVE_PORT),
        "MODEL_BASE_URL": f"http://127.0.0.1:{MODEL_PORT}/v1",
        "MODEL_API_KEY": "smoke-key",
        "MODEL_NAME": "fake-model",
        "PYTHONPATH": str(HERE / ".pylibs"),
    }
    serve = subprocess.Popen(
        [sys.executable, str(HERE / "serve.py")], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        import socket, time
        for _ in range(100):  # 等 serve.py 绑上端口再连
            try:
                with socket.create_connection(("127.0.0.1", SERVE_PORT),
                                              timeout=0.2):
                    break
            except OSError:
                if serve.poll() is not None:
                    raise RuntimeError("serve.py exited early")
                time.sleep(0.1)
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            done = asyncio.run(fake_evaluator(workdir))
            report = (workdir / "report.md").read_text()
            assert "12.5 mm" in report, report
            assert "report.md" in done["final_message"], done
            assert calls["n"] == 2, calls
            print(f"done final_message: {done['final_message']}")
            print(f"report.md on disk: {len(report)} chars")
            print("SMOKE PASS: serve.py protocol loop works end to end")
    finally:
        serve.terminate()
        try:
            out, _ = serve.communicate(timeout=5)
            print("serve.py output:", out.strip())
        except subprocess.TimeoutExpired:
            serve.kill()
        model_server.shutdown()


if __name__ == "__main__":
    main()
