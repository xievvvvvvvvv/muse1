"""WebSocket 入口（自写协议层，未复制官方 taskbridge.py）。

按竞赛 docs/protocol.md 的 wire format 实现 serve protocol v1 的子集：
task 开局、exec / read_file / write_file 请求-结果、log / usage / done /
error 单向消息、cancel 超时。MCP（http 请求）暂未实现：任务带
mcp_servers 时只记日志，模型只能用 bash/读写文件——这是已知限制，
已决定保留自写实现并如实披露此限制（2026-12-20）。

模型调用走 OpenAI 兼容接口，环境变量与官方注入一致：
MODEL_BASE_URL（或 OPENAI_BASE_URL）、MODEL_API_KEY（或 OPENAI_API_KEY）、
MODEL_NAME。只用标准库发 HTTP，唯一第三方依赖是 websockets。

本地冒烟（假模型 + 假评测端）：python3 smoke_test.py
服务器上跑：pip install websockets 后 PORT=8765 python3 serve.py
"""

import asyncio
import base64
import json
import os
import time
import urllib.request

import websockets

from harness import solve

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command in the task container workdir. "
            "Each call is a fresh subshell; cd and env do not persist.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the task container.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text content to a file in the task "
            "container, creating parent directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class Cancelled(Exception):
    """评测方发来 cancel（超时）：停下并用已有总结交卷。"""


class Session:
    """harness.solve 需要的 session 接口，底层是协议请求。"""

    def __init__(self, ws, task):
        self.ws = ws
        self.instruction = task.get("instruction", "")
        self.workdir = task.get("workdir", "/app")
        limits = task.get("limits") or {}
        timeout = limits.get("agent_timeout_sec")
        self.deadline = time.monotonic() + timeout if timeout else None
        self.mcp_servers = task.get("mcp_servers") or []
        self._next_id = 0
        self._pending = {}
        self.cancelled = False

    def time_left(self):
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    async def _pump(self):
        """后台收帧：result 按 id 唤醒等待者，cancel 标记取消。"""
        async for raw in self.ws:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if msg.get("type") == "result":
                fut = self._pending.pop(str(msg.get("id")), None)
                if fut and not fut.done():
                    fut.set_result(msg)
            elif msg.get("type") == "cancel":
                self.cancelled = True
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(Cancelled())
                self._pending.clear()

    async def _request(self, payload):
        if self.cancelled:
            raise Cancelled()
        self._next_id += 1
        rid = str(self._next_id)
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.ws.send(json.dumps({**payload, "id": rid}))
        return await fut

    async def exec(self, command, timeout_sec=120):
        r = await self._request(
            {"type": "exec", "command": command, "timeout_sec": timeout_sec}
        )
        return {
            "exit_code": r.get("exit_code", 1),
            "output": r.get("output", "") or r.get("error", ""),
        }

    async def read_file(self, path):
        r = await self._request({"type": "read_file", "path": path})
        if not r.get("ok"):
            raise OSError(r.get("error") or f"cannot read {path}")
        return base64.b64decode(r.get("content_b64") or "")

    async def write_file(self, path, content):
        data = content.encode("utf-8") if isinstance(content, str) else content
        r = await self._request(
            {
                "type": "write_file",
                "path": path,
                "content_b64": base64.b64encode(data).decode("ascii"),
                "append": False,
            }
        )
        if not r.get("ok"):
            raise OSError(r.get("error") or f"cannot write {path}")
        return r.get("size", len(data))

    async def log(self, text):
        try:
            await self.ws.send(json.dumps({"type": "log", "text": str(text)}))
        except Exception:
            pass  # 日志失败不能拖垮任务


def make_model_call(session):
    base = (os.environ.get("MODEL_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("MODEL_NAME", "")
    max_tokens = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))

    async def model_call(messages):
        if session.cancelled:
            raise Cancelled()
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")

        def post():
            req = urllib.request.Request(
                base + "/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1800) as resp:
                return json.loads(resp.read().decode("utf-8"))

        data = await asyncio.to_thread(post)
        usage = data.get("usage") or {}
        if usage:
            try:
                await session.ws.send(json.dumps({
                    "type": "usage",
                    "model": model or None,
                    "input_tokens": int(usage.get("prompt_tokens") or 0),
                    "output_tokens": int(usage.get("completion_tokens") or 0),
                    "cache_read_tokens": int(
                        (usage.get("prompt_tokens_details") or {})
                        .get("cached_tokens") or 0),
                }))
            except Exception:
                pass
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or [],
        }

    return model_call


async def handle(ws):
    task = json.loads(await ws.recv())
    session = Session(ws, task)
    pump = asyncio.create_task(session._pump())
    summary = "No summary produced."
    try:
        if session.mcp_servers:
            await session.log(
                "warning: task has MCP servers; this serve.py does not "
                "implement MCP yet, bash/file tools only"
            )
        summary = await solve(session, make_model_call(session))
    except Cancelled:
        summary = summary if summary != "No summary produced." else (
            "Time limit reached; deliverables written so far are in "
            f"{session.workdir}."
        )
    except Exception as exc:  # 崩了也要发 error，别让连接无声断开
        try:
            await ws.send(json.dumps(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}))
        except Exception:
            pass
        pump.cancel()
        return
    pump.cancel()
    await ws.send(json.dumps({"type": "done", "final_message": summary}))


async def main():
    port = int(os.environ.get("PORT", "8765"))
    async with websockets.serve(
        handle, "0.0.0.0", port, max_size=16 * 2**20, ping_interval=None
    ):
        print(f"serve.py listening on 0.0.0.0:{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
