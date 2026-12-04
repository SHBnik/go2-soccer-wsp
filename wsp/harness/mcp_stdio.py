"""A minimal MCP server over stdio (JSON-RPC 2.0, one message per line), standard library only.

The WSP agent reaches the harness only through the tools registered here. Nothing else is exposed:
no resources, no prompts, no sampling. Each tool is a Python function that takes the call's
arguments as a dict and returns either a string (sent as text) or a list of MCP content items
(text and images).
"""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], Any]


class ToolError(Exception):
    """A refusal or a bad request: sent back to the agent as an error result, not a crash."""


class StdioServer:
    def __init__(self, name: str, version: str, on_call: Callable[[str, dict, Any, bool], None] | None = None):
        self.name, self.version = name, version
        self.tools: dict[str, Tool] = {}
        self.on_call = on_call
        """Called after every tool call with (name, arguments, result, is_error), for the log."""

    def tool(self, name: str, description: str, input_schema: dict):
        def register(fn: Callable[[dict], Any]):
            self.tools[name] = Tool(name, description, input_schema, fn)
            return fn

        return register

    # -- protocol -------------------------------------------------------------------------------

    def _send(self, message: dict) -> None:
        sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    def _result(self, msg_id: Any, result: dict) -> None:
        self._send({"jsonrpc": "2.0", "id": msg_id, "result": result})

    def _error(self, msg_id: Any, code: int, message: str) -> None:
        self._send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}})

    def _call(self, params: dict) -> dict:
        name = params.get("name", "")
        args = params.get("arguments") or {}
        tool = self.tools.get(name)
        if tool is None:
            content, is_error = [{"type": "text", "text": f"Unknown tool: {name}"}], True
        else:
            try:
                out = tool.handler(args)
                content = [{"type": "text", "text": out}] if isinstance(out, str) else out
                is_error = False
            except ToolError as exc:
                content, is_error = [{"type": "text", "text": f"Refused: {exc}"}], True
            except Exception as exc:  # a harness bug: report it, keep serving
                content = [{"type": "text", "text": f"Harness error: {type(exc).__name__}: {exc}"}]
                is_error = True
                traceback.print_exc(file=sys.stderr)
        if self.on_call is not None:
            self.on_call(name, args, content, is_error)
        return {"content": content, "isError": is_error}

    def serve(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            method, msg_id = msg.get("method"), msg.get("id")
            if method is None:  # a response to something we never send
                continue
            if msg_id is None:  # notification (initialized, cancelled, ...)
                continue
            if method == "initialize":
                requested = (msg.get("params") or {}).get("protocolVersion", "2025-06-18")
                self._result(msg_id, {
                    "protocolVersion": requested,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.name, "version": self.version},
                })
            elif method == "ping":
                self._result(msg_id, {})
            elif method == "tools/list":
                self._result(msg_id, {"tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in self.tools.values()
                ]})
            elif method == "tools/call":
                self._result(msg_id, self._call(msg.get("params") or {}))
            elif method in ("resources/list", "prompts/list", "resources/templates/list"):
                key = {"resources/list": "resources", "prompts/list": "prompts",
                       "resources/templates/list": "resourceTemplates"}[method]
                self._result(msg_id, {key: []})
            else:
                self._error(msg_id, -32601, f"Method not found: {method}")
