"""Run one fresh, headless Claude Code agent on the user's own subscription, with only the harness's tools.

Each call is a new ``claude -p`` process: no conversation is resumed or saved, no user or project
settings, CLAUDE.md, memory, skills, plugins or hooks are loaded, every built-in tool (Bash, Read,
Edit, Write, WebFetch, ...) is removed, and the only MCP server is the harness's. The process gets
a minimal environment, so nothing of the parent Claude Code session (its messaging socket, session
ids) leaks in. The full event stream, thinking included, is written to a JSONL file.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field

CLAUDE_EXE = os.environ.get("WSP_CLAUDE_EXE", os.path.expanduser(r"~\.local\bin\claude.exe"))

BUILT_IN_TOOLS = (
    "Agent Task Bash BashOutput KillShell PowerShell Edit MultiEdit Write Read NotebookEdit NotebookRead Glob Grep "
    "LS WebFetch WebSearch TodoWrite ExitPlanMode EnterPlanMode Skill SlashCommand AskUserQuestion Monitor "
    "ListMcpResourcesTool ReadMcpResourceTool ToolSearch SendMessage CronCreate CronDelete CronList "
    "EnterWorktree ExitWorktree RemoteTrigger ScheduleWakeup TaskStop Workflow"
).split()
"""Denied by name as well, in case a future CLI version adds one back despite ``--tools ""``."""

_ENV_KEEP = (
    "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
    "COMMONPROGRAMFILES", "TEMP", "TMP", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "OS",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "NODE_USE_SYSTEM_CA",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS",
)


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEEP}
    env.update({
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "MCP_TOOL_TIMEOUT": "900000",
        "MCP_TIMEOUT": "60000",
    })
    env.update(extra or {})
    return env


@dataclass
class AgentRun:
    returncode: int
    seconds: float
    result: dict | None
    init: dict | None
    events: int
    timed_out: bool = False
    stderr_tail: str = ""
    usage: dict = field(default_factory=dict)


def run_agent(
    prompt: str,
    system_prompt: str,
    mcp_config_path: str,
    allowed_tools: list[str],
    stream_path: str,
    cwd: str,
    model: str = "opus",
    effort: str = "medium",
    timeout_s: float = 1800.0,
) -> AgentRun:
    cmd = [
        CLAUDE_EXE, "-p",
        "--model", model,
        "--effort", effort,
        "--output-format", "stream-json", "--verbose",
        "--system-prompt", system_prompt,
        "--tools", "",
        "--disallowedTools", *BUILT_IN_TOOLS,
        "--strict-mcp-config", "--mcp-config", mcp_config_path,
        "--allowedTools", *allowed_tools,
        "--permission-mode", "dontAsk",
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--no-chrome",
    ]
    start = time.time()
    init, result, events, timed_out = None, None, 0, False
    with open(stream_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=clean_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
        # the prompt goes in on stdin: no length limit, and nothing of it shows in the process list
        proc.stdin.write(prompt)
        proc.stdin.close()
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                events += 1
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "system" and event.get("subtype") == "init":
                    init = event
                    # regulation: the session must expose exactly the harness's tools, nothing else
                    extra = sorted(set(event.get("tools", [])) - set(allowed_tools))
                    if extra:
                        proc.kill()
                        raise RuntimeError(f"agent session exposes tools beyond the harness's: {extra}")
                elif event.get("type") == "result":
                    result = event
                if time.time() - start > timeout_s:
                    timed_out = True
                    proc.kill()
                    break
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        stderr = proc.stderr.read() if proc.stderr else ""
    usage = (result or {}).get("usage") or {}
    return AgentRun(proc.returncode, time.time() - start, result, init, events, timed_out, stderr[-4000:], usage)
