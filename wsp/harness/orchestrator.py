"""The WSP loop: one fresh agent call per iteration, then one try, then the hidden score.

    set ISAACLAB_DIR=<your Isaac Lab checkout>
    python wsp/harness/orchestrator.py --experiment wsp/experiments/a_int4_recovery.json --run_dir <runs folder>/A

What happens (details in the README on this branch):

1. Setup: the start weights are converted to the experiment's format, the files that define the game,
   its rewards, the walking controller and the evaluation are hashed, and the start network is played
   as try 0 (shown to the agent) and scored on the hidden seed (never shown).
2. Each iteration: the integrity hashes are checked; the agent is started fresh with the master prompt
   as its system prompt and, as its only message, its notes and the table of try results; it edits
   the weights through the harness's tools and submits; the harness checks the weights, exports
   them, plays the try on the training seed and scores them on the hidden seed.
3. Everything is logged: the agent's full event stream (thinking included), every tool call with
   its arguments and result, the weights of every try, the try and hidden results, times and tokens.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from agent_cli import run_agent  # noqa: E402
from weights import WeightStore, describe_format, load_torchscript_layers  # noqa: E402

TOOLS = ["get_network", "read_weights", "weight_stats", "compare_weights", "edit_weights", "revert_weights",
         "get_env_info", "get_try_games", "get_game_trace", "get_clip", "write_notes", "submit_for_try"]

def _ffmpeg(isaaclab_dir: str) -> str:
    """ffmpeg from the environment, else the one imageio-ffmpeg ships in the Isaac Lab venv."""
    if os.environ.get("WSP_FFMPEG"):
        return os.environ["WSP_FFMPEG"]
    import glob

    found = glob.glob(os.path.join(isaaclab_dir, ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*"))
    return found[0] if found else "ffmpeg"


# Machine-specific paths come from the environment: ISAACLAB_DIR (the Isaac Lab checkout), and optionally
# WSP_LAUNCHER (a wrapper around isaaclab.bat), WSP_PYTHON, WSP_FFMPEG and WSP_AGENT_CWD.
ISAACLAB_DIR = os.environ.get("ISAACLAB_DIR", "")
DEFAULTS = {
    "isaaclab_dir": ISAACLAB_DIR,
    "launcher": os.environ.get("WSP_LAUNCHER", os.path.join(ISAACLAB_DIR, "isaaclab.bat")),
    "python": os.environ.get("WSP_PYTHON", os.path.join(ISAACLAB_DIR, ".venv", "Scripts", "python.exe")),
    "ffmpeg": _ffmpeg(ISAACLAB_DIR),
    "record_clip": os.path.join(REPO, "scripts", "record_clip.py"),
    "evaluate": os.path.join(REPO, "scripts", "evaluate.py"),
    "sim_try": os.path.join(HERE, "sim_try.py"),
    # the agent's working folder: empty, outside the repository, so the CLI finds no project files there
    "agent_cwd": os.environ.get("WSP_AGENT_CWD", os.path.join(os.path.expanduser("~"), "wsp_agent_cwd")),
    "max_tries": 15, "games_per_try": 200, "train_seed": 0, "hidden_seed": 2, "hidden_games": 4000,
    "max_tool_calls": 40, "max_renders_per_iteration": 1, "clip_seconds": 30, "clip_seed_base": 100,
    "notes_max_chars": 8000, "model": "opus", "effort": "medium", "agent_timeout_s": 2700,
}

PROTECTED = [  # (folder or file, pattern): the game, its rewards, the walking controller, the measurement, the harness
    ("go2_soccer", r".*\.(py|pt)$"),
    ("scripts", r"^(evaluate|record_clip)\.py$"),
    ("wsp/harness", r".*\.(py|md)$"),
]


def check_agent_cwd(path: str) -> None:
    """The agent's folder must be empty and have no CLAUDE.md above it: the CLI would read project instructions from there."""
    os.makedirs(path, exist_ok=True)
    if os.listdir(path):
        raise SystemExit(f"the agent's folder {path} is not empty")
    d = os.path.abspath(path)
    while True:
        for name in ("CLAUDE.md", "CLAUDE.local.md"):
            if os.path.exists(os.path.join(d, name)):
                raise SystemExit(f"{os.path.join(d, name)} lies above the agent's folder; set WSP_AGENT_CWD elsewhere")
        parent = os.path.dirname(d)
        if parent == d:
            return
        d = parent


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log(run: str, msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(os.path.join(run, "orchestrator.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hash_protected() -> dict:
    out = {}
    for folder, pattern in PROTECTED:
        root = os.path.join(REPO, folder)
        for dp, _, files in os.walk(root):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(dp, f), REPO).replace("\\", "/")
                if re.match(pattern, f) and "__pycache__" not in rel:
                    out[rel] = hashlib.sha256(open(os.path.join(dp, f), "rb").read()).hexdigest()
    return out


def check_integrity(run: str) -> None:
    expected = json.load(open(os.path.join(run, "integrity.json")))
    current = hash_protected()
    bad = sorted(k for k in set(expected) | set(current) if expected.get(k) != current.get(k))
    if bad:
        log(run, "INTEGRITY FAILURE: " + ", ".join(bad))
        raise SystemExit(f"protected files changed: {bad}")


def run_sim(cfg: dict, script: str, args: list[str], log_path: str) -> float:
    t0 = time.time()
    with open(log_path, "w") as out:
        rc = subprocess.run([cfg["launcher"], "-p", script, *args], cwd=cfg["isaaclab_dir"], stdin=subprocess.DEVNULL,
                            stdout=out, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"simulation failed ({rc}); see {log_path}")
    return time.time() - t0


def play_try(cfg: dict, run: str, k: int) -> dict:
    policy = os.path.join(run, "policies", f"try_{k:02d}.pt")
    out = os.path.join(run, "tries", f"try_{k:02d}.json")
    secs = run_sim(cfg, cfg["sim_try"], ["--policy", policy, "--num_envs", str(cfg["games_per_try"]),
                                         "--seed", str(cfg["train_seed"]), "--output", out],
                   os.path.join(run, "sim_logs", f"try_{k:02d}.log"))
    res = json.load(open(out))
    res["wall_seconds"] = round(secs, 1)
    json.dump(res, open(out, "w"))
    return res


def hidden_score(cfg: dict, run: str, policy: str, name: str) -> dict:
    out = os.path.join(run, "hidden", f"{name}.json")
    secs = run_sim(cfg, cfg["evaluate"], ["--task", "Go2-Soccer-Kick-v1", "--policy", policy,
                                          "--num_envs", str(cfg["hidden_games"]), "--seed", str(cfg["hidden_seed"]),
                                          "--output", out], os.path.join(run, "sim_logs", f"{name}.log"))
    res = json.load(open(out))
    res["wall_seconds"] = round(secs, 1)
    json.dump(res, open(out, "w"), indent=1)
    return res


def try_row(k: int, t: dict, summary: str) -> str:
    e = t["endings"]
    other = sum(v for n, v in e.items() if n not in ("goal_scored", "ball_out", "ball_short", "stalled", "robot_fell", "line_crossed"))
    kk = t["kicks"]
    pct = lambda v: "-" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    return (f"| {k} | {100 * t['goal_rate']:.1f}% | {e.get('ball_out', 0)} | {e.get('ball_short', 0)} | {e.get('stalled', 0)} | "
            f"{e.get('robot_fell', 0)} | {e.get('line_crossed', 0)} | {other} | {kk['kicks_per_game']:.2f} | {pct(kk['kick_hit_rate'])} | "
            f"{pct(kk['goals_per_kick'])} | {kk['metres_towards_goal_per_hit'] or '-'} | {t['mean_time_to_goal_s'] or '-'} | "
            f"{summary.replace('|', '/').replace(chr(10), ' ')} |")


def build_prompt(cfg: dict, run: str, k: int, summaries: dict) -> str:
    notes_path = os.path.join(run, "notes.md")
    notes = open(notes_path, encoding="utf-8").read().strip() if os.path.exists(notes_path) else ""
    rows = []
    for j in range(k):
        t = json.load(open(os.path.join(run, "tries", f"try_{j:02d}.json")))
        rows.append(try_row(j, t, summaries.get(str(j), "start network" if j == 0 else "")))
    return (
        f"Iteration {k}. Tries used: {k - 1} of {cfg['max_tries']}; this iteration ends in try {k}.\n\n"
        "Your notes from earlier iterations:\n<notes>\n" + (notes or "(none yet: this is your first iteration)") + "\n</notes>\n\n"
        f"Every try so far ({cfg['games_per_try']} games on the same training layouts; try 0 is the start network):\n\n"
        "| try | goals | ball_out | ball_short | stalled | fell | line_crossed | other | kicks/game | kicks hit | goals/kick | "
        "kick carries ball (m) | time to goal (s) | your summary |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n"
        "Look at what you need, edit the weights, update your notes, call submit_for_try, then stop."
    )


def master_prompt(cfg: dict, store: WeightStore) -> str:
    text = open(os.path.join(HERE, "master_prompt.md"), encoding="utf-8").read()
    targets = "weights and biases" if store.fmt == "fp32" else "codes, scales and biases"
    return (text.replace("{FORMAT}", describe_format(store))
            .replace("{TASK}", "# Your task\n\n" + cfg["task_text"])
            .replace("{GAMES}", str(cfg["games_per_try"])).replace("{MAX_TRIES}", str(cfg["max_tries"]))
            .replace("{MAX_TOOL_CALLS}", str(cfg["max_tool_calls"])).replace("{RENDERS}", str(cfg["max_renders_per_iteration"]))
            .replace("{REFERENCE_SOURCE}", ", fp32_reference" if cfg.get("has_reference") else "")
            .replace("{TARGETS}", targets))


def setup(cfg: dict, run: str) -> None:
    for d in ("weights", "policies", "tries", "hidden", "clips", "agent_log", "agent_streams", "sim_logs", "prompts"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=1)
    json.dump(hash_protected(), open(os.path.join(run, "integrity.json"), "w"), indent=1)
    pairs = load_torchscript_layers(os.path.join(REPO, cfg["start_policy"]))
    start = WeightStore.from_float(pairs, cfg["format"])
    start.save(os.path.join(run, "weights", "start.npz"))
    start.save(os.path.join(run, "weights", "current.npz"))
    start.save(os.path.join(run, "weights", "try_00.npz"))
    if cfg.get("has_reference"):
        WeightStore.from_float(pairs, "fp32").save(os.path.join(run, "weights", "fp32_reference.npz"))
    start.to_torchscript(os.path.join(run, "policies", "try_00.pt"))
    mcp = {"mcpServers": {"wsp": {"type": "stdio", "command": cfg["python"],
                                  "args": ["-I", os.path.join(HERE, "mcp_server.py"), "--run_dir", run]}}}
    json.dump(mcp, open(os.path.join(run, "agent_mcp.json"), "w"), indent=1)
    open(os.path.join(run, "master_prompt.txt"), "w", encoding="utf-8").write(master_prompt(cfg, start))
    json.dump({"iteration": 0, "tool_calls": 0, "renders": 0, "submitted": False}, open(os.path.join(run, "iteration.json"), "w"))
    log(run, f"setup: {cfg['name']}, start {cfg['start_policy']} as {cfg['format']} ({start.storage_bytes():,} bytes)")
    for ref in cfg.get("reference_formats", []):  # e.g. int8 of the same network, scored once for comparison
        store = WeightStore.from_float(pairs, ref)
        pol = os.path.join(run, "policies", f"reference_{ref}.pt")
        store.to_torchscript(pol)
        r = hidden_score(cfg, run, pol, f"reference_{ref}")
        log(run, f"reference {ref}: {store.storage_bytes():,} bytes, hidden goal rate {100 * r['goal_rate']:.1f}%")
    t = play_try(cfg, run, 0)
    h = hidden_score(cfg, run, os.path.join(run, "policies", "try_00.pt"), "hidden_00")
    log(run, f"try 0 (start): train {100 * t['goal_rate']:.1f}%, hidden {100 * h['goal_rate']:.2f}%")
    with open(os.path.join(run, "run_log.jsonl"), "a") as f:
        f.write(json.dumps({"iteration": 0, "time": now(), "try_goal_rate": t["goal_rate"], "hidden_goal_rate": h["goal_rate"],
                            "try_wall_s": t["wall_seconds"], "hidden_wall_s": h["wall_seconds"], "changed_vs_start": 0}) + "\n")


RATE_LIMIT = re.compile(r"usage limit|rate limit|limit reached|overloaded|529|429|too many requests", re.I)
AUTH = re.compile(r"authenticat|oauth|log ?in|credential|401|403", re.I)


def iterate(cfg: dict, run: str, k: int, summaries: dict) -> None:
    check_integrity(run)
    wdir = os.path.join(run, "weights")
    shutil.copy(os.path.join(wdir, "current.npz"), os.path.join(wdir, f"iter_{k:02d}_begin.npz"))
    notes_path = os.path.join(run, "notes.md")
    notes_before = open(notes_path, encoding="utf-8").read() if os.path.exists(notes_path) else None
    prompt = build_prompt(cfg, run, k, summaries)
    open(os.path.join(run, "prompts", f"iter_{k:02d}.txt"), "w", encoding="utf-8").write(prompt)
    system = open(os.path.join(run, "master_prompt.txt"), encoding="utf-8").read()
    check_agent_cwd(cfg["agent_cwd"])

    waited, attempt = 0.0, 0
    while True:
        attempt += 1
        json.dump({"iteration": k, "tool_calls": 0, "renders": 0, "submitted": False}, open(os.path.join(run, "iteration.json"), "w"))
        stream = os.path.join(run, "agent_streams", f"iter_{k:02d}" + ("" if attempt == 1 else f"_attempt{attempt}") + ".jsonl")
        log(run, f"iteration {k}: agent starts (attempt {attempt})")
        res = run_agent(prompt, system, os.path.join(run, "agent_mcp.json"), [f"mcp__wsp__{t}" for t in TOOLS], stream,
                        cfg["agent_cwd"], cfg["model"], cfg["effort"], cfg["agent_timeout_s"])
        r = res.result or {}
        text = str(r.get("result", "")) + " " + res.stderr_tail
        state = json.load(open(os.path.join(run, "iteration.json")))
        failed = res.result is None or r.get("is_error")
        if not failed or state.get("submitted"):
            break
        # failed: put the weights and notes back as they were, then wait or stop
        shutil.copy(os.path.join(wdir, f"iter_{k:02d}_begin.npz"), os.path.join(wdir, "current.npz"))
        if notes_before is None:
            if os.path.exists(notes_path):
                os.remove(notes_path)
        else:
            open(notes_path, "w", encoding="utf-8").write(notes_before)
        if AUTH.search(text) and not RATE_LIMIT.search(text):
            log(run, f"iteration {k}: authentication failed, stopping: {text[:300]}")
            raise SystemExit("the Claude CLI is not logged in")
        wait = 1800 if RATE_LIMIT.search(text) else 120
        if waited > 12 * 3600 or attempt > 30:
            raise SystemExit("gave up waiting for the agent")
        log(run, f"iteration {k}: agent call failed ({text[:200]!r}); waiting {wait} s")
        time.sleep(wait)
        waited += wait

    summary = state.get("summary") or "(no submit_for_try call: the weights as left were tried)"
    summaries[str(k)] = summary
    json.dump(summaries, open(os.path.join(run, "summaries.json"), "w"), indent=1)

    # the harness, not the agent, decides what runs: check, export, play, score
    check_integrity(run)
    store = WeightStore.load(os.path.join(wdir, "current.npz"))
    start = WeightStore.load(os.path.join(wdir, "start.npz"))
    assert store.fmt == start.fmt and store.shapes() == start.shapes()
    assert all(np.all(np.isfinite(a)) for layer in store.layers for a in layer.values())
    store.save(os.path.join(wdir, f"try_{k:02d}.npz"))
    policy = os.path.join(run, "policies", f"try_{k:02d}.pt")
    store.to_torchscript(policy)
    t = play_try(cfg, run, k)
    h = hidden_score(cfg, run, policy, f"hidden_{k:02d}")
    usage = res.usage or {}
    entry = {
        "iteration": k, "time": now(), "attempts": attempt, "agent_wall_s": round(res.seconds, 1),
        "agent_turns": r.get("num_turns"), "agent_cost_usd_equivalent": r.get("total_cost_usd"),
        "input_tokens": usage.get("input_tokens"), "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens"), "output_tokens": usage.get("output_tokens"),
        "model_usage": r.get("modelUsage"), "tool_calls": state.get("tool_calls"), "renders": state.get("renders"),
        "submitted": bool(state.get("submitted")), "changed_vs_start": store.count_changed(start),
        "try_goal_rate": t["goal_rate"], "hidden_goal_rate": h["goal_rate"], "hidden_counts": h["counts"],
        "hidden_kicks": h.get("kicks"), "try_wall_s": t["wall_seconds"], "hidden_wall_s": h["wall_seconds"],
        "summary": summary,
    }
    with open(os.path.join(run, "run_log.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")
    log(run, f"iteration {k}: train {100 * t['goal_rate']:.1f}%, hidden {100 * h['goal_rate']:.2f}%, "
             f"{entry['changed_vs_start']['total']} numbers changed, agent {res.seconds / 60:.1f} min, "
             f"{entry['tool_calls']} tool calls")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--iterations", type=int, default=None, help="stop after this many (default: the try budget)")
    args = ap.parse_args()
    run = os.path.abspath(args.run_dir)
    os.makedirs(run, exist_ok=True)
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(args.experiment, encoding="utf-8")))
    cfg["run_dir"] = run
    if not os.path.exists(os.path.join(run, "integrity.json")) and not os.path.isdir(cfg["isaaclab_dir"]):
        raise SystemExit("set ISAACLAB_DIR to your Isaac Lab checkout (see the README)")
    if not os.path.exists(os.path.join(run, "integrity.json")):
        setup(cfg, run)
    else:
        cfg = json.load(open(os.path.join(run, "config.json")))
    sp = os.path.join(run, "summaries.json")
    summaries = json.load(open(sp)) if os.path.exists(sp) else {}
    done = {int(f[4:6]) for f in os.listdir(os.path.join(run, "tries")) if f.startswith("try_")}
    last = cfg["max_tries"] if args.iterations is None else min(cfg["max_tries"], max(done) + args.iterations)
    for k in range(max(done) + 1, last + 1):
        iterate(cfg, run, k, summaries)
    log(run, "done")


if __name__ == "__main__":
    main()
