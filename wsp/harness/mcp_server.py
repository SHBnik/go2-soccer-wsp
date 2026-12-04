"""The WSP agent's only tools: an MCP server over stdio, started by the Claude CLI for one iteration.

Usage (written into the MCP config by the orchestrator)::

    python -I wsp/harness/mcp_server.py --run_dir <run>

Everything the agent can do is here: look at the weights, look at the game (its parameters, the
results of past tries game by game, traces of inputs and outputs, a short clip), change weights
through checked edits, keep notes, and submit the weights for the next try. There is no tool to run
code, touch files, run games directly, or see the hidden evaluation. Every call is logged.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_info  # noqa: E402
from mcp_stdio import StdioServer, ToolError  # noqa: E402
from weights import EditError, WeightStore, describe_format  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", required=True)
ARGS = parser.parse_args()
RUN = os.path.abspath(ARGS.run_dir)
CFG = json.load(open(os.path.join(RUN, "config.json")))
P = {
    "state": os.path.join(RUN, "iteration.json"),
    "current": os.path.join(RUN, "weights", "current.npz"),
    "notes": os.path.join(RUN, "notes.md"),
    "tries": os.path.join(RUN, "tries"),
    "weights": os.path.join(RUN, "weights"),
    "policies": os.path.join(RUN, "policies"),
    "clips": os.path.join(RUN, "clips"),
    "log": os.path.join(RUN, "agent_log"),
}
READ_LIMIT = 2048
TABLE_LIMIT = 128


def _state() -> dict:
    return json.load(open(P["state"]))


def _save_state(s: dict) -> None:
    tmp = P["state"] + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, P["state"])


def _log(name, args, content, is_error):
    s = _state()
    os.makedirs(P["log"], exist_ok=True)
    text = "".join(c.get("text", "") if c.get("type") == "text" else f"[{c.get('type')}]" for c in content)
    with open(os.path.join(P["log"], f"iter_{s['iteration']:02d}_tools.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), "tool": name, "args": args, "is_error": is_error,
                            "result": text[:20000]}) + "\n")


server = StdioServer("wsp", "1.0", on_call=_log)


def _guard(name: str, after_submit_ok: bool = False, counts: bool = True) -> dict:
    s = _state()
    if s.get("submitted") and not after_submit_ok:
        raise ToolError("you already submitted this iteration's weights; stop now")
    if counts:
        if s["tool_calls"] >= CFG["max_tool_calls"] and name not in ("write_notes", "submit_for_try"):
            raise ToolError(f"this iteration's {CFG['max_tool_calls']} tool calls are used up: "
                            "write your notes and call submit_for_try")
        s["tool_calls"] += 1
        _save_state(s)
    return s


def _tries_done() -> list[int]:
    return sorted(int(f[4:-5]) for f in os.listdir(P["tries"]) if f.startswith("try_") and f.endswith(".json"))


def _source(name: str | None) -> WeightStore:
    name = (name or "current").strip()
    if name == "current":
        return WeightStore.load(P["current"])
    if name == "start":
        return WeightStore.load(os.path.join(P["weights"], "start.npz"))
    if name == "fp32_reference":
        path = os.path.join(P["weights"], "fp32_reference.npz")
        if not os.path.exists(path):
            raise ToolError("there is no fp32_reference in this experiment")
        return WeightStore.load(path)
    if name.startswith("try:"):
        k = int(name[4:])
        path = os.path.join(P["weights"], f"try_{k:02d}.npz")
        if not os.path.exists(path):
            raise ToolError(f"no try {k} yet; tries so far: {_tries_done()}")
        return WeightStore.load(path)
    raise ToolError("source must be 'current', 'start', 'try:K'" + (", 'fp32_reference'" if CFG.get("has_reference") else ""))


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    return f"{v:.4g}"


def _sel(sel, n):
    from weights import _parse_index
    try:
        return _parse_index(sel, n, "index")
    except EditError as e:
        raise ToolError(str(e))


def _layer_target(store: WeightStore, layer, target) -> np.ndarray:
    if not isinstance(layer, int) or not 0 <= layer < 3:
        raise ToolError("layer must be 0, 1 or 2")
    try:
        return store.array(layer, target)
    except EditError as e:
        raise ToolError(str(e))


LAYER_SCHEMA = {"type": "integer", "enum": [0, 1, 2], "description": "0: inputs->hidden1, 1: hidden1->hidden2, 2: hidden2->outputs"}
SEL_SCHEMA = {"description": "'all', one index, a Python-style range 'a:b' (b excluded), or a list of indices",
              "anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "array", "items": {"type": "integer"}}]}
SOURCE_SCHEMA = {"type": "string", "description": "'current' (default), 'start', 'try:K' (the weights of try K)"
                 + (", 'fp32_reference' (the float32 network before quantization; read-only)" if CFG.get("has_reference") else "")}


# -- looking at the weights ------------------------------------------------------------------------


@server.tool("get_network", "The network's format, layer shapes, per-layer statistics, and this iteration's budget "
             "(tries used and left, tool calls left).", {"type": "object", "properties": {}})
def get_network(args):
    s = _guard("get_network")
    store = WeightStore.load(P["current"])
    start = WeightStore.load(os.path.join(P["weights"], "start.npz"))
    lines = [f"format: {store.fmt} ({describe_format(store)}); stored size {store.storage_bytes():,} bytes",
             "architecture: 31 -> Linear -> ReLU -> 128 -> Linear -> ReLU -> 128 -> Linear -> 4"]
    for i, (w, b) in enumerate(store.float_layers()):
        line = (f"layer{i}: weight {w.shape[0]}x{w.shape[1]} (min {_fmt(w.min())}, max {_fmt(w.max())}, "
                f"rms {_fmt(float(np.sqrt((w ** 2).mean())))}), bias {b.shape[0]} (min {_fmt(b.min())}, max {_fmt(b.max())})")
        if store.fmt != "fp32":
            c = store.layers[i]["code"]
            sc = store.layers[i]["scale"]
            from weights import CODE_RANGE
            lo, hi = CODE_RANGE[store.fmt]
            line += (f"; codes at the limits {lo}/{hi}: {int((c == lo).sum())}/{int((c == hi).sum())}; "
                     f"scales {_fmt(sc.min())} to {_fmt(sc.max())}")
        lines.append(line)
    changed = store.count_changed(start)
    lines.append(f"numbers changed since the start: {changed['total']}"
                 + (f" ({', '.join(f'{k} {v}' for k, v in changed.items() if k != 'total')})" if changed["total"] else ""))
    done = [k for k in _tries_done() if k > 0]
    lines.append(f"iteration {s['iteration']}; tries used {len(done)} of {CFG['max_tries']}; "
                 f"tool calls left this iteration {CFG['max_tool_calls'] - s['tool_calls']}; "
                 f"new clip renders left this iteration {CFG['max_renders_per_iteration'] - s['renders']}")
    return "\n".join(lines)


@server.tool("read_weights", f"Read a block of numbers (at most {READ_LIMIT} per call). target: 'weight' or 'bias' "
             "for a float32 network; 'code', 'scale', 'bias' or 'weight' (decoded scale*code, read-only) for a "
             "quantized one. Rows are a layer's output neurons, cols its inputs.",
             {"type": "object", "properties": {
                 "layer": LAYER_SCHEMA, "target": {"type": "string"}, "rows": SEL_SCHEMA, "cols": SEL_SCHEMA,
                 "source": SOURCE_SCHEMA}, "required": ["layer", "target"]})
def read_weights(args):
    _guard("read_weights")
    store = _source(args.get("source"))
    arr = _layer_target(store, args["layer"], args["target"])
    rows = _sel(args.get("rows", "all"), arr.shape[0])
    head = f"layer{args['layer']}.{args['target']} ({args.get('source') or 'current'}, {store.fmt})"
    if arr.ndim == 1:
        if rows.size > READ_LIMIT:
            raise ToolError(f"too many numbers ({rows.size}); at most {READ_LIMIT} per call")
        vals = arr[rows]
        return head + "\n" + "\n".join(f"r{r}: {_fmt(v) if arr.dtype != np.int8 else int(v)}" for r, v in zip(rows, vals))
    cols = _sel(args.get("cols", "all"), arr.shape[1])
    if rows.size * cols.size > READ_LIMIT:
        raise ToolError(f"{rows.size}x{cols.size} = {rows.size * cols.size} numbers; at most {READ_LIMIT} per call")
    block = arr[np.ix_(rows, cols)]
    out = [head, "cols: " + " ".join(f"c{c}" for c in cols)]
    for r, vals in zip(rows, block):
        out.append(f"r{r}: " + " ".join(str(int(v)) if arr.dtype == np.int8 else _fmt(v) for v in vals))
    return "\n".join(out)


@server.tool("weight_stats", "Per-row or per-column statistics of a weight matrix (or of a bias/scale vector): "
             "min, max, mean, mean |x|, rms; for codes also how many sit at the limits.",
             {"type": "object", "properties": {
                 "layer": LAYER_SCHEMA, "target": {"type": "string"},
                 "by": {"type": "string", "enum": ["rows", "cols"]}, "select": SEL_SCHEMA, "source": SOURCE_SCHEMA},
              "required": ["layer", "target"]})
def weight_stats(args):
    _guard("weight_stats")
    store = _source(args.get("source"))
    arr = _layer_target(store, args["layer"], args["target"]).astype(np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        by = "rows"
    else:
        by = args.get("by", "rows")
    mat = arr if by == "rows" else arr.T
    idx = _sel(args.get("select", "all"), mat.shape[0])
    if idx.size > TABLE_LIMIT:
        raise ToolError(f"at most {TABLE_LIMIT} lines per call")
    is_code = args["target"] == "code"
    if is_code:
        from weights import CODE_RANGE
        lo, hi = CODE_RANGE[store.fmt]
    out = [f"layer{args['layer']}.{args['target']} by {by} ({args.get('source') or 'current'}): "
           "index: min max mean mean|x| rms" + (" at_limits" if is_code else "")]
    for i in idx:
        v = mat[i]
        line = f"{by[0]}{i}: {_fmt(v.min())} {_fmt(v.max())} {_fmt(v.mean())} {_fmt(np.abs(v).mean())} {_fmt(np.sqrt((v ** 2).mean()))}"
        if is_code:
            line += f" {int(((v == lo) | (v == hi)).sum())}"
        out.append(line)
    return "\n".join(out)


@server.tool("compare_weights", "Compare two weight sets: how many stored numbers differ per layer, and the largest "
             "differences of the decoded weights and biases.",
             {"type": "object", "properties": {"a": SOURCE_SCHEMA, "b": SOURCE_SCHEMA,
                                               "top": {"type": "integer", "description": "how many largest differences to list (max 40)"}},
              "required": ["a", "b"]})
def compare_weights(args):
    _guard("compare_weights")
    a, b = _source(args["a"]), _source(args["b"])
    out = [f"{args['a']} vs {args['b']}"]
    if a.fmt == b.fmt:
        ch = a.count_changed(b)
        out.append(f"stored numbers that differ: {ch['total']}" + "".join(f"; {k} {v}" for k, v in ch.items() if k != "total"))
    top = max(1, min(40, int(args.get("top", 15))))
    diffs = []
    for i, ((wa, ba), (wb, bb)) in enumerate(zip(a.float_layers(), b.float_layers())):
        d = np.abs(wa - wb)
        out.append(f"layer{i}: decoded weights differ in {int((d > 0).sum())} places, max |diff| {_fmt(d.max())}, "
                   f"rms diff {_fmt(float(np.sqrt((d ** 2).mean())))}; biases differ in {int((ba != bb).sum())}")
        for r, c in zip(*np.unravel_index(np.argsort(-d, axis=None)[:top], d.shape)):
            if d[r, c] > 0:
                diffs.append((d[r, c], f"layer{i}.weight[r{r}, c{c}]: {_fmt(wa[r, c])} vs {_fmt(wb[r, c])}"))
    diffs.sort(key=lambda t: -t[0])
    out += [t[1] for t in diffs[:top]]
    return "\n".join(out)


# -- changing the weights --------------------------------------------------------------------------


EDIT_SCHEMA = {"type": "object", "properties": {
    "layer": LAYER_SCHEMA,
    "target": {"type": "string", "description": "'weight' or 'bias' (float32 network); 'code', 'scale' or 'bias' (quantized)"},
    "op": {"type": "string", "enum": ["set", "add", "scale"], "description": "set to value; add value; multiply by value "
           "(not for codes)"},
    "rows": SEL_SCHEMA, "cols": SEL_SCHEMA,
    "value": {"description": "one number for the whole selection, or a list (1-D for a vector, list of rows for a "
              "matrix block) of exactly the selection's shape"}},
    "required": ["layer", "target", "op", "value"]}


@server.tool("edit_weights", "Change weights. All edits of one call are checked first and applied together, or none "
             "is (at most 64 edits per call). Codes must stay whole numbers in range, scales positive float16 "
             "numbers. Give a short reason: it is logged.",
             {"type": "object", "properties": {"edits": {"type": "array", "items": EDIT_SCHEMA},
                                               "reason": {"type": "string"}}, "required": ["edits", "reason"]})
def edit_weights(args):
    _guard("edit_weights")
    edits = args.get("edits") or []
    if not isinstance(edits, list) or not edits:
        raise ToolError("give a non-empty list of edits")
    if len(edits) > 64:
        raise ToolError("at most 64 edits per call")
    store = WeightStore.load(P["current"])
    before = store.copy()
    done = []
    for i, e in enumerate(edits):
        try:
            done.append(store.apply_edit(e))
        except EditError as exc:
            raise ToolError(f"edit {i} refused, nothing was changed: {exc}")
    store.save(P["current"])
    changed = store.count_changed(before)["total"]
    start_changed = store.count_changed(WeightStore.load(os.path.join(P["weights"], "start.npz")))["total"]
    return "\n".join(done + [f"{changed} stored numbers changed by this call; {start_changed} differ from the start in total"])


@server.tool("revert_weights", "Replace the current weights with the start weights or those of an earlier try.",
             {"type": "object", "properties": {"to": {"type": "string", "description": "'start' or 'try:K'"}},
              "required": ["to"]})
def revert_weights(args):
    _guard("revert_weights")
    if args["to"] not in ("start",) and not str(args["to"]).startswith("try:"):
        raise ToolError("to must be 'start' or 'try:K'")
    store = _source(args["to"])
    store.save(P["current"])
    return f"current weights are now those of {args['to']}"


# -- looking at the game ---------------------------------------------------------------------------


@server.tool("get_env_info", "The game's parameters as numbers, one section per call: " + ", ".join(env_info.SECTIONS),
             {"type": "object", "properties": {"section": {"type": "string", "enum": list(env_info.SECTIONS)}},
              "required": ["section"]})
def get_env_info(args):
    _guard("get_env_info")
    try:
        return json.dumps(env_info.section(args["section"]), indent=1)
    except KeyError:
        raise ToolError(f"section must be one of {', '.join(env_info.SECTIONS)}")


def _try(k: int) -> dict:
    path = os.path.join(P["tries"], f"try_{k:02d}.json")
    if not os.path.exists(path):
        raise ToolError(f"no try {k}; tries so far: {_tries_done()}")
    return json.load(open(path))


@server.tool("get_try_games", "The games of a try, one line each (at most 40 per call): ending, time, kicks, how far "
             "kicks carried the ball, start layout (robot x, y, heading; ball x, y) and where robot and ball were "
             "last seen. Field coordinates: +x towards the target goal at x = 6.",
             {"type": "object", "properties": {
                 "try_id": {"type": "integer", "description": "0 is the start network"},
                 "ending": {"type": "string", "description": "only games with this ending, e.g. 'ball_out'"},
                 "offset": {"type": "integer"}, "limit": {"type": "integer"},
                 "with_cones": {"type": "boolean"}}, "required": ["try_id"]})
def get_try_games(args):
    _guard("get_try_games")
    t = _try(int(args["try_id"]))
    games = t["per_game"]
    if args.get("ending"):
        games = [g for g in games if g["ending"] == args["ending"]]
    off, lim = int(args.get("offset", 0)), max(1, min(40, int(args.get("limit", 40))))
    sel = games[off:off + lim]
    out = [f"try {args['try_id']}: {len(games)} games match; showing {off} to {off + len(sel) - 1}",
           "game ending time_s kicks/hit/missed kick_m robot_start(x,y,heading) ball_start(x,y) robot_last(x,y) ball_last(x,y)"]
    for g in sel:
        line = (f"{g['game']} {g['ending']} {g['time_s']} {g['kicks']}/{g['kicks_hit']}/{g['kicks_missed']} "
                f"{g['kick_metres_to_goal']} ({g['start_robot_xy'][0]},{g['start_robot_xy'][1]},{int(g['start_robot_heading_deg'])}) "
                f"({g['start_ball_xy'][0]},{g['start_ball_xy'][1]}) ({g['last_robot_xy'][0]},{g['last_robot_xy'][1]}) "
                f"({g['last_ball_xy'][0]},{g['last_ball_xy'][1]})")
        if args.get("with_cones"):
            line += " cones " + " ".join(f"({c[0]},{c[1]})" for c in g["start_cones_xy"])
        out.append(line)
    return "\n".join(out)


@server.tool("get_game_trace", "For one of the first 8 games of a try: the network's 31 inputs and 4 outputs every "
             "0.5 s until the game ended (inputs as the network sees them, already scaled).",
             {"type": "object", "properties": {"try_id": {"type": "integer"}, "game": {"type": "integer", "minimum": 0, "maximum": 7},
                                               "from_s": {"type": "number"}, "to_s": {"type": "number"}},
              "required": ["try_id", "game"]})
def get_game_trace(args):
    _guard("get_game_trace")
    t = _try(int(args["try_id"]))
    g = int(args["game"])
    traces = {tr["game"]: tr["steps"] for tr in t["traces"]}
    if g not in traces:
        raise ToolError(f"traces exist for games {sorted(traces)}")
    lo, hi = float(args.get("from_s", 0)), float(args.get("to_s", 1e9))
    steps = [s for s in traces[g] if lo <= s["t"] <= hi]
    info = t["per_game"][g]
    out = [f"try {args['try_id']} game {g}: ended {info['ending']} at {info['time_s']} s",
           "t | inputs 0..30 | outputs (forward, sideways, turning, kick)"]
    for s in steps:
        out.append(f"{s['t']} | {' '.join(_fmt(v) for v in s['inputs'])} | {' '.join(_fmt(v) for v in s['outputs'])}")
    return "\n".join(out)


def _render_clip(k: int, layout: int, out_dir: str) -> list[str]:
    policy = os.path.join(P["policies"], f"try_{k:02d}.pt")
    log = os.path.join(out_dir, "render.log")
    os.makedirs(out_dir, exist_ok=True)
    with open(log, "w") as out:
        subprocess.run([CFG["launcher"], "-p", CFG["record_clip"], "--task", "Go2-Soccer-Kick-v1", "--num_envs", "1",
                        "--policy", policy, "--seconds", str(CFG["clip_seconds"]), "--seed", str(CFG["clip_seed_base"] + layout),
                        "--video_dir", out_dir], cwd=CFG["isaaclab_dir"], stdin=subprocess.DEVNULL, stdout=out,
                       stderr=subprocess.STDOUT, timeout=900)
    ends = [line.strip() for line in open(log, encoding="utf-8", errors="replace") if line.startswith("episode end at")]
    return ends


def _contact_sheet(video: str, out_png: str, seconds: float, n: int = 12) -> None:
    from PIL import Image, ImageDraw

    frames = []
    for j in range(n):
        t = 0.5 + (seconds - 0.5) * j / n  # the renderer's very first frame is dark
        png = out_png + f".f{j:02d}.png"
        subprocess.run([CFG["ffmpeg"], "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
                        "-vf", "scale=640:-1", png], check=True, timeout=120)
        im = Image.open(png).convert("RGB")
        ImageDraw.Draw(im).rectangle([0, 0, 92, 26], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((6, 6), f"t = {t:4.1f} s", fill=(255, 255, 255))
        frames.append(im)
        os.remove(png)
    w, h = frames[0].size
    sheet = Image.new("RGB", (4 * w, 3 * h))
    for j, im in enumerate(frames):
        sheet.paste(im, ((j % 4) * w, (j // 4) * h))
    sheet.save(out_png, optimize=True)


@server.tool("get_clip", "A short clip of a try's network playing (12 frames over 30 s, as one image, camera above "
             "the right touchline looking across the field: the target goal is on the right), with the time and "
             "reason each game ended. layout 0-9 picks one of 10 fixed start layouts (not those of the tries). "
             "A new clip takes about 2 minutes to render; only a limited number of new renders per iteration.",
             {"type": "object", "properties": {"try_id": {"type": "integer"}, "layout": {"type": "integer", "minimum": 0, "maximum": 9}},
              "required": ["try_id"]})
def get_clip(args):
    s = _guard("get_clip")
    k, layout = int(args["try_id"]), int(args.get("layout", 0))
    _try(k)
    out_dir = os.path.join(P["clips"], f"try_{k:02d}_layout_{layout}")
    sheet = os.path.join(out_dir, "sheet.png")
    ends_path = os.path.join(out_dir, "ends.json")
    if not os.path.exists(sheet):
        if s["renders"] >= CFG["max_renders_per_iteration"]:
            raise ToolError("no new clip renders left this iteration (clips already rendered are still available)")
        s["renders"] += 1
        _save_state(s)
        ends = _render_clip(k, layout, out_dir)
        videos = [os.path.join(dp, f) for dp, _, fs in os.walk(out_dir) for f in fs if f.endswith(".mp4")]
        if not videos:
            raise ToolError("the clip failed to render")
        _contact_sheet(videos[0], sheet, float(CFG["clip_seconds"]))
        json.dump(ends, open(ends_path, "w"))
    ends = json.load(open(ends_path))
    data = base64.b64encode(open(sheet, "rb").read()).decode()
    text = (f"try {k}, layout {layout}: {CFG['clip_seconds']} s of play; frames left to right, top to bottom. "
            "Field: 12 x 8 m, target goal on the right (x = +6), red shooting line at x = +2, own goal on the left. "
            "Games that ended in the clip (a new game starts right after each):\n" + ("\n".join(ends) or "none"))
    return [{"type": "text", "text": text}, {"type": "image", "data": data, "mimeType": "image/png"}]


# -- notes and submission --------------------------------------------------------------------------


@server.tool("write_notes", "Your notes file, the only thing that carries over to your next iteration besides the "
             f"try results (at most {CFG['notes_max_chars']} characters). mode 'replace' (default) or 'append'.",
             {"type": "object", "properties": {"text": {"type": "string"}, "mode": {"type": "string", "enum": ["replace", "append"]}},
              "required": ["text"]})
def write_notes(args):
    _guard("write_notes", after_submit_ok=True)
    old = open(P["notes"], encoding="utf-8").read() if os.path.exists(P["notes"]) else ""
    new = args["text"] if args.get("mode", "replace") == "replace" else (old + ("\n" if old else "") + args["text"])
    if len(new) > CFG["notes_max_chars"]:
        raise ToolError(f"notes would be {len(new)} characters; the limit is {CFG['notes_max_chars']}. Shorten them.")
    open(P["notes"], "w", encoding="utf-8").write(new)
    return f"notes saved ({len(new)} characters)"


@server.tool("submit_for_try", "End this iteration: the harness plays the next try with the current weights after you "
             "stop, and starts your next iteration with its results. Give a short summary of what you changed and why. "
             "Edits are refused after this.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]})
def submit_for_try(args):
    s = _guard("submit_for_try")
    s["submitted"] = True
    s["summary"] = str(args["summary"])[:1500]
    _save_state(s)
    return "Submitted. Make sure your notes are written, then stop."


if __name__ == "__main__":
    server.serve()
