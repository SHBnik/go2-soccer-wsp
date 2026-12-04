"""The decision network's weights as the WSP agent sees and edits them.

Three formats, all for the same 31 -> 128 -> 128 -> 4 ReLU network (three linear layers):

* ``fp32``: weights and biases as float32. Editable: ``weight``, ``bias``.
* ``int8``: per output row, ``weight = scale[row] * code`` with integer codes in [-127, 127] and one
  float16 scale per row; biases float32. Editable: ``code``, ``scale``, ``bias``.
* ``int4``: the same with codes in [-8, 7] (4 bits). One scale per row means a group of 31 weights in
  the first layer and 128 in the other two (the common group size of 4-bit weight formats).

The simulator runs the network in float32 with the weights decoded from the codes (``to_torchscript``),
the same way the earlier quantization experiments were measured.

Every edit goes through :meth:`WeightStore.apply_edit`, which checks shapes, finiteness, ranges, and for
the quantized formats that codes stay integers in range and scales stay positive float16 numbers.
"""

from __future__ import annotations

import io
import json
import os

import numpy as np

LAYER_NAMES = ("layer0 (inputs 31 -> hidden1 128)", "layer1 (hidden1 128 -> hidden2 128)", "layer2 (hidden2 128 -> outputs 4)")
CODE_RANGE = {"int8": (-127, 127), "int4": (-8, 7)}
MAX_ABS = {"weight": 50.0, "bias": 50.0, "scale": 10.0}


class EditError(ValueError):
    pass


def load_torchscript_layers(path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(weight, bias) of each linear layer of a TorchScript MLP (nn.Sequential of Linear/ReLU)."""
    import torch

    module = torch.jit.load(path, map_location="cpu")
    state = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in module.state_dict().items()}
    indices = sorted({int(k.split(".")[0]) for k in state if k.endswith(".weight")})
    return [(state[f"{i}.weight"].copy(), state[f"{i}.bias"].copy()) for i in indices]


def quantize_rows(w: np.ndarray, fmt: str) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric round-to-nearest, one float16 scale per output row (scale = max|w| / qmax)."""
    lo, hi = CODE_RANGE[fmt]
    qmax = hi  # 127 or 7: the largest weight of a row maps to +-qmax
    absmax = np.abs(w).max(axis=1)
    scale = np.where(absmax > 0, absmax / qmax, 1.0).astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint(w / scale[:, None]), lo, hi).astype(np.int8)
    return codes, scale


def _parse_index(sel, n: int, what: str) -> np.ndarray:
    """``"all"``, an int, ``"a:b"`` (Python slice, end excluded) or a list of ints -> index array."""
    if sel is None or sel == "all":
        return np.arange(n)
    if isinstance(sel, int):
        idx = np.array([sel])
    elif isinstance(sel, str):
        if ":" in sel:
            a, b = sel.split(":", 1)
            idx = np.arange(n)[slice(int(a) if a.strip() else None, int(b) if b.strip() else None)]
        else:
            idx = np.array([int(sel)])
    elif isinstance(sel, list):
        idx = np.array([int(v) for v in sel])
    else:
        raise EditError(f"bad {what} selector {sel!r}: use 'all', an index, 'a:b', or a list of indices")
    if idx.size == 0:
        raise EditError(f"{what} selector {sel!r} selects nothing")
    if idx.min() < 0 or idx.max() >= n:
        raise EditError(f"{what} index out of range 0..{n - 1}: {sel!r}")
    if len(set(idx.tolist())) != idx.size:
        raise EditError(f"{what} selector repeats an index: {sel!r}")
    return idx


class WeightStore:
    def __init__(self, fmt: str, layers: list[dict]):
        if fmt not in ("fp32", "int8", "int4"):
            raise ValueError(fmt)
        self.fmt = fmt
        self.layers = layers  # each: fp32 {"weight","bias"}; quantized {"code","scale","bias"}

    # -- construction / persistence -------------------------------------------------------------

    @classmethod
    def from_float(cls, pairs: list[tuple[np.ndarray, np.ndarray]], fmt: str) -> "WeightStore":
        layers = []
        for w, b in pairs:
            if fmt == "fp32":
                layers.append({"weight": w.astype(np.float32).copy(), "bias": b.astype(np.float32).copy()})
            else:
                code, scale = quantize_rows(w.astype(np.float32), fmt)
                layers.append({"code": code, "scale": scale, "bias": b.astype(np.float32).copy()})
        return cls(fmt, layers)

    def save(self, path: str) -> None:
        arrays = {f"l{i}_{k}": v for i, layer in enumerate(self.layers) for k, v in layer.items()}
        buf = io.BytesIO()
        np.savez(buf, fmt=np.array(self.fmt), **arrays)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(buf.getvalue())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "WeightStore":
        with np.load(path) as z:
            fmt = str(z["fmt"])
            n = 1 + max(int(k.split("_")[0][1:]) for k in z.files if k.startswith("l"))
            keys = ("weight", "bias") if fmt == "fp32" else ("code", "scale", "bias")
            layers = [{k: z[f"l{i}_{k}"].copy() for k in keys} for i in range(n)]
        return cls(fmt, layers)

    def copy(self) -> "WeightStore":
        return WeightStore(self.fmt, [{k: v.copy() for k, v in layer.items()} for layer in self.layers])

    # -- views ----------------------------------------------------------------------------------

    @property
    def targets(self) -> tuple[str, ...]:
        return ("weight", "bias") if self.fmt == "fp32" else ("code", "scale", "bias")

    def float_layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The weights the simulator uses (decoded from codes for the quantized formats)."""
        out = []
        for layer in self.layers:
            if self.fmt == "fp32":
                out.append((layer["weight"], layer["bias"]))
            else:
                out.append((layer["code"].astype(np.float32) * layer["scale"][:, None], layer["bias"]))
        return out

    def array(self, layer: int, target: str) -> np.ndarray:
        if target == "weight" and self.fmt != "fp32":
            return self.float_layers()[layer][0]  # decoded, read-only view
        if target not in self.layers[layer]:
            raise EditError(f"this network ({self.fmt}) has no '{target}'; it has {', '.join(self.targets)}")
        return self.layers[layer][target]

    def shapes(self) -> list[tuple[int, int]]:
        return [tuple(w.shape) for w, _ in self.float_layers()]

    def storage_bytes(self) -> int:
        total = 0
        for layer in self.layers:
            if self.fmt == "fp32":
                total += layer["weight"].size * 4 + layer["bias"].size * 4
            else:
                bits = 8 if self.fmt == "int8" else 4
                total += (layer["code"].size * bits + 7) // 8 + layer["scale"].size * 2 + layer["bias"].size * 4
        return total

    def count_changed(self, other: "WeightStore") -> dict:
        """How many stored numbers differ from ``other`` (same format), per layer and target."""
        out, total = {}, 0
        for i, (a, b) in enumerate(zip(self.layers, other.layers)):
            for k in a:
                n = int((a[k] != b[k]).sum())
                if n:
                    out[f"layer{i}.{k}"] = n
                    total += n
        out["total"] = total
        return out

    # -- edits ----------------------------------------------------------------------------------

    def apply_edit(self, edit: dict) -> str:
        """Apply one edit in place after checking it; return a one-line description. Raises EditError."""
        layer = edit.get("layer")
        if not isinstance(layer, int) or not 0 <= layer < len(self.layers):
            raise EditError(f"layer must be 0, 1 or 2, got {layer!r}")
        target = edit.get("target")
        if target not in self.targets:
            raise EditError(f"target must be one of {', '.join(self.targets)} for this {self.fmt} network, got {target!r}")
        op = edit.get("op")
        if op not in ("set", "add", "scale"):
            raise EditError(f"op must be 'set', 'add' or 'scale', got {op!r}")
        if "value" not in edit:
            raise EditError("missing 'value'")
        arr = self.layers[layer][target]
        two_d = arr.ndim == 2
        rows = _parse_index(edit.get("rows", "all"), arr.shape[0], "rows")
        if two_d:
            cols = _parse_index(edit.get("cols", "all"), arr.shape[1], "cols")
            sel_shape = (rows.size, cols.size)
            current = arr[np.ix_(rows, cols)].astype(np.float64)
        else:
            if edit.get("cols") not in (None, "all"):
                raise EditError(f"'{target}' is one number per row: give rows only, no cols")
            sel_shape = (rows.size,)
            current = arr[rows].astype(np.float64)

        try:
            value = np.array(edit["value"], dtype=np.float64)
        except (TypeError, ValueError):
            raise EditError("value must be a number or a (nested) list of numbers")
        if value.ndim != 0 and value.shape != sel_shape:
            raise EditError(f"value has shape {list(value.shape)}, the selection has shape {list(sel_shape)} "
                            "(give one number for all, or a list of exactly that shape)")
        if not np.all(np.isfinite(value)):
            raise EditError("value must be finite")

        if op == "set":
            new = np.broadcast_to(value, sel_shape).astype(np.float64)
        elif op == "add":
            new = current + value
        else:
            if target == "code":
                raise EditError("codes are integers: use 'set' or 'add' on codes, or 'scale' the row's 'scale'")
            new = current * value

        if target == "code":
            lo, hi = CODE_RANGE[self.fmt]
            if not np.all(new == np.rint(new)):
                raise EditError("codes must be whole numbers")
            if new.min() < lo or new.max() > hi:
                raise EditError(f"codes must stay in [{lo}, {hi}] ({self.fmt}); this edit gives "
                                f"[{int(new.min())}, {int(new.max())}]")
            stored = new.astype(np.int8)
        elif target == "scale":
            if np.any(new <= 0):
                raise EditError("scales must be positive")
            if new.max() > MAX_ABS["scale"]:
                raise EditError(f"scales are limited to {MAX_ABS['scale']}")
            stored = new.astype(np.float16).astype(np.float32)  # scales are float16 numbers
            if np.any(stored <= 0):
                raise EditError("a scale this small rounds to 0 in float16")
        else:
            if np.abs(new).max() > MAX_ABS[target]:
                raise EditError(f"|{target}| is limited to {MAX_ABS[target]}")
            stored = new.astype(np.float32)

        if two_d:
            arr[np.ix_(rows, cols)] = stored
        else:
            arr[rows] = stored
        n = int(np.prod(sel_shape))
        where = f"rows {edit.get('rows', 'all')}" + (f", cols {edit.get('cols', 'all')}" if two_d else "")
        return f"layer{layer}.{target} {op} on {n} entr{'y' if n == 1 else 'ies'} ({where})"

    # -- export ---------------------------------------------------------------------------------

    def to_torchscript(self, path: str) -> None:
        import torch
        from torch import nn

        mods: list[nn.Module] = []
        pairs = self.float_layers()
        for i, (w, b) in enumerate(pairs):
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)))
            lin.bias.data.copy_(torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)))
            mods.append(lin)
            if i < len(pairs) - 1:
                mods.append(nn.ReLU())
        torch.jit.script(nn.Sequential(*mods).eval()).save(path)


def describe_format(store: WeightStore) -> str:
    if store.fmt == "fp32":
        return "float32 weights and biases"
    lo, hi = CODE_RANGE[store.fmt]
    bits = 8 if store.fmt == "int8" else 4
    return (f"{bits}-bit: weight[r, c] = scale[r] * code[r, c], integer codes in [{lo}, {hi}], one float16 scale "
            "per output row, float32 biases")


if __name__ == "__main__":  # quick self-check
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=(128, 31)).astype(np.float32), rng.normal(size=128).astype(np.float32)),
             (rng.normal(size=(128, 128)).astype(np.float32), rng.normal(size=128).astype(np.float32)),
             (rng.normal(size=(4, 128)).astype(np.float32), rng.normal(size=4).astype(np.float32))]
    for fmt in ("fp32", "int8", "int4"):
        s = WeightStore.from_float(pairs, fmt)
        err = max(np.abs(a[0] - w).max() / np.abs(w).max() for a, (w, _) in zip(s.float_layers(), pairs))
        print(fmt, s.storage_bytes(), "bytes, worst relative error", round(float(err), 4))
    s = WeightStore.from_float(pairs, "int4")
    print(s.apply_edit({"layer": 0, "target": "code", "op": "add", "rows": "0:2", "cols": [3, 4], "value": 1}))
    for bad in ({"layer": 0, "target": "code", "op": "set", "rows": 0, "cols": 0, "value": 9},
                {"layer": 0, "target": "code", "op": "set", "rows": 0, "cols": 0, "value": 1.5},
                {"layer": 1, "target": "weight", "op": "set", "rows": 0, "cols": 0, "value": 1.0},
                {"layer": 2, "target": "scale", "op": "scale", "rows": "all", "value": -1}):
        try:
            s.apply_edit(bad)
            print("NOT REFUSED", bad)
        except EditError as e:
            print("refused:", e)
