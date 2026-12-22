"""Decode-step probe for the Qwen4-35B-A3B cpu-worker/v1 C++ artifact.

Binds input_ids / ple_rows / gdn_state / paged_state / ple_state, runs one
decode step per token, and optionally compares logits against the numpy
oracle in qwen4_ref.py.  ple_rows is the host-computed n-gram hash that the
GGUF graph expects as an explicit input (the device does not hash tokens).
An artifact compiled with --ple-table-input also takes ple_table_rows: the
host gathers the hashed rows from the GGUF table (PleTable) and ple_rows
becomes each row's index into that input (see feed_ple).

Usage:
  qwen4_probe.py --artifact ~/qwen4-work/decode1/artifact --tokens 1,2,3 [--ref]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flagmega.runtime import load
from flagmega.runtime.entries.tensor_abi import _allocate_tensor


class PleRows:
    """Host-side n-gram hash replicating qwen4_ref.Qwen4Ref.ple_rows."""

    def __init__(self, gguf_path):
        import gguf
        reader = gguf.GGUFReader(str(gguf_path))
        meta = {}
        for field in reader.fields.values():
            name = field.name
            if name.startswith("qwen4exp.") or name.startswith("qwen4."):
                key = name.split(".", 1)[1]
                try:
                    meta[key] = field.contents()
                except Exception:
                    parts = field.parts
                    data = field.data
                    if len(data) == 1:
                        meta[key] = parts[data[0]].tolist() if hasattr(parts[data[0]], "tolist") else parts[data[0]]
                    else:
                        meta[key] = [parts[i].tolist() if hasattr(parts[i], "tolist") else parts[i] for i in data]
        self.ngram = int(meta["ple.ngram_size"])
        self.per_gram = int(meta["ple.heads_per_ngram"])
        self.heads = (self.ngram - 1) * self.per_gram
        self.mult = [int(x) for x in meta["ple.layer_multipliers"]]
        self.off = [int(x) for x in meta["ple.head_offsets"]]
        self.vocab = [int(x) for x in meta["ple.head_vocab_sizes"]]
        self.eos = int(meta["ple.eos_token_id"])
        self.tokens = []

    def rows(self, token):
        self.tokens.append(int(token))
        ctx = [self.tokens[-1]]
        cut = False
        for s in range(1, self.ngram):
            t = self.tokens[-1 - s] if len(self.tokens) > s and not cut else None
            cut = cut or t is None or t == self.eos
            ctx.append(self.eos if cut else t)
        out = []
        mask = (1 << 64) - 1
        for n in range(2, self.ngram + 1):
            mixed = (ctx[0] * self.mult[0]) & mask
            for j in range(1, n):
                mixed ^= (ctx[j] * self.mult[j]) & mask
            for g in range(self.per_gram):
                h = (n - 2) * self.per_gram + g
                out.append(mixed % self.vocab[h] + self.off[h])
        return out


class PleTable:
    """The GGUF n-gram table read in place (a read-only file mapping, demand paged)."""

    TENSOR = "per_layer_token_embd.weight"

    def __init__(self, gguf_path):
        import gguf
        reader = gguf.GGUFReader(str(gguf_path))
        tensor = next(t for t in reader.tensors if t.name == self.TENSOR)
        rows = int(tensor.shape[-1]) if len(tensor.shape) > 1 else 1
        self.data = np.memmap(str(gguf_path), dtype=np.uint8, mode="r", offset=int(tensor.data_offset),
                              shape=(int(tensor.n_bytes),))
        self.row_bytes = int(tensor.n_bytes) // rows
        self.table = self.data.reshape(rows, self.row_bytes)

    def gather(self, rows):
        return np.ascontiguousarray(self.table[np.asarray(rows, dtype=np.int64)])


def feed_ple(bindings, rows, table=None):
    """Write one call's hashed PLE rows (tokens x heads, row-major) into the bindings."""
    target = bindings["ple_rows"]
    if "ple_table_rows" in bindings:
        if table is None:
            raise ValueError("artifact takes ple_table_rows: pass the GGUF PleTable")
        gathered = torch.from_numpy(table.gather(rows))
        bindings["ple_table_rows"].copy_(gathered.reshape(bindings["ple_table_rows"].shape))
        target.copy_(torch.arange(target.numel(), dtype=target.dtype).reshape(target.shape))
    else:
        target.copy_(torch.tensor(rows, dtype=target.dtype).reshape(target.shape))


def make_bindings(runtime):
    module = runtime.ir_module
    entry = module.function_map[module.entry]
    bindings = {}
    for value in entry.parameters:
        node = module.node_map[value]
        formal = str(node.attrs.get("formal", value))
        if hasattr(node.type, "fields"):
            for field_name, field_type in node.type.fields:
                bindings[f"{formal}.{field_name}"] = _allocate_tensor(torch, field_type, "cpu", zero=True)
        else:
            bindings[formal] = _allocate_tensor(torch, node.type, "cpu", zero=True)
    for value in entry.outputs:
        node = module.node_map[value]
        if hasattr(node.type, "tensor"):
            bindings[str(node.attrs.get("formal", value))] = _allocate_tensor(torch, node.type.tensor, "cpu", zero=True)
    return bindings


def reset(bindings):
    for key, tensor in bindings.items():
        if key.startswith(("paged_state.", "gdn_state.", "ple_state.")):
            tensor.zero_()
    table = bindings["paged_state.block_table"]
    table.copy_(torch.arange(table.numel(), dtype=table.dtype).reshape(table.shape))


def load_runtime(path):
    runtime = load(path, device="cpu")
    for name in ("workspace", "block_local_data"):
        if name in runtime._pool_values:
            runtime._pool_values[name].fill_(0)
    bindings = make_bindings(runtime)
    reset(bindings)
    return runtime, bindings


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(Path.home() / "qwen4-work/decode1/artifact"))
    ap.add_argument("--gguf", default=str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf"))
    ap.add_argument("--tokens", default="1,2,3")
    ap.add_argument("--ref", action="store_true", help="compare against qwen4_ref.py numpy oracle")
    ap.add_argument("--profile", action="store_true", help="dump per-site kernel timing (FTT_CPU_SITE_PROFILE)")
    ap.add_argument("--json")
    args = ap.parse_args()

    if args.profile:
        os.environ["FTT_CPU_SITE_PROFILE"] = "1"
    tokens = [int(t) for t in args.tokens.split(",")]
    hasher = PleRows(args.gguf)
    runtime, bindings = load_runtime(Path(args.artifact))
    table = PleTable(args.gguf) if "ple_table_rows" in bindings else None
    print("bindings:", json.dumps({k: f"{tuple(v.shape)}:{v.dtype}" for k, v in bindings.items()}), flush=True)

    ref = None
    if args.ref:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from qwen4_ref import Qwen4Ref
        ref = Qwen4Ref(args.gguf)

    bindings["paged_state.query_start_loc"][0] = 0
    bindings["paged_state.query_start_loc"][1] = 1
    runtime._prepare_bound(bindings)

    report = []
    for pos, token in enumerate(tokens):
        rows = hasher.rows(token)
        bindings["input_ids"].fill_(token)
        feed_ple(bindings, rows, table)
        bindings["paged_state.seq_lens"].fill_(pos)
        bindings["paged_state.slot_mapping"].fill_(max(pos - 1, 0))
        started = time.time()
        runtime._launch_bound(bindings)
        elapsed = time.time() - started
        logits = bindings["logits"].float().flatten()
        finite = bool(torch.isfinite(logits).all())
        entry = {"pos": pos, "token": token, "seconds": round(elapsed, 3), "finite": finite,
                 "argmax": int(logits.argmax()), "ple_rows": rows}
        if ref is not None:
            ref_logits = torch.from_numpy(ref.step(token).astype(np.float32)).flatten()
            entry["logits_rel"] = rel(logits, ref_logits)
            entry["ref_argmax"] = int(ref_logits.argmax())
            top = torch.topk(logits, 5).indices.tolist()
            entry["top5"] = top
            entry["ref_top5"] = torch.topk(ref_logits, 5).indices.tolist()
        report.append(entry)
        print(json.dumps(entry), flush=True)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if args.profile:
        import ctypes
        so = next(Path(args.artifact).glob("*.so"))
        lib = ctypes.CDLL(str(so))
        lib.flagmega_cpu_site_profile_dump()
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()