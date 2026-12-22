"""Phase-0 probe of FlagMega CPU prefill for the Qwen3.5 MoE GGUF model.

    prefill_probe.py import  <out> --layer L --tokens N     import decode-1 and prefill-N, print op summaries
    prefill_probe.py compile <out> --layer L --tokens N     compile both for cpu-aarch64 (C++, cpu-worker/v1)
    prefill_probe.py run     <out> --layer L --tokens N     decode N tokens one by one vs one prefill-N call
    prefill_probe.py inventory <out> --layer L --tokens N   every kernel call the CPU renderer refuses (not only the first)
    prefill_probe.py fullrun <out> --tokens N --decode-artifact D
                              whole model, one runtime at a time (two 19 GB pools do not fit): N decode steps of D,
                              then prefill-N chunks; logits and states compared, prefill timed

One layer (L) plus the embedding and LM head: the prefill program must leave the same sequence state and give the
same last-token logits as N decode steps over the same tokens. Errors at compile time name the kernel families the
CPU target lacks for N-row calls.
"""
import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import torch

GGUF = Path(os.environ.get("FLAGMEGA_GGUF", Path.home() / "models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf"))


def import_phase(layer, phase, tokens):
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.core.model import apply_numerical_profile
    from flagmega.importer.models.qwen3_5.gguf import Qwen35MoeGgufImporter
    extra = {"all_logits": True} if phase == "prefill" and os.environ.get("PROBE_ALL_LOGITS") == "1" else {}
    # KV capacity: FLAGMEGA_NUM_BLOCKS pages of FLAGMEGA_BLOCK_SIZE tokens (default 16 x 256 = 4096 tokens).
    # FLAGMEGA_NUM_BLOCKS=1 FLAGMEGA_BLOCK_SIZE=<context> is llama.cpp's KV layout (the ggml-flagos provider's).
    extra["num_blocks"] = int(os.environ.get("FLAGMEGA_NUM_BLOCKS", "16"))
    extra["block_size"] = int(os.environ.get("FLAGMEGA_BLOCK_SIZE", "256"))
    importer = Qwen35MoeGgufImporter(GGUFCheckpoint(GGUF), layer=None if layer < 0 else layer, execution_phase=phase,
                                     num_tokens=tokens, **extra)
    return apply_numerical_profile(importer.import_module(), "nncase"), importer


def op_summary(module):
    ops = Counter(node.op for node in module.node_map.values())
    return dict(sorted(ops.items()))


def compile_phase(module, out):
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.options import CompileOptions
    options = dict(target="cpu-aarch64", codegen_backend="cpp", execution_policy="cpu-worker/v1",
                   worker_count=int(os.environ.get("FLAGMEGA_WORKERS", "8")))
    started = time.time()
    compiled = Compiler(CompileOptions(**options)).compile(module).module
    print(f"  compiled in {time.time() - started:.1f}s", flush=True)
    started = time.time()
    artifact = write_artifact(compiled, out / "artifact", target="cpu-aarch64", checkpoint=GGUFCheckpoint(GGUF),
                              emit_executable=True, codegen_backend="cpp")
    print(f"  artifact in {time.time() - started:.1f}s: {artifact}", flush=True)


def inventory(out, layer, tokens):
    """Compile prefill-N with every kernel-call encoder wrapped: failures are recorded, rendering goes on."""
    from flagmega.codegen.triton import kernel_call_renderers as kcr
    failures = []

    def wrap(family, encoder):
        def wrapped(raw, *a, **k):
            try:
                return encoder(raw, *a, **k)
            except Exception as error:
                failures.append((family, str(raw.get("call", "")), f"{type(error).__name__}: {error}"))
                return {}
        return wrapped

    for family, encoder in list(kcr._FAMILY_ENCODERS.items()):
        kcr._FAMILY_ENCODERS[family] = wrap(family, encoder)
    module, _ = import_phase(layer, "prefill", tokens)
    try:
        compile_phase(module, out / f"inventory{tokens}")
    except Exception as error:
        print(f"  (render stopped after the encoders: {type(error).__name__}: {str(error)[:200]})", flush=True)
    seen = Counter((f, e) for f, _, e in failures)
    calls = {}
    for f, c, e in failures:
        calls.setdefault((f, e), []).append(c)
    print(f"== layer {layer}, prefill {tokens}: {len(failures)} refused calls, {len(seen)} distinct", flush=True)
    for (f, e), n in sorted(seen.items()):
        print(f"  [{f}] x{n}: {e[:220]}  e.g. {calls[(f, e)][0]}", flush=True)
    return 0


def fullrun(out, tokens, decode_dir, chunks):
    import gc
    total = tokens * chunks
    ids = [int(t) for t in torch.randint(100, 150000, (total,), generator=torch.Generator().manual_seed(11))]
    keys = ("gdn_state.convolution", "gdn_state.recurrent", "paged_state.kv_caches")

    os.environ["FLAGMEGA_RDATA_ANON_THP"] = "1"
    rt, b = load_runtime(decode_dir)
    b["paged_state.query_start_loc"][0], b["paged_state.query_start_loc"][1] = 0, 1
    b["input_ids"].fill_(ids[0])
    rt._prepare_bound(b)
    started = time.time()
    for pos, token in enumerate(ids):
        b["input_ids"].fill_(token)
        b["paged_state.seq_lens"].fill_(pos)
        b["paged_state.slot_mapping"].fill_(max(pos - 1, 0))
        rt._launch_bound(b)
    decode_s = time.time() - started
    reference = {k: b[k].clone() for k in keys + ("logits",)}
    del rt, b
    gc.collect()

    rt, b = load_runtime(out / f"prefill{tokens}")
    qsl = b["paged_state.query_start_loc"]
    slots = b["paged_state.slot_mapping"]
    seconds = []
    for c in range(chunks):
        base = c * tokens
        b["input_ids"].copy_(torch.tensor(ids[base:base + tokens], dtype=b["input_ids"].dtype).reshape(b["input_ids"].shape))
        qsl[0], qsl[-1] = 0, tokens
        b["paged_state.seq_lens"].fill_(base)
        slots.copy_((torch.arange(slots.numel()) + base).to(slots.dtype).reshape(slots.shape))
        if c == 0:
            rt._prepare_bound(b)
        started = time.time()
        rt._launch_bound(b)
        seconds.append(time.time() - started)

    def rel(a, r):
        return float((a.float() - r.float()).norm() / r.float().norm().clamp_min(1e-30))

    used = (total + 255) // 256  # KV blocks the sequence uses; the rest stays zero on both sides
    report = {"tokens": total, "chunk": tokens, "chunks": chunks, "decode_seconds": round(decode_s, 2),
              "decode_tok_s": round(total / decode_s, 2), "prefill_seconds": [round(x, 3) for x in seconds],
              "prefill_tok_s": round(total / sum(seconds), 2),
              "logits_rel": rel(b["logits"], reference["logits"]),
              "argmax": [int(b["logits"].argmax()), int(reference["logits"].argmax())],
              "conv_rel": rel(b[keys[0]], reference[keys[0]]), "recurrent_rel": rel(b[keys[1]], reference[keys[1]]),
              "kv_rel": rel(b[keys[2]][:used], reference[keys[2]][:used]),
              "seq_lens": int(b["paged_state.seq_lens"][0]),
              # per state layer (GDN layers in order; KV per attention layer, dim 1 of the paged storage)
              "recurrent_rel_by_layer": [round(rel(b[keys[1]][i], reference[keys[1]][i]), 4)
                                         for i in range(b[keys[1]].shape[0])],
              "conv_rel_by_layer": [round(rel(b[keys[0]][i], reference[keys[0]][i]), 4)
                                    for i in range(b[keys[0]].shape[0])],
              "kv_rel_by_layer": [round(rel(b[keys[2]][:used, i], reference[keys[2]][:used, i]), 4)
                                  for i in range(b[keys[2]].shape[1])]}
    print(json.dumps(report, indent=1), flush=True)
    (out / f"fullrun_n{tokens}x{chunks}.json").write_text(json.dumps(report, indent=1))
    return 0


def profile(out, tokens, chunks):
    """Per-site time of prefill-N calls (FTT_CPU_SITE_PROFILE=1 must be set before the library loads)."""
    import ctypes
    os.environ["FLAGMEGA_RDATA_ANON_THP"] = "1"
    rt, b = load_runtime(out / f"prefill{tokens}")
    ids = torch.randint(100, 150000, (tokens * chunks,), generator=torch.Generator().manual_seed(11)).tolist()
    qsl, slots = b["paged_state.query_start_loc"], b["paged_state.slot_mapping"]
    for c in range(chunks):
        base = c * tokens
        b["input_ids"].copy_(torch.tensor(ids[base:base + tokens], dtype=b["input_ids"].dtype).reshape(b["input_ids"].shape))
        qsl[0], qsl[-1] = 0, tokens
        b["paged_state.seq_lens"].fill_(base)
        slots.copy_((torch.arange(slots.numel()) + base).to(slots.dtype).reshape(slots.shape))
        if c == 0:
            rt._prepare_bound(b)
        started = time.time()
        rt._launch_bound(b)
        print(f"chunk {c}: {time.time() - started:.3f}s", flush=True)
    lib = ctypes.CDLL(str(next((out / f"prefill{tokens}" / "artifact").glob("*.so"))))
    lib.flagmega_cpu_site_profile_dump()
    return 0


def make_bindings(runtime):
    from flagmega.runtime.entries.tensor_abi import _allocate_tensor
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
        if key.startswith(("paged_state.", "gdn_state.")):
            tensor.zero_()
    table = bindings["paged_state.block_table"]
    table.copy_(torch.arange(table.numel(), dtype=table.dtype).reshape(table.shape))


def load_runtime(path):
    from flagmega.runtime import load
    runtime = load(path / "artifact", device="cpu")
    for name in ("workspace", "block_local_data"):
        if name in runtime._pool_values:
            runtime._pool_values[name].fill_(0)
    bindings = make_bindings(runtime)
    reset(bindings)
    return runtime, bindings


def run(out, tokens, layer):
    ids = [int(t) for t in torch.randint(100, 150000, (tokens,), generator=torch.Generator().manual_seed(7))]
    dec_rt, dec = load_runtime(out / "decode")
    pre_rt, pre = load_runtime(out / f"prefill{tokens}")
    shapes = {k: (tuple(v.shape), str(v.dtype)) for k, v in pre.items()}
    print("prefill bindings:", json.dumps({k: str(v) for k, v in shapes.items()}), flush=True)

    # decode: seq_lens = tokens cached before the call, the kernel writes slot seq_lens and advances it
    started = time.time()
    dec["paged_state.query_start_loc"][0], dec["paged_state.query_start_loc"][1] = 0, 1
    dec["input_ids"].fill_(ids[0])
    dec_rt._prepare_bound(dec)
    for pos, token in enumerate(ids):
        dec["input_ids"].fill_(token)
        dec["paged_state.seq_lens"].fill_(pos)
        dec["paged_state.slot_mapping"].fill_(max(pos - 1, 0))
        dec_rt._launch_bound(dec)
    decode_s = time.time() - started

    # prefill: one call over the N tokens from an empty sequence
    pre["input_ids"].copy_(torch.tensor(ids, dtype=pre["input_ids"].dtype).reshape(pre["input_ids"].shape))
    qsl = pre["paged_state.query_start_loc"]
    qsl[0], qsl[-1] = 0, tokens
    pre["paged_state.seq_lens"].fill_(0)
    pre["paged_state.slot_mapping"].copy_(torch.arange(pre["paged_state.slot_mapping"].numel()).to(
        pre["paged_state.slot_mapping"].dtype).reshape(pre["paged_state.slot_mapping"].shape))
    pre_rt._prepare_bound(pre)
    started = time.time()
    pre_rt._launch_bound(pre)
    prefill_s = time.time() - started

    def rel(a, b):
        a, b = a.float(), b.float()
        return float((a - b).norm() / b.norm().clamp_min(1e-30))

    report = {"layer": layer, "tokens": tokens, "decode_seconds": round(decode_s, 3),
              "prefill_seconds": round(prefill_s, 3)}
    report["logits_rel"] = rel(pre["logits"], dec["logits"])
    report["argmax"] = [int(pre["logits"].argmax()), int(dec["logits"].argmax())]
    for key in ("gdn_state.convolution", "gdn_state.recurrent", "paged_state.kv_caches"):
        report[key + "_rel"] = rel(pre[key], dec[key]) if dec[key].abs().sum() > 0 else None
    report["seq_lens"] = [int(pre["paged_state.seq_lens"][0]), int(dec["paged_state.seq_lens"][0])]
    print(json.dumps(report, indent=1), flush=True)
    (out / f"run_l{layer}_n{tokens}.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("import", "compile", "run", "inventory", "fullrun", "profile"))
    ap.add_argument("--decode-artifact", default=str(Path.home() / "q4_0-real/w35b-a3b-dyn"))
    ap.add_argument("--chunks", type=int, default=1, help="fullrun: prefill chunks of N tokens in a row")
    ap.add_argument("out")
    ap.add_argument("--layer", type=int, default=0, help="one layer; -1: the whole model")
    ap.add_argument("--tokens", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out) / (f"layer{args.layer}" if args.layer >= 0 else "full")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "run":
        run(out, args.tokens, args.layer)
        return 0
    if args.stage == "inventory":
        return inventory(out, args.layer, args.tokens)
    if args.stage == "profile":
        return profile(out, args.tokens, args.chunks)
    if args.stage == "fullrun":
        return fullrun(out, args.tokens, Path(args.decode_artifact), args.chunks)
    status = 0
    phases = (("decode", 1, "decode"), ("prefill", args.tokens, f"prefill{args.tokens}"))
    if os.environ.get("PROBE_ONLY_PREFILL") == "1":
        phases = phases[1:]
    elif os.environ.get("PROBE_ONLY_DECODE") == "1":
        phases = phases[:1]
    for phase, n, name in phases:
        print(f"== {name} (layer {args.layer})", flush=True)
        try:
            started = time.time()
            module, importer = import_phase(args.layer, phase, n)
            print(f"  imported in {time.time() - started:.1f}s; ops {json.dumps(op_summary(module))}", flush=True)
            if args.stage == "compile":
                compile_phase(module, out / name)
        except Exception as error:  # report every failing phase, keep going
            status = 1
            print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc(limit=6)
    return status


if __name__ == "__main__":
    sys.exit(main())
