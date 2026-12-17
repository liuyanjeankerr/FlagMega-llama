# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export FlagMega CPU (cpu-worker/v1 C++ package) programs for the ggml-flagos cpu-aarch64 provider.

    python -m flagmega.export.ggml_cpu --program DECODE_DIR [--program PREFILL_DIR ...] --share-map MAP --out MANIFEST

llama.cpp is the process: it builds the graphs and allocates every buffer. The provider runs each graph of the whole
model as these programs (a one-token graph as the decode program, a batch as a plan of prefill chunks and decode
steps) on llama.cpp's own tensors: the weights are placed in the rdata pool the programs read (the share map), the KV
cache and the GDN state are the programs' state arguments. It reads only this manifest, never FlagMega's runtime.

Every program must read the same rdata image (the image SHA-256 of their rdata indexes) and the same sequence state
(identical state arguments), and use llama.cpp's KV layout: one block of `capacity` cells (built with
FLAGMEGA_NUM_BLOCKS=1 FLAGMEGA_BLOCK_SIZE=<context>).

manifest (text, one record per line; the provider refuses records it does not know):
    flagmega-ggml-cpu-manifest 2
    policy <execution policy> <workers>      cpu-worker/v1 and the libraries' worker count
    kv_layout llama
    capacity <cells>                         KV cells of the sequence (llama.cpp's -c must not exceed it)
    rdata <bytes> <image sha256>             the pool every program reads
    share_map <path>                         the share map of that image (FLAGOS_CPU_AARCH64_SHARE_MAP)
    program <id> <rows> <logits rows> <library path> <library sha256>
                                             id 0 is the decode program (rows 1); logits rows: 1 (the call's last
                                             row) or rows (every row, an all_logits build)
    arg <program> <index> <name> <role> <dtype> <lanes> <bytes> <dims...>
                                             flagmega_launch's arguments of the program, in order; role:
                                             input_ids, logits, next_token, gdn.<field>, kv.<field>,
                                             pool.<storage>; dims without the lane axis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MANIFEST_HEADER = "flagmega-ggml-cpu-manifest 2"
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "int32": 4, "int64": 8, "uint8": 1, "bool": 1}
STATE_ROLES = {"qwen3_5_gated_delta_net_state": "gdn", "paged_attention_kv_cache": "kv",
               "qwen4_ple_state": "ple"}
STATE_BUFFERS = {"gdn": "gdn_state", "kv": "paged_state", "ple": "ple_state"}


def tensor_desc(t):
    dtype = t["dtype"]
    if isinstance(dtype, dict):
        elem, lanes = dtype["elem_type"], int(dtype["lanes"][0]) if dtype.get("lanes") else 1
    else:
        elem, lanes = dtype, 1
    dims = []
    for d in t["shape"]:
        if d.get("kind") != "fixed":
            raise SystemExit(f"dynamic dimension {d} is not supported")
        dims.append(int(d["value"]))
    n = 1
    for d in dims:
        n *= d
    return elem, lanes, n * lanes * DTYPE_BYTES[elem], dims


def artifact_dir(path: str | Path) -> Path:
    art = Path(path).resolve()
    return art / "artifact" if (art / "artifact").is_dir() else art


def program_records(art: Path):
    """(library, sha256, execution policy, workers, rdata bytes, image sha256, [(name, role, elem, lanes, bytes, dims)])."""
    meta = json.loads((art / "artifact.json").read_text())
    cg = meta["codegen"]
    rb = cg["runtime_binding"]
    if cg.get("execution_policy") != "cpu-worker/v1":
        raise SystemExit(f"{art}: not a CPU worker artifact ({cg.get('execution_policy')})")
    lib = art / cg["library"]
    digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    if digest != cg["library_sha256"]:
        raise SystemExit(f"{lib}: sha256 {digest} differs from the artifact's {cg['library_sha256']}")
    index = json.loads((art / "assets" / "rdata.index.json").read_text())

    main_fn = next(f for f in meta["abi"]["functions"] if f["name"] == meta["abi"]["entry"])
    types = {}  # buffer name -> (role, tensor type)
    for p in main_fn["parameters"]:
        t = p["type"]
        if t.get("kind") == "ref":
            prefix = STATE_ROLES.get(t["name"])
            if prefix is None:
                raise SystemExit(f"{art}: unknown state type {t['name']}")
            for f in t["fields"]:
                types[f"{STATE_BUFFERS[prefix]}.{f['name']}"] = (f"{prefix}.{f['name']}", f["type"])
        else:
            types[p["name"]] = (p["name"], t)
    for o in main_fn["outputs"]:
        t = o["type"]
        if t.get("kind") == "distributed":
            types[o["node"]] = (o["node"], t["tensor"])
    pools = {p["name"]: p for p in rb["pools"]}
    by_arg = {a["name"]: a["buffer"] for a in rb["arguments"]} if isinstance(rb["arguments"], list) else {}
    for v in rb["values"]:
        by_arg.setdefault(v["runtime_argument"], v["buffer"])
    args = []
    for name in rb["signature"]:
        if name in pools:
            n = int(pools[name]["nbytes"])
            args.append((name, f"pool.{pools[name]['storage']}", "uint8", 1, n, [n]))
            continue
        buf = by_arg.get(name, name)
        if buf not in types:
            raise SystemExit(f"{art}: argument {name} (buffer {buf}) has no type in the abi")
        role, t = types[buf]
        args.append((name, role, *tensor_desc(t)))
    return (lib, digest, cg["execution_policy"], int(cg["worker_count"]), int(pools["rdata"]["nbytes"]),
            str(index["sha256"]), args)


def export(programs: list[str | Path], share_map: str | Path, out: str | Path) -> list[str]:
    records = [program_records(artifact_dir(p)) for p in programs]
    if not records:
        raise SystemExit("no program")
    _, _, policy, workers, rdata_bytes, image, _ = records[0]
    states = None
    capacity = None
    lines = [MANIFEST_HEADER]
    body = []
    for pid, (lib, digest, pol, wk, rb, img, args) in enumerate(records):
        if (pol, wk, rb, img) != (policy, workers, rdata_bytes, image):
            raise SystemExit(f"{programs[pid]}: another policy, worker count or rdata image than {programs[0]} "
                             f"({pol}/{wk}/{rb}/{img[:12]} vs {policy}/{workers}/{rdata_bytes}/{image[:12]})")
        roles = {a[1]: a for a in args}
        ids, logits = roles.get("input_ids"), roles.get("logits")
        kv, table = roles.get("kv.kv_caches"), roles.get("kv.block_table")
        if ids is None or logits is None or kv is None or table is None:
            raise SystemExit(f"{programs[pid]}: not a Qwen3.5 hybrid program (input_ids, logits, kv.*)")
        rows = ids[5][-1] if ids[5] else 1
        vocab = logits[5][-1]
        logits_rows = (logits[4] // DTYPE_BYTES[logits[2]]) // vocab
        if pid == 0 and rows != 1:
            raise SystemExit(f"{programs[0]}: the first program must be the decode program (1 row, got {rows})")
        if logits_rows not in (1, rows):
            raise SystemExit(f"{programs[pid]}: {logits_rows} logits rows for {rows} tokens")
        blocks, cells = kv[5][0], kv[5][3]
        if blocks != 1 or table[5][-1] != 1:
            raise SystemExit(f"{programs[pid]}: KV cache of {blocks} blocks; llama.cpp's layout is one block of the "
                             "context (build with FLAGMEGA_NUM_BLOCKS=1 FLAGMEGA_BLOCK_SIZE=<context>)")
        capacity = cells if capacity is None else capacity
        state = sorted((a[1], a[2], a[3], a[4], tuple(a[5])) for a in args if a[1].startswith(("gdn.", "kv.kv_caches", "ple.")))
        states = state if states is None else states
        if state != states or cells != capacity:
            raise SystemExit(f"{programs[pid]}: its sequence state differs from {programs[0]}'s")
        body.append(f"program {pid} {rows} {logits_rows} {lib} {digest}")
        for i, (name, role, elem, lanes, nbytes, dims) in enumerate(args):
            body.append(f"arg {pid} {i} {name} {role} {elem} {lanes} {nbytes} {' '.join(map(str, dims))}")
    lines += [f"policy {policy} {workers}", "kv_layout llama", f"capacity {capacity}",
              f"rdata {rdata_bytes} {image}", f"share_map {Path(share_map).resolve()}"] + body
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--program", action="append", required=True, help="artifact directory; the decode program first")
    ap.add_argument("--share-map", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    lines = export(args.program, args.share_map, args.out)
    print("\n".join(line for line in lines if not line.startswith("arg ")))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
