"""One command from the Qwen3.5-35B-A3B Q4_0 GGUF to a FlagMega build the ggml-flagos cpu-aarch64 provider loads
(llama.cpp is the process and owns the weights, the KV cache and the GDN state):

    python build_ggml.py --out OUT [--context 4096] [--prefill-sizes 512,128,32,8] [--all-logits]
    python build_ggml.py --model qwen4 --out OUT [--context 4096]   # qwen4exp (HC+PLE), qwen4_compile.py backend

1. OUT/decode and OUT/prefill<N>: FlagMega CPU artifacts (cpu-worker/v1, int8 activations) with llama.cpp's KV
   layout, one block of --context cells (prefill_probe.py compile). The prefill artifacts' rdata.bin is the decode
   artifact's (same image SHA-256): they are hard-linked to it, one copy on disk.
2. OUT/share.map: where llama.cpp's GGUF tensors live in that image (flagmega.serving.shared_weights map).
3. OUT/ggml-cpu.manifest: the programs, their arguments and roles (flagmega.export.ggml_cpu).

Run llama.cpp with FLAGOS_CPU_AARCH64_FM_MANIFEST=OUT/ggml-cpu.manifest FLAGOS_CPU_AARCH64_SHARE_MAP=OUT/share.map,
-c <= --context, -fa on, -ctk bf16 -ctv bf16, -np 1 (see the provider's README). --all-logits: every prefill row's
logits (llama-perplexity).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GGUF = Path(os.environ.get("FLAGMEGA_GGUF", Path.home() / "models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf"))


def compile_program(out: Path, tokens: int, context: int, all_logits: bool, model: str = "qwen35"):
    work = out / ".work"
    name = "decode" if tokens == 1 else f"prefill{tokens}"
    started = time.time()
    if model == "qwen4":
        # Qwen4 (qwen4exp) compiles through qwen4_compile.py: Qwen4GgufImporter, verify_module,
        # int8 activations and a shared rdata cache so the 29.5 GiB image is packed once.
        cmd = [sys.executable, str(HERE / "qwen4_compile.py"), "--gguf", str(GGUF),
               "--phase", "decode" if tokens == 1 else "prefill", "--tokens", str(tokens),
               "--num-blocks", "1", "--block-size", str(context), "--int8-activations",
               "--rdata-cache", str(work / "rdata-cache"), "--out", str(work / name)]
        if all_logits and tokens > 1:
            cmd.append("--all-logits")
        proc = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True)
        if proc.returncode != 0 or "COMPILE DONE" not in proc.stdout:
            raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])
        src = work / name
    else:
        env = dict(os.environ, FLAGMEGA_NUM_BLOCKS="1", FLAGMEGA_BLOCK_SIZE=str(context))
        env.pop("PROBE_ALL_LOGITS", None)
        if tokens > 1:
            env["PROBE_ONLY_PREFILL"] = "1"
            env.pop("PROBE_ONLY_DECODE", None)
            if all_logits:
                env["PROBE_ALL_LOGITS"] = "1"
        else:
            env["PROBE_ONLY_DECODE"] = "1"
            env.pop("PROBE_ONLY_PREFILL", None)
        # prefill_probe compiles decode and prefill-N into <work>/full/{decode,prefill<N>}; one at a time here
        proc = subprocess.run([sys.executable, str(HERE / "prefill_probe.py"), "compile", str(work), "--layer", "-1",
                               "--tokens", str(max(tokens, 2))], env=env, capture_output=True, text=True)
        if proc.returncode != 0 or "FAILED" in proc.stdout:
            raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])
        src = work / "full" / name
    dst = out / name
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first")
    src.rename(dst)
    print(f"   {name}: {time.time() - started:.0f} s", flush=True)
    return dst


def link_rdata(decode: Path, prefill: Path):
    a = json.loads((decode / "artifact/assets/rdata.index.json").read_text())
    b = json.loads((prefill / "artifact/assets/rdata.index.json").read_text())
    if a["sha256"] != b["sha256"] or a["nbytes"] != b["nbytes"]:
        raise SystemExit(f"{prefill}: its rdata image differs from {decode}'s")
    target = prefill / "artifact/assets/rdata.bin"
    target.unlink()
    os.link(decode / "artifact/assets/rdata.bin", target)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context", type=int, default=4096, help="KV cells (a multiple of 256)")
    ap.add_argument("--prefill-sizes", default="512,128,32,8", help="tokens per prefill call, largest first")
    ap.add_argument("--all-logits", action="store_true")
    ap.add_argument("--skip-compile", action="store_true", help="steps 2-3 on an existing OUT")
    ap.add_argument("--model", choices=("qwen35", "qwen4"), default="qwen35",
                    help="qwen35: Qwen3.5 MoE hybrid (prefill_probe.py); qwen4: qwen4exp HC+PLE (qwen4_compile.py)")
    ap.add_argument("--gguf", type=Path, default=None, help="checkpoint GGUF (default: the model's Q4_0 GGUF)")
    args = ap.parse_args()
    global GGUF
    if args.gguf is not None:
        GGUF = args.gguf.expanduser()
    elif args.model == "qwen4" and "FLAGMEGA_GGUF" not in os.environ:
        GGUF = Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf"
    if args.context % 256:
        raise SystemExit("--context must be a multiple of 256")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sizes = [int(n) for n in args.prefill_sizes.split(",") if n]
    programs = [out / "decode"] + [out / f"prefill{n}" for n in sizes]
    if not args.skip_compile:
        print(f"== 1. FlagMega artifacts (llama.cpp KV layout, {args.model})", flush=True)
        compile_program(out, 1, args.context, False, model=args.model)
        for n in sizes:
            compile_program(out, n, args.context, args.all_logits, model=args.model)
            link_rdata(out / "decode", out / f"prefill{n}")
    print("== 2. share map", flush=True)
    from flagmega.serving.shared_weights import build_share_map, write_share_map
    write_share_map(build_share_map(programs[0] / "artifact", GGUF), out / "share.map")
    print("== 3. manifest", flush=True)
    from flagmega.export.ggml_cpu import export
    lines = export(programs, out / "share.map", out / "ggml-cpu.manifest")
    print("\n".join(line for line in lines if not line.startswith("arg ")))
    print("BUILD_GGML_DONE", flush=True)


if __name__ == "__main__":
    main()
