"""Compile Qwen4-35B-A3B cpu-worker/v1 C++ artifacts (decode-1 and prefill-N).

Mirrors the qwen3.5 build chain: import -> verify -> compile -> write_artifact.
The real GGUF is mixed precision (Q4_0 bulk + BF16/F32/Q8_0 small tensors);
quantized matrices use native ftt::quantized::dot kernels, dense tensors use
BF16->F32 matmul.

Usage:
  qwen4_compile.py --phase decode --tokens 1 --out ~/qwen4-work/decode1
  qwen4_compile.py --phase prefill --tokens 512 --out ~/qwen4-work/prefill512
"""
import argparse
import os
import time
from pathlib import Path

from flagmega.importer import GGUFCheckpoint
from flagmega.importer.qwen4.gguf import Qwen4GgufImporter
from flagmega.ir import verify_module
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", default=str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf"))
    ap.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--num-blocks", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("FLAGMEGA_WORKERS", "8")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-logits", action="store_true")
    ap.add_argument("--int8-activations", action="store_true",
                    help="bake -DFTT_CPU_INT8_ACTIVATIONS (dynamic int8 activation quantization)")
    ap.add_argument("--fused-hc-norm", action="store_true",
                    help="emit the single-kernel hc_norm (end-aligned (hc, e) gamma scale, "
                         "wider_parameters opt-in; default off = the norm->mul->cast chain)")
    ap.add_argument("--ple-table-input", action="store_true",
                    help="keep the n-gram PLE table in the GGUF (host-gathered ple_table_rows input), not in rdata")
    ap.add_argument("--rdata-cache", default=None,
                    help="reuse packed readonly weights across compiles (cache dir)")
    args = ap.parse_args()

    if args.int8_activations:
        os.environ["FLAGMEGA_CPU_INT8_ACTIVATIONS"] = "1"

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gguf = Path(args.gguf).expanduser()

    t = time.time()
    imp = Qwen4GgufImporter(GGUFCheckpoint(gguf), execution_phase=args.phase, num_tokens=args.tokens,
                            num_blocks=args.num_blocks, block_size=args.block_size, all_logits=args.all_logits,
                            ple_table_input=args.ple_table_input, fused_hc_norm=args.fused_hc_norm)
    m = imp.import_module()
    verify_module(m)
    print(f"import+verify OK {len(m.functions)} functions in {time.time() - t:.1f}s", flush=True)

    t = time.time()
    opts = dict(target="cpu-aarch64", codegen_backend="cpp", execution_policy="cpu-worker/v1",
                worker_count=args.workers)
    compiled = Compiler(CompileOptions(**opts)).compile(m).module
    print(f"compiled in {time.time() - t:.1f}s", flush=True)

    t = time.time()
    art = write_artifact(compiled, out / "artifact", target="cpu-aarch64", checkpoint=GGUFCheckpoint(gguf),
                         emit_executable=True, codegen_backend="cpp",
                         rdata_cache_dir=Path(args.rdata_cache).expanduser() if args.rdata_cache else None)
    print(f"artifact in {time.time() - t:.1f}s: {art}", flush=True)
    print("COMPILE DONE", flush=True)


if __name__ == "__main__":
    main()