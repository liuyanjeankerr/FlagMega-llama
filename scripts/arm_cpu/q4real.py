"""Real Qwen3-1.7B Q4_0 GGUF: import -> cpu-aarch64 artifact -> runtime vs Torch reference.

build:  q4real.py build <artifact-dir>
run:    q4real.py run <artifact-dir> [steps]   (prompt: "The capital of France is")

MoE models (Qwen3.5-35B-A3B GGUF) run a generation-quality pass only: the
runtime decodes greedily for `steps` tokens and the script records text and
per-token wall time. No Torch reference — the quantized checkpoint is the only
ground truth on this board (a dequantized reference does not fit in memory).

Environment overrides:
  FLAGMEGA_GGUF    checkpoint path (default: Qwen3-1.7B-Q4_0.gguf)
  FLAGMEGA_HF      tokenizer directory (default: models/qwen3-1.7b)
  FLAGMEGA_PROMPT  prompt text (default: "The capital of France is")
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import gguf
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.evaluator import TorchEvaluator, create_paged_attention_state
from flagmega.importer import GGUFCheckpoint, import_model
from flagmega.options import CompileOptions
from flagmega.runtime import load

GGUF = Path(os.environ.get("FLAGMEGA_GGUF",
                           Path.home() / "models/qwen3-1.7b-gguf/Qwen3-1.7B-Q4_0.gguf"))
HF = Path(os.environ.get("FLAGMEGA_HF", Path.home() / "models/qwen3-1.7b"))
PROMPT = os.environ.get("FLAGMEGA_PROMPT", "The capital of France is")


class PackedResolver:
    """UINT8 bytes for native tensors, loaded tensors otherwise."""

    def __init__(self, checkpoint):
        self.checkpoint, self.cache, self.stats = checkpoint, {}, {}

    def resolve(self, node):
        key = str(node.attrs["key"])
        if key not in self.cache:
            if self.checkpoint.quantization_of(key) is None:
                self.cache[key] = self.checkpoint.load_tensor(key, device="cpu")
                kind = "dense"
            else:
                span = self.checkpoint.tensor_byte_range(key)
                with self.checkpoint.path.open("rb") as stream:
                    stream.seek(span.offset)
                    raw = np.frombuffer(stream.read(span.nbytes), dtype=np.uint8).copy()
                self.cache[key] = torch.from_numpy(raw).reshape(self.checkpoint.tensor_info(key).physical_shape)
                kind = span.quant_type
            self.stats[kind] = self.stats.get(kind, 0) + 1
        return self.cache[key]


def summary(imported):
    encodings = {}
    for node in imported.nodes:
        if node.op == "math.block_scaled_matmul":
            encodings[node.attrs["weight_encoding"]] = encodings.get(node.attrs["weight_encoding"], 0) + 1
        elif node.op == "nn.matmul_glu":
            name = node.attrs["gate_weight_encoding"]
            encodings[name] = encodings.get(name, 0) + 1
        elif node.op in ("nn.quantized_moe_decode", "nn.quantized_moe_shared_decode",
                         "nn.quantized_moe_packed_shared_decode"):
            name = node.attrs.get("gate_weight_encoding") or node.attrs.get("gate_up_weight_encoding")
            down = node.attrs.get("down_weight_encoding")
            key = f"moe:{name}/{down}" if down != name else f"moe:{name}"
            if node.op == "nn.quantized_moe_packed_shared_decode":
                key = "packed-" + key
            if node.op != "nn.quantized_moe_decode":
                key += f"+shared:{node.attrs['shared_gate_weight_encoding']}/{node.attrs['shared_down_weight_encoding']}"
            encodings[key] = encodings.get(key, 0) + 1
    return {"functions": sorted(imported.function_map), "encodings": encodings,
            "calls": [node.attrs["callee"] for node in imported.nodes if node.op == "builtin.call"]}


def is_moe(checkpoint):
    return checkpoint.config.get("model_type") == "qwen3_5_moe"


def import_graph(checkpoint):
    """import_model, with A/B switches for the MoE importer:
    FLAGMEGA_MOE_FUSED_SHARED=0 keeps the shared expert as separate graph ops,
    FLAGMEGA_MOE_PACKED=0 keeps the three GGUF expert banks (no packed bank)."""
    fused = os.environ.get("FLAGMEGA_MOE_FUSED_SHARED", "1") != "0"
    packed = os.environ.get("FLAGMEGA_MOE_PACKED", "1") != "0"
    if is_moe(checkpoint) and not (fused and packed):
        from flagmega.importer.core.model import apply_numerical_profile
        from flagmega.importer.models.qwen3_5.gguf import Qwen35MoeGgufImporter
        module = Qwen35MoeGgufImporter(checkpoint, fused_shared_expert=fused, packed_experts=packed).import_module()
        return apply_numerical_profile(module, "nncase")
    return import_model(checkpoint)


def run_moe_generation(runtime, tokenizer, ids, steps, out):
    """Drive the raw call-graph ABI of a Qwen3.5-MoE artifact (GDN + paged refs).

    The dual-ref entry has no convenience adapter, so state tensors are
    materialized from the entry signature and the paged-attention control
    tensors follow the same per-step contract the paged adapter enforces:
    seq_lens includes the token being processed, slot_mapping names its slot.
    GDN convolution/recurrent state updates in place inside the kernels.
    """
    from flagmega.runtime.entries.tensor_abi import _allocate_tensor

    module = runtime.ir_module
    entry = module.function_map[module.entry]
    bindings = {}
    logits_tensor = next_token_tensor = None
    for value in entry.parameters:
        node = module.node_map[value]
        formal = str(node.attrs.get("formal", value))
        value_type = node.type
        if hasattr(value_type, "fields"):  # RefType: bind every field once.
            for field_name, field_type in value_type.fields:
                bindings[f"{formal}.{field_name}"] = _allocate_tensor(
                    torch, field_type, "cpu", zero=True)
        else:
            bindings[formal] = _allocate_tensor(torch, value_type, "cpu", zero=True)
    for value in entry.outputs:
        node = module.node_map[value]
        value_type = node.type
        if not hasattr(value_type, "tensor"):
            continue  # Ref outputs share the input state buffers.
        tensor = _allocate_tensor(torch, value_type.tensor, "cpu", zero=True)
        if str(node.attrs.get("formal", value)) == "logits":
            logits_tensor = tensor
        elif str(node.attrs.get("formal", value)) == "next_token":
            next_token_tensor = tensor
    bindings["logits"] = logits_tensor
    bindings["next_token"] = next_token_tensor
    input_ids = bindings["input_ids"]
    seq_lens = bindings["paged_state.seq_lens"]
    slot_mapping = bindings["paged_state.slot_mapping"]
    query_start_loc = bindings["paged_state.query_start_loc"]
    block_table = bindings["paged_state.block_table"]
    # identity page map, as create_paged_attention_state builds it: a zero table aliases every
    # logical page onto physical page 0 once the context passes block_size tokens
    block_table.copy_(torch.arange(block_table.numel(), dtype=block_table.dtype).reshape(block_table.shape))
    query_start_loc[0], query_start_loc[1] = 0, 1

    def launch(token, step):
        # the kernels write the token at slot seq_lens, rope it at that position and advance
        # seq_lens themselves (test_cache_advance.py), so seq_lens is the number of cached tokens
        input_ids.fill_(token)
        seq_lens.fill_(step)
        slot_mapping.fill_(max(step - 1, 0))

    launch(ids[0], 0)
    runtime._prepare_bound(bindings)

    def cpu_seconds():
        with open("/proc/self/stat") as handle:
            fields = handle.read().rsplit(") ", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")

    def thread_cpu():
        result = {}
        for entry in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{entry}/stat") as handle:
                    fields = handle.read().rsplit(") ", 1)[1].split()
                result[entry] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            except OSError:
                pass
        return result

    cpu_start, threads_start = cpu_seconds(), thread_cpu()
    feed, generated, report = list(ids), [], []
    for index in range(len(ids) + steps - 1):
        token = feed[index]
        started = time.time()
        launch(token, index)
        runtime._launch_bound(bindings)
        elapsed = time.time() - started
        actual = int(next_token_tensor.item())
        finite = bool(torch.isfinite(logits_tensor[0]).all())
        report.append({"index": index, "input": token, "next": actual,
                       "argmax": int(logits_tensor[0].argmax()),
                       "top5": tokenizer.convert_ids_to_tokens(logits_tensor[0].topk(5).indices.tolist()),
                       "finite": finite, "runtime_seconds": elapsed})
        print(f"{index:3d} in={token} next={actual} {elapsed:.2f}s "
              f"{'OK' if finite else 'NONFINITE'} "
              f"{tokenizer.convert_ids_to_tokens(logits_tensor[0].topk(3).indices.tolist())}", flush=True)
        if index >= len(ids) - 1:
            generated.append(actual)
            feed.append(actual)
    decoded = tokenizer.decode(generated)
    seconds = [step["runtime_seconds"] for step in report[len(ids) - 1:]]
    decode_seconds = seconds[1:] if len(seconds) > 1 else seconds
    tokens_per_second = round(1.0 / (sum(decode_seconds) / max(len(decode_seconds), 1)), 2) if decode_seconds else None
    print("generated:", repr(decoded), flush=True)
    decode_cpu = cpu_seconds() - cpu_start
    thread_delta = thread_cpu()
    print(f"decode wall {sum(decode_seconds):.2f}s cpu {decode_cpu:.2f}s "
          f"cores_active {decode_cpu / max(sum(decode_seconds), 1e-9):.2f}", flush=True)
    per_thread = sorted((round(value - threads_start.get(key, 0.0), 2), key)
                        for key, value in thread_delta.items())
    print("thread cpu seconds:", [pair for pair in per_thread if pair[0] > 0], flush=True)
    library = getattr(runtime, "_cpp_library", None)
    if callable(library):
        handle = library()._library
        if hasattr(handle, "flagmega_cpu_site_profile_dump"):
            handle.flagmega_cpu_site_profile_dump()
    print(f"decode seconds per token: {[round(s, 3) for s in decode_seconds]}", flush=True)
    print(f"decode tokens/second: {tokens_per_second}", flush=True)
    (out / "run.json").write_text(json.dumps({"prompt": PROMPT, "prompt_ids": ids,
                                              "generated_ids": generated, "text": decoded,
                                              "tokens_per_second": tokens_per_second,
                                              "steps": report}, indent=1))


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    checkpoint = GGUFCheckpoint(GGUF)
    moe = is_moe(checkpoint)
    print("checkpoint", GGUF, "model_type", checkpoint.config.get("model_type"), flush=True)
    if mode == "build":
        out.mkdir(parents=True, exist_ok=True)
        config = checkpoint.config
        keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "vocab_size", "tie_word_embeddings", "rope_theta", "quantization_config")
        if moe:
            keys += ("expert_count", "experts_used", "moe_intermediate_size", "shared_expert_intermediate_size")
        print("config", json.dumps({k: config[k] for k in keys if k in config}), flush=True)
        started = time.time()
        imported = import_graph(checkpoint)
        info = summary(imported)
        print("import seconds", round(time.time() - started, 1), json.dumps(info), flush=True)
        (out / "import.json").write_text(json.dumps(info, indent=1))
        started = time.time()
        options = dict(target="cpu-aarch64", codegen_backend="cpp",
                       execution_policy=os.environ.get("FLAGMEGA_POLICY", "emulated-grid/v1"))
        if "FLAGMEGA_WORKERS" in os.environ:
            options["worker_count"] = int(os.environ["FLAGMEGA_WORKERS"])
        print("options", options, "cpp_block_threads", os.environ.get("FLAGMEGA_CPP_BLOCK_THREADS"), flush=True)
        module = Compiler(CompileOptions(**options)).compile(imported).module
        print("compile seconds", round(time.time() - started, 1), flush=True)
        started = time.time()
        artifact = write_artifact(module, out / "artifact", target="cpu-aarch64", checkpoint=checkpoint,
                                  emit_executable=True, codegen_backend="cpp")
        print("artifact seconds", round(time.time() - started, 1), artifact, flush=True)
        return

    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    imported = import_graph(checkpoint)
    started = time.time()
    resolver = PackedResolver(checkpoint)
    reference = TorchEvaluator(resolver)
    runtime = load(out / "artifact", device="cpu")
    for name in ("workspace", "block_local_data"):
        if name in runtime._pool_values:
            runtime._pool_values[name].fill_(0)
    print("runtime ready seconds", round(time.time() - started, 1), flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(HF)
    ids = tokenizer(PROMPT)["input_ids"]
    print("prompt ids:", ids, flush=True)

    if moe:
        actual = run_moe_generation(runtime, tokenizer, ids, steps, out)
        return

    state = runtime.create_state()
    reference_state = create_paged_attention_state(runtime.state_config, device="cpu")
    logits, next_token = runtime.create_outputs()
    print("runtime ready seconds", round(time.time() - started, 1), flush=True)

    def run_runtime(token):
        inputs = torch.tensor([token], dtype=torch.int32)
        runtime.prepare(inputs, state, logits=logits, next_token=next_token)
        runtime.run_into(logits, next_token, inputs, state)
        return logits[0].clone(), int(next_token.item())

    def run_reference(token):
        inputs = torch.tensor([token], dtype=torch.int32)
        outputs = reference.run(imported, {"input_ids": inputs, "paged_attention_kv_cache": reference_state})
        return outputs[0][0].clone(), int(outputs[1].item())

    feed, generated, expected, report = list(ids), [], [], []
    worst_relative = 0.0
    for index in range(len(ids) + steps - 1):
        token = feed[index]
        started = time.time()
        actual_logits, actual = run_runtime(token)
        runtime_seconds = time.time() - started
        expected_logits, reference_token = run_reference(token)
        scale = expected_logits.abs().max().item()
        gap = float((expected_logits - expected_logits[expected_logits.argmax()]).abs().max())
        finite = bool(torch.isfinite(actual_logits).all())
        difference = float((actual_logits - expected_logits).abs().max())
        worst_relative = max(worst_relative, difference / scale)
        report.append({"index": index, "input": token, "next": actual, "reference_next": reference_token,
                       "argmax": int(actual_logits.argmax()), "reference_argmax": int(expected_logits.argmax()),
                       "max_abs_diff": difference, "logit_scale": float(scale),
                       "top2_gap_reference": float(expected_logits.topk(2).values[0] - expected_logits.topk(2).values[1]),
                       "finite": finite, "runtime_seconds": runtime_seconds,
                       "top5": tokenizer.convert_ids_to_tokens(actual_logits.topk(5).indices.tolist())})
        print(f"{index:3d} in={token} next={actual} ref={reference_token} diff={difference:.4f} scale={scale:.1f} "
              f"{'OK' if actual == reference_token else 'DIFF'} {runtime_seconds:.2f}s "
              f"{tokenizer.convert_ids_to_tokens(actual_logits.topk(3).indices.tolist())}", flush=True)
        if index >= len(ids) - 1:
            generated.append(actual)
            expected.append(reference_token)
            feed.append(actual)
    decoded = tokenizer.decode(generated)
    print("generated:", repr(decoded), flush=True)
    print("reference :", repr(tokenizer.decode(expected)), flush=True)
    print("resolver tensors:", resolver.stats, flush=True)
    print("worst relative logits difference", worst_relative, flush=True)
    (out / "run.json").write_text(json.dumps({"prompt": PROMPT, "prompt_ids": ids, "generated_ids": generated,
                                              "reference_ids": expected, "text": decoded, "steps": report}, indent=1))


if __name__ == "__main__":
    main()
