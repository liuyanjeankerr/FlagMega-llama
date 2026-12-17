# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Qwen3 GGUF checkpoint contracts."""

import numpy as np
import pytest

from flagmega.artifacts import pack_rdata
from flagmega.compiler import Compiler
from flagmega.errors import ImporterError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator, create_paged_attention_state
from flagmega.importer import (
    GGUFCheckpoint,
    MemoryCheckpoint,
    Qwen3ModelImporter,
    TensorInfo,
    checkpoint_from_path,
    import_model,
)
from flagmega.ir import DType
from flagmega.ir.ops.math._quantized import decode_native_rows
from flagmega.options import CompileOptions

gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")

IQ4_XS = gguf.GGMLQuantizationType.IQ4_XS
Q4_K = gguf.GGMLQuantizationType.Q4_K
Q4_0 = gguf.GGMLQuantizationType.Q4_0
Q4_1 = gguf.GGMLQuantizationType.Q4_1
Q6_K = gguf.GGMLQuantizationType.Q6_K
BLOCK_BYTES = {IQ4_XS: 136, Q4_K: 144, Q4_0: 18, Q4_1: 20, Q6_K: 210}
BLOCK_ELEMENTS = {IQ4_XS: 256, Q4_K: 256, Q4_0: 32, Q4_1: 32, Q6_K: 256}
HIDDEN, INTERMEDIATE, VOCAB, LAYERS = 256, 512, 256, 2


def encode_blocks(blocks, encoding, rng):
    """Valid native blocks with finite scales; decode_native_rows recovers the weights."""
    data = np.zeros((blocks, BLOCK_BYTES[encoding]), dtype=np.uint8)
    delta = rng.uniform(2e-5, 6e-5, blocks).astype("<f2")
    data[:, 0:2] = delta.view(np.uint8).reshape(blocks, 2)
    codes = rng.integers(0, 16, (blocks, 8, 32), dtype=np.uint8)
    if encoding in (Q4_0, Q4_1):
        if encoding == Q4_1:
            data[:, 2:4] = (delta / 16).astype("<f2").view(np.uint8).reshape(blocks, 2)
            payload = data[:, 4:]
        else:
            payload = data[:, 2:]
        payload[:] = codes[:, 0, :16] | (codes[:, 0, 16:] << 4)
    elif encoding == Q6_K:
        six = rng.integers(0, 64, (blocks, 16, 16), dtype=np.uint8)
        for group in range(16):
            half, rest = group // 8, (group % 8) * 16
            sub, part = rest // 32, (rest % 32) // 16
            data[:, half * 64 + (sub % 2) * 32 + part * 16:half * 64 + (sub % 2) * 32 + (part + 1) * 16] |= \
                (six[:, group] & 15) << (4 * (sub // 2))
            data[:, 128 + half * 32 + part * 16:128 + half * 32 + (part + 1) * 16] |= \
                (six[:, group] >> 4) << (2 * sub)
        data[:, 192:208] = rng.integers(-128, 128, (blocks, 16), dtype=np.int8).view(np.uint8)
        data[:, 208:210] = delta.view(np.uint8).reshape(blocks, 2)
        data[:, 0:2] = 0
    elif encoding == IQ4_XS:
        six = rng.integers(0, 64, (blocks, 8), dtype=np.uint8)
        data[:, 4:8] = six[:, 0::2] | (six[:, 1::2] << 4)
        word = sum((six[:, g].astype(np.int32) >> 4) << (2 * g) for g in range(8))
        data[:, 2] = word & 255
        data[:, 3] = word >> 8
        data[:, 8:] = (codes[:, :, :16] | (codes[:, :, 16:] << 4)).reshape(blocks, 128)
    else:
        data[:, 2:4] = (delta * 8).astype("<f2").view(np.uint8).reshape(blocks, 2)
        scales = rng.integers(1, 64, (blocks, 8), dtype=np.uint8)
        for group in range(4):
            data[:, 4 + group] = scales[:, group] | ((scales[:, group + 4] >> 4) << 6)
            data[:, 8 + group] = scales[:, group] | ((scales[:, group + 4] & 15) << 4)
            data[:, 12 + group] = (scales[:, group + 4] & 15) | ((scales[:, group + 4] & 15) << 4)
        data[:, 16:] = (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(blocks, 128)
    return data


def write_qwen3_gguf(path, *, arch="qwen3", layers=LAYERS, head_count_kv=2, rotary=None, output=False,
                     q4_1_layers=(0,)):
    writer = gguf.GGUFWriter(path, arch=arch)
    rng = np.random.default_rng(7)

    def packed(name, rows, k, encoding=IQ4_XS):
        blocks = encode_blocks(rows * (k // BLOCK_ELEMENTS[encoding]), encoding, rng)
        writer.add_tensor(name, blocks.reshape(rows, k // BLOCK_ELEMENTS[encoding] * BLOCK_BYTES[encoding]),
                         raw_dtype=encoding)

    def scalar(name, shape, value=1.25):
        writer.add_tensor(name, np.full(shape, value, dtype=np.float32))

    for key, value in (("embedding_length", HIDDEN), ("block_count", layers), ("feed_forward_length", INTERMEDIATE),
                       ("attention.head_count", 4), ("attention.head_count_kv", head_count_kv),
                       ("attention.key_length", 64), ("rope.dimension_count", rotary or 64),
                       ("context_length", 40960)):
        writer.add_uint32(arch + "." + key, value)
    writer.add_float32(arch + ".attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(arch + ".rope.freq_base", 1_000_000.0)
    packed("token_embd.weight", VOCAB, HIDDEN, Q6_K)
    if output:
        packed("output.weight", VOCAB, HIDDEN)
    scalar("output_norm.weight", (HIDDEN, ), 2.0)
    for layer in range(layers):
        prefix = f"blk.{layer}."
        scalar(prefix + "attn_norm.weight", (HIDDEN, ))
        packed(prefix + "attn_q.weight", HIDDEN, HIDDEN, Q4_K)
        packed(prefix + "attn_k.weight", 128, HIDDEN, Q4_0)
        packed(prefix + "attn_v.weight", 128, HIDDEN, Q4_0)
        scalar(prefix + "attn_q_norm.weight", (64, ))
        scalar(prefix + "attn_k_norm.weight", (64, ))
        packed(prefix + "attn_output.weight", HIDDEN, HIDDEN, Q4_K)
        scalar(prefix + "ffn_norm.weight", (HIDDEN, ), 1.5)
        packed(prefix + "ffn_gate.weight", INTERMEDIATE, HIDDEN, Q4_0)
        packed(prefix + "ffn_up.weight", INTERMEDIATE, HIDDEN, Q4_0)
        # Layer 0 mirrors Qwen3 GGUF releases that keep a few ffn_down rows in Q4_1.
        packed(prefix + "ffn_down.weight", HIDDEN, INTERMEDIATE, Q4_1 if layer in q4_1_layers else IQ4_XS)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def checkpoint(tmp_path):
    return GGUFCheckpoint(write_qwen3_gguf(tmp_path / "qwen3-iq4.gguf"))


def test_qwen3_gguf_config_and_namespace(checkpoint):
    assert isinstance(checkpoint_from_path(checkpoint.path), GGUFCheckpoint)
    config = checkpoint.config
    assert config["model_type"] == "qwen3" and config["architectures"] == ["Qwen3ForCausalLM"]
    assert (config["hidden_size"], config["intermediate_size"], config["vocab_size"]) == (HIDDEN, INTERMEDIATE, VOCAB)
    assert (config["num_hidden_layers"], config["num_attention_heads"], config["num_key_value_heads"]) == (2, 4, 2)
    assert config["head_dim"] == 64 and config["tie_word_embeddings"] is True
    assert config["rope_theta"] == 1_000_000.0 and config["max_position_embeddings"] == 40960
    assert config["quantization_config"] == {
        "quant_method": "gguf", "activation_scheme": "native"}
    assert config["gguf"] == {"path": "qwen3-iq4.gguf", "architecture": "qwen3", "padding_token_id": None}
    prefix = "model.layers.0."
    assert {prefix + name for name in (
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.o_proj.weight",
        "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )} <= set(checkpoint.keys)
    assert {"model.layers.1.input_layernorm.weight", "model.embed_tokens.weight", "model.norm.weight"} <= set(
        checkpoint.keys)
    assert "lm_head.weight" not in checkpoint.keys
    assert not any("language_model" in key for key in checkpoint.keys)


def test_qwen3_gguf_native_storage_and_raw_norm_weights(checkpoint):
    prefix = "model.layers.0."
    query = checkpoint.tensor_info(prefix + "self_attn.q_proj.weight")
    assert query.shape == (HIDDEN, HIDDEN) and query.dtype == DType.UINT8
    assert query.storage_type.dtype == DType.UINT8
    assert tuple(dim.fixed_value for dim in query.storage_type.shape) == (HIDDEN, 144)
    assert checkpoint.quantization_of(prefix + "self_attn.q_proj.weight") == "Q4_K"
    assert checkpoint.quantization_of(prefix + "self_attn.v_proj.weight") == "Q4_0"
    assert checkpoint.tensor_info(prefix + "self_attn.v_proj.weight").physical_shape == (128, HIDDEN // 32 * 18)
    assert checkpoint.quantization_of(prefix + "mlp.gate_proj.weight") == "Q4_0"
    assert checkpoint.tensor_info(prefix + "mlp.gate_proj.weight").physical_shape == (INTERMEDIATE, HIDDEN // 32 * 18)
    assert checkpoint.quantization_of(prefix + "mlp.down_proj.weight") == "Q4_1"
    down = checkpoint.tensor_info(prefix + "mlp.down_proj.weight")
    assert down.shape == (HIDDEN, INTERMEDIATE) and down.physical_shape == (HIDDEN, INTERMEDIATE // 32 * 20)
    span = checkpoint.tensor_byte_range(prefix + "mlp.down_proj.weight")
    assert span.nbytes == HIDDEN * (INTERMEDIATE // 32) * 20 and span.quant_type == "Q4_1"
    with pytest.raises(ImporterError, match="native quantized"):
        checkpoint.load_tensor(prefix + "self_attn.q_proj.weight")
    assert checkpoint.quantization_of(prefix + "input_layernorm.weight") is None
    assert torch.all(checkpoint.load_tensor(prefix + "input_layernorm.weight") == 1.25)
    assert torch.all(checkpoint.load_tensor(prefix + "post_attention_layernorm.weight") == 1.5)
    assert torch.all(checkpoint.load_tensor("model.norm.weight") == 2.0)
    embedding = checkpoint.tensor_info("model.embed_tokens.weight")
    assert embedding.shape == (VOCAB, HIDDEN) and embedding.physical_shape == (VOCAB, HIDDEN // 256 * 210)
    assert checkpoint.quantization_of("model.embed_tokens.weight") == "Q6_K"


def test_qwen3_gguf_repeated_signature_shares_one_decode_variant(tmp_path):
    """Layers with equal encoding signatures share a body wherever they sit."""
    checkpoint = GGUFCheckpoint(write_qwen3_gguf(tmp_path / "repeat.gguf", layers=3, q4_1_layers=(1, )))
    module = Qwen3ModelImporter(checkpoint, block_size=4, num_blocks=2).import_module()
    assert set(module.function_map) == {"main", "decode_layer", "decode_layer_1"}
    assert [node.attrs["callee"] for node in module.nodes
            if node.op == "builtin.call" and "layer_index" in node.metadata] == [
                "decode_layer", "decode_layer_1", "decode_layer"]
    assert module.node_map["decode_layer_mlp_down"].attrs["weight_encoding"] == "IQ4_XS"
    assert module.node_map["decode_layer_1_mlp_down"].attrs["weight_encoding"] == "Q4_1"


def test_qwen3_gguf_rejects_other_architectures_and_partial_rotary(tmp_path):
    with pytest.raises(ImporterError, match="not supported"):
        GGUFCheckpoint(write_qwen3_gguf(tmp_path / "other.gguf", arch="llama"))
    with pytest.raises(ImporterError, match="complete head dimension"):
        GGUFCheckpoint(write_qwen3_gguf(tmp_path / "rotary.gguf", rotary=32))
    untied = GGUFCheckpoint(write_qwen3_gguf(tmp_path / "untied.gguf", output=True, head_count_kv=4))
    assert untied.config["tie_word_embeddings"] is False
    assert untied.config["num_key_value_heads"] == 4 and "lm_head.weight" in untied.keys


def packed_values(checkpoint):
    """Native UINT8 bytes for quantized tensors and dense tensors otherwise."""
    with checkpoint.path.open("rb") as stream:
        values = {}
        for key in checkpoint.keys:
            if checkpoint.quantization_of(key) is None:
                values[key] = checkpoint.load_tensor(key)
                continue
            span = checkpoint.tensor_byte_range(key)
            stream.seek(span.offset)
            raw = np.frombuffer(stream.read(span.nbytes), dtype=np.uint8).copy()
            values[key] = torch.from_numpy(raw).reshape(checkpoint.tensor_info(key).physical_shape)
    return values


def decoded_checkpoint(checkpoint):
    """The same weights decoded to BF16, as a dense reference."""
    config = {key: value for key, value in checkpoint.config.items() if key not in ("quantization_config", "gguf")}
    packed = packed_values(checkpoint)
    values = {
        key: (decode_native_rows(value, checkpoint.quantization_of(key)) if checkpoint.quantization_of(key) else
              value.float()).to(torch.bfloat16)
        for key, value in packed.items()
    }
    infos = {key: TensorInfo(key, DType.BFLOAT16, checkpoint.tensor_info(key).shape, "qwen3-decoded.safetensors")
             for key in packed}
    return MemoryCheckpoint(config, infos, values), values


def test_qwen3_gguf_native_decode_matches_dense_import_of_decoded_weights(checkpoint):
    native_importer = Qwen3ModelImporter(checkpoint, block_size=4, num_blocks=2)
    native = native_importer.import_module()
    dense_source, dense_values = decoded_checkpoint(checkpoint)
    dense = Qwen3ModelImporter(dense_source, block_size=4, num_blocks=2).import_module()
    assert sum(node.op == "math.block_scaled_matmul" for node in native.nodes) == 11
    assert native.node_map["decode_layer_mlp_gate_up"].op == "nn.matmul_glu"
    assert dense.node_map["decode_layer_mlp_gate_up"].op == "nn.dense_matmul_glu"
    assert not any(node.op == "math.block_scaled_matmul" for node in dense.nodes)
    # One decode body per encoding signature; each layer calls its own variant.
    assert set(native.function_map) == {"main", "decode_layer", "decode_layer_1"}
    assert set(dense.function_map) == {"main", "decode_layer"}
    calls = [node for node in native.nodes if node.op == "builtin.call" and "layer_index" in node.metadata]
    assert [node.attrs["callee"] for node in calls] == ["decode_layer", "decode_layer_1"]
    assert native.node_map["decode_layer_mlp_down"].attrs["weight_encoding"] == "Q4_1"
    assert native.node_map["decode_layer_1_mlp_down"].attrs["weight_encoding"] == "IQ4_XS"
    assert [node.metadata["rdata_group"]["name"] for node in native.nodes
            if node.op == "builtin.weight" and node.id.endswith("mlp_down_proj_weight")] == [
                "qwen3.layer.mlp.down_proj.weight[Q4_1]", "qwen3.layer.mlp.down_proj.weight[IQ4_XS]"]
    native_logits = TorchEvaluator(DictWeightResolver(packed_values(checkpoint))).run(
        native, {"input_ids": torch.tensor([3], dtype=torch.int32),
                 "paged_attention_kv_cache": create_paged_attention_state(native_importer.state_config)})[0]
    dense_logits = TorchEvaluator(DictWeightResolver(dense_values)).run(
        dense, {"input_ids": torch.tensor([3], dtype=torch.int32),
                "paged_attention_kv_cache": create_paged_attention_state(native_importer.state_config)})[0]
    assert native_logits.shape == dense_logits.shape == (1, VOCAB)
    torch.testing.assert_close(native_logits, dense_logits, rtol=0.025, atol=0.025 * dense_logits.abs().max())
    assert native_logits.argmax(dim=-1).tolist() == dense_logits.argmax(dim=-1).tolist()


def test_qwen3_gguf_cpu_compile_streams_packed_ranges(checkpoint, tmp_path):
    imported = import_model(checkpoint)
    assert imported.node_map["logits"].op == "math.block_scaled_matmul"
    assert imported.node_map["logits"].attrs["output_data_type"] == "float32"
    # The cpu-worker primitives have no native path; the emulated grid does.
    module = Compiler(CompileOptions(
        target="cpu-aarch64", codegen_backend="cpp", execution_policy="emulated-grid/v1"
    )).compile(imported).module
    assets = tmp_path / "assets"
    index = pack_rdata(module, checkpoint, assets)
    entries = {entry["key"]: entry for entry in index["entries"]}
    copied = 0
    with checkpoint.path.open("rb") as original, (assets / "rdata.bin").open("rb") as packed:
        for recipe in module.constant_recipes:
            weights = [node for node in recipe.nodes if node.op == "builtin.weight"]
            if len(weights) != 1 or checkpoint.quantization_of(weights[0].attrs["key"]) is None:
                continue
            span = checkpoint.tensor_byte_range(weights[0].attrs["key"])
            entry = entries[recipe.outputs[0]]
            original.seek(span.offset)
            packed.seek(entry["offset"])
            assert packed.read(span.nbytes) == original.read(span.nbytes)
            assert entry["nbytes"] == span.nbytes and entry["dtype"] == "uint8"
            copied += 1
    assert copied == 15
