# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validated Qwen4-35B-A3B (llama.cpp qwen4exp) text-decoder configuration.

Field names mirror ``GGUFCheckpoint._build_qwen4exp_config``'s ``text_config``.
Unlike Qwen3.5, GGUF RMSNorm gammas are direct multipliers (no ``1 + w``), the
GDN output gate is sigmoid, value heads are tiled, and hyper-connections (HC)
plus per-layer embeddings (PLE) wrap every decoder layer.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math

from flagmega.errors import ImporterError


@dataclass(frozen=True)
class Qwen4Config:
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    value_head_dim: int
    rotary_dim: int
    rope_theta: float
    epsilon: float
    num_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    shared_intermediate_size: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    conv_kernel_size: int
    hyper_connections: int
    hyper_connection_rank: int
    ple_layers: tuple[int, ...]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_conv_kernel: int
    ple_head_dim: int
    ple_table_rows: int | None
    layer_types: tuple[str, ...]
    tie_word_embeddings: bool
    padding_idx: int | None = None

    @property
    def query_size(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self):
        return self.num_key_value_heads * self.head_dim

    @property
    def gdn_value_head_dim(self):
        # GDN key and value heads share the state dimension (ssm.state_size).
        return self.key_head_dim

    @property
    def value_dim(self):
        return self.num_value_heads * self.gdn_value_head_dim

    @property
    def conv_dim(self):
        return 2 * self.num_key_heads * self.key_head_dim + self.value_dim

    @property
    def ple_heads(self):
        return (self.ple_ngram_size - 1) * self.ple_heads_per_ngram

    @property
    def ple_channels(self):
        return self.hyper_connections * self.hidden_size

    @property
    def ple_history(self):
        return (self.ple_conv_kernel - 1) * self.ple_ngram_size

    @classmethod
    def parse(cls, source):
        text = source.get("text_config", source)
        if not isinstance(text, Mapping):
            raise ImporterError("Qwen4 text_config must be an object.")
        mapping = {
            "hidden_size": "hidden_size",
            "vocab_size": "vocab_size",
            "num_hidden_layers": "num_hidden_layers",
            "num_attention_heads": "num_attention_heads",
            "num_key_value_heads": "num_key_value_heads",
            "head_dim": "head_dim",
            "value_head_dim": "value_head_dim",
            "rotary_dim": "rotary_dim",
            "num_experts": "num_experts",
            "num_experts_per_tok": "num_experts_per_tok",
            "intermediate_size": "moe_intermediate_size",
            "shared_intermediate_size": "shared_expert_intermediate_size",
            "num_key_heads": "linear_num_key_heads",
            "num_value_heads": "linear_num_value_heads",
            "key_head_dim": "linear_key_head_dim",
            "conv_kernel_size": "linear_conv_kernel_dim",
            "hyper_connections": "hyper_connections",
            "hyper_connection_rank": "hyper_connection_rank",
            "ple_ngram_size": "ple_ngram_size",
            "ple_heads_per_ngram": "ple_heads_per_ngram",
            "ple_conv_kernel": "ple_conv_kernel",
            "ple_head_dim": "ple_head_dim",
        }
        values = {}
        for name, key in mapping.items():
            value = text.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ImporterError(f"Qwen4 {key} must be a positive integer.")
            values[name] = value
        try:
            theta = float(text.get("rope_theta", 10000000.0))
            epsilon = float(text.get("rms_norm_eps", 1e-6))
        except (TypeError, ValueError) as error:
            raise ImporterError("Invalid Qwen4 RoPE/RMSNorm numeric attributes.") from error
        if not all(math.isfinite(value) and value > 0 for value in (theta, epsilon)):
            raise ImporterError("Qwen4 theta/epsilon must be finite and positive.")
        if values["rotary_dim"] % 2 or values["rotary_dim"] > values["head_dim"]:
            raise ImporterError("Qwen4 rotary dimension must be even and not exceed the head dimension.")
        if values["num_attention_heads"] % values["num_key_value_heads"]:
            raise ImporterError("Qwen4 query heads must divide evenly into KV-head groups.")
        if values["num_value_heads"] % values["num_key_heads"]:
            raise ImporterError("Qwen4 GDN value heads must divide evenly into key-head groups.")
        if values["num_experts_per_tok"] > values["num_experts"]:
            raise ImporterError("Qwen4 selected experts cannot exceed the expert bank.")
        if values["ple_conv_kernel"] < 2 or values["ple_ngram_size"] < 2:
            raise ImporterError("Qwen4 PLE convolution kernel and n-gram size must be at least two.")
        layers = values["num_hidden_layers"]
        layer_types = text.get("layer_types")
        if (not isinstance(layer_types, (list, tuple)) or len(layer_types) != layers
                or any(kind not in {"linear_attention", "full_attention"} for kind in layer_types)):
            raise ImporterError("Qwen4 layer_types must describe every linear/full attention layer.")
        ple_layers = text.get("ple_layers", [])
        if (not isinstance(ple_layers, (list, tuple))
                or any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < layers for x in ple_layers)):
            raise ImporterError("Qwen4 ple_layers must index decoder layers.")
        table_rows = text.get("ple_table_rows")
        if table_rows is not None and (isinstance(table_rows, bool) or not isinstance(table_rows, int)
                                       or table_rows <= 0):
            raise ImporterError("Qwen4 ple_table_rows must be a positive integer when present.")
        tied = text.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
        if not isinstance(tied, bool):
            raise ImporterError("Qwen4 tie_word_embeddings must be boolean.")
        return cls(**values, rope_theta=theta, epsilon=epsilon, ple_layers=tuple(ple_layers),
                   ple_table_rows=table_rows, layer_types=tuple(layer_types), tie_word_embeddings=tied,
                   padding_idx=None)


__all__ = ["Qwen4Config"]