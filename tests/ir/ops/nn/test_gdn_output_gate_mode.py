# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 gates the recurrent value with sigmoid(z), not silu(z)."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from tests.gdn.recurrent_helpers import recurrent_case, recurrent_module


def _sigmoid_reference(values, attrs):
    state = values["state"].recurrent_layer().clone()
    heads, value_heads = attrs["num_key_heads"], attrs["num_value_heads"]
    key_dim, value_dim = attrs["key_head_dim"], attrs["value_head_dim"]
    key_total = heads * key_dim
    repeats = value_heads // heads
    a = values["projection_input"] @ values["a_weight"].T
    b = values["projection_input"] @ values["b_weight"].T
    outputs, states = [], []
    for index, packed in enumerate(values["qkv"]):
        q, k, v = torch.split(packed, (key_total, key_total, value_heads * value_dim))
        normalized = []
        for source in (q, k):
            source = source.reshape(heads, key_dim)
            source = (source.repeat(repeats, 1) if attrs.get("value_head_order") == "tiled"
                      else source.repeat_interleave(repeats, dim=0)).float()
            epsilon = attrs.get("qk_norm_epsilon", 1e-12)
            squared = source.square().sum(-1, keepdim=True)
            denominator = (squared + epsilon).sqrt() if attrs.get(
                "qk_norm_mode", "clamp") == "add" else squared.sqrt().clamp_min(epsilon)
            normalized.append(source / denominator)
        q, k = normalized
        beta = torch.sigmoid(b[index].float()).bfloat16().float()
        decay = torch.exp(-torch.exp(values["a_log"]) *
                          torch.nn.functional.softplus(a[index].float() + values["dt_bias"].float()))
        state = state * decay[:, None, None]
        recalled = torch.einsum("hkv,hk->hv", state, k)
        update = (v.reshape(value_heads, value_dim).float() - recalled) * beta[:, None]
        state = state + k[:, :, None] * update[:, None, :]
        core = torch.einsum("hkv,hk->hv", state, q * key_dim**-.5)
        rms = torch.rsqrt(core.square().mean(-1, keepdim=True) + attrs["epsilon"])
        gate = torch.sigmoid(values["z"][index].float().reshape(value_heads, value_dim))
        outputs.append((core * rms * values["norm_weight"].float() * gate).flatten().bfloat16())
        states.append(state.clone())
    return torch.stack(outputs), states


@pytest.mark.parametrize("order", ["grouped", "tiled"])
def test_sigmoid_output_gate_matches_explicit_oracle(order):
    _, attrs, types, values = recurrent_case(output_gate_mode="sigmoid", value_head_order=order,
                                             qk_norm_mode="add", qk_norm_epsilon=1e-6)
    module = recurrent_module(types, attrs)
    expected, states = _sigmoid_reference(values, attrs)
    (actual, state), = TorchEvaluator(DictWeightResolver({})).run(module, values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state.recurrent_layer(), states[-1], rtol=2e-6, atol=1e-7)
    assert state is values["state"]


def test_sigmoid_gate_differs_from_silu_gate():
    _, attrs, types, values = recurrent_case(output_gate_mode="sigmoid")
    module = recurrent_module(types, attrs)
    (actual, _), = TorchEvaluator(DictWeightResolver({})).run(module, values)
    silu_attrs = {**attrs, "output_gate_mode": "silu"}
    silu_module = recurrent_module(types, silu_attrs)
    (silu_actual, _), = TorchEvaluator(DictWeightResolver({})).run(silu_module, values)
    assert not torch.equal(actual, silu_actual)


def test_default_gate_mode_stays_silu():
    _, attrs, types, _ = recurrent_case()
    module = recurrent_module(types, attrs)
    assert "output_gate_mode" not in module.node_map["recurrent"].attrs


@pytest.mark.parametrize("mode", ["gelu", "", 0, None])
def test_invalid_output_gate_mode_is_rejected(mode):
    _, attrs, types, _ = recurrent_case(output_gate_mode=mode)
    with pytest.raises(IRSchemaError, match="output_gate_mode"):
        recurrent_module(types, attrs)


def test_sigmoid_gate_survives_python_resume():
    _, attrs, types, _ = recurrent_case(output_gate_mode="sigmoid", value_head_order="tiled")
    module = recurrent_module(types, attrs)
    namespace = {}
    exec(fm.module_source(module), namespace)
    resumed = namespace["MODULE"]
    assert resumed.semantic_hash == module.semantic_hash
    assert resumed.node_map["recurrent"].attrs["output_gate_mode"] == "sigmoid"