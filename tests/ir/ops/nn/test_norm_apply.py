# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.norm_apply import NormApply
from flagmega.ir.ops.nn.norm_stats import NormStats


def _node(name, value_type):
    return fm.Node(name, "builtin.var", (), value_type, attrs={"name": name})


@pytest.mark.parametrize("use_mean", [False, True])
def test_norm_apply_dense_type_and_evaluator(use_mean):

    class _Module(fm.Module):

        def __init__(self):
            super().__init__(dialect="nn", stage="imported", entry="main")

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", [2, 8]))
            scale = self.input("scale", fm.tensor_type("bfloat16", [8]))
            bias = self.input("bias", fm.tensor_type("bfloat16", [8]))
            stats = fm.F.nn.norm_stats(value, axis=-1, use_mean=use_mean, name="stats")
            output = fm.F.nn.norm_apply(
                value,
                stats,
                scale,
                bias,
                axis=-1,
                epsilon=1e-6,
                use_mean=use_mean,
                name="output",
            )
            self.function("main", (value, scale, bias), (output, ))

    module = _Module().build()
    value = torch.randn((2, 8), dtype=torch.bfloat16)
    scale = torch.randn((8, ), dtype=torch.bfloat16)
    bias = torch.randn((8, ), dtype=torch.bfloat16)
    actual = TorchEvaluator(DictWeightResolver({})).run(module, {"value": value, "scale": scale, "bias": bias})[0]
    source = value.float()
    if use_mean:
        mean = source.mean(dim=-1, keepdim=True)
        variance = source.square().mean(dim=-1, keepdim=True) - mean.square()
        normalized = (source - mean) * (variance.clamp_min(0) + 1e-6).rsqrt()
    else:
        normalized = source * (source.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    expected = (normalized * scale.float() + bias.float()).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)


def test_norm_apply_accepts_materialized_stats_and_matching_suffix_split():
    placement = fm.Placement((8, ), "x", "b")
    value_tensor = fm.tensor_type("bfloat16", [2, 64])
    parameter_tensor = fm.tensor_type("bfloat16", [64])
    value_type = fm.DistributedType(
        value_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ))),
        placement,
    )
    parameter_type = fm.DistributedType(parameter_tensor, (fm.SBP.split_contiguous((0, )), ), placement)
    value = _node("value", value_type)
    partial = NormStats.infer_type((value, ), {"axis": 1, "use_mean": False})
    assert isinstance(partial, fm.DistributedType)
    materialized = fm.DistributedType(partial.tensor, partial.axis_policies, partial.placement)

    result = NormApply.infer_type(
        (
            value,
            _node("stats", materialized),
            _node("scale", parameter_type),
            _node("bias", parameter_type),
        ),
        {"axis": 1, "epsilon": 1e-6, "use_mean": False},
    )
    assert result == value_type


def test_norm_apply_rejects_stats_shape_and_parameter_policy_mismatch():
    value = _node("value", fm.tensor_type("float32", [2, 8]))
    scale = _node("scale", fm.tensor_type("float32", [8]))
    bias = _node("bias", fm.tensor_type("float32", [8]))
    with pytest.raises(IRSchemaError, match="stats type"):
        NormApply.infer_type(
            (value, _node("stats", fm.tensor_type("float32", [1, 2, 1, 1])), scale, bias),
            {"axis": 1, "epsilon": 1e-6, "use_mean": False},
        )


@pytest.mark.parametrize("dtype", ["int32", "float64", "float16"])
def test_norm_apply_rejects_unsupported_output_precision(dtype):
    with pytest.raises(IRSchemaError, match="output_dtype"):
        NormApply.normalize_attrs({"axis": -1, "epsilon": 1e-6, "use_mean": False, "output_dtype": dtype})


def test_default_output_precision_keeps_the_serialized_contract_unchanged():
    attrs = NormApply.normalize_attrs({"axis": -1, "epsilon": 1e-6, "use_mean": False})
    assert "output_dtype" not in attrs
    assert "input_dtype" not in attrs


@pytest.mark.parametrize("dtype", ["int32", "float64", "float16"])
def test_norm_apply_rejects_unsupported_input_precision(dtype):
    with pytest.raises(IRSchemaError, match="input_dtype"):
        NormApply.normalize_attrs({"axis": -1, "epsilon": 1e-6, "use_mean": False, "input_dtype": dtype})


@pytest.mark.parametrize("use_mean", [False, True])
def test_norm_apply_wider_parameters_typing_and_evaluator(use_mean):
    """wider_parameters (opt-in): a (hc, e) scale end-aligned on (tokens, hc, e)."""

    class _Module(fm.Module):

        def __init__(self, wider):
            super().__init__(dialect="nn", stage="imported", entry="main")
            self.wider = wider

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", [2, 4, 8]))
            wide = fm.F.tensors.cast(value, "float32", name="wide")
            stats = fm.F.nn.norm_stats(wide, axis=-1, use_mean=use_mean, name="stats")
            scale = self.input("scale", fm.tensor_type("float32", [4, 8]))
            bias = self.input("bias", fm.tensor_type("float32", [8]))
            output = fm.F.nn.norm_apply(
                value, stats, scale, bias, axis=-1, epsilon=1e-6, use_mean=use_mean,
                round_before_scale=True, output_dtype="bfloat16", name="output",
                **({"wider_parameters": True} if self.wider else {}),
            )
            self.function("main", (value, scale, bias), (output, ))

    module = _Module(True).build()
    value = torch.randn((2, 4, 8), dtype=torch.bfloat16)
    scale = torch.randn((4, 8), dtype=torch.float32)
    bias = torch.randn((8, ), dtype=torch.float32)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    actual, = evaluator.run(module, {"value": value, "scale": scale, "bias": bias})

    source = value.float()
    if use_mean:
        mean = source.mean(dim=-1, keepdim=True)
        variance = source.square().mean(dim=-1, keepdim=True) - mean.square()
        normalized = (source - mean) * (variance.clamp_min(0.0) + 1e-6).rsqrt()
    else:
        normalized = source * (source.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    normalized = normalized.to(torch.bfloat16).float()
    expected = (normalized * scale + bias).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)

    # Without the opt-in the wider scale is rejected, keeping the default contract.
    with pytest.raises(IRSchemaError):
        _Module(False).build()


@pytest.mark.parametrize("use_mean", [False, True])
def test_fused_gamma_scale_norm_apply_matches_the_explicit_chain(use_mean):
    """The qwen4 fused_hc_norm form: one norm_apply with a (hc, e) gamma scale and
    round_before_scale reproduces the previous norm -> mul -> cast chain, whose
    intermediate rounds through the bf16 input dtype before scaling."""

    def _build(fused):
        class _Module(fm.Module):

            def __init__(self):
                super().__init__(dialect="nn", stage="imported", entry="main")

            def forward(self):
                value = self.input("value", fm.tensor_type("bfloat16", [2, 4, 8]))
                wide = fm.F.tensors.cast(value, "float32", name="wide")
                stats = fm.F.nn.norm_stats(wide, axis=-1, use_mean=use_mean, name="stats")
                gamma = self.input("scale", fm.tensor_type("float32", [4, 8]))
                if fused:
                    zero = fm.F.builtin.splat_const(fm.tensor_type("float32", [8]), 0.0)
                    output = fm.F.nn.norm_apply(
                        value, stats, gamma, zero, axis=-1, epsilon=1e-6, use_mean=use_mean,
                        round_before_scale=True, output_dtype="bfloat16", wider_parameters=True,
                        name="output",
                    )
                else:
                    ones = fm.F.builtin.splat_const(fm.tensor_type("float32", [8]), 1.0)
                    zero = fm.F.builtin.splat_const(fm.tensor_type("float32", [8]), 0.0)
                    normalized = fm.F.nn.norm_apply(
                        value, stats, ones, zero, axis=-1, epsilon=1e-6, use_mean=use_mean,
                        round_before_scale=False, output_dtype="float32", name="normalized",
                    )
                    scaled_gamma = fm.F.tensors.broadcast_to(
                        gamma, shape=(2, 4, 8), name="scaled_gamma")
                    scaled = fm.F.math.mul(normalized, scaled_gamma, name="scaled")
                    output = fm.F.tensors.cast(scaled, "bfloat16", name="output")
                self.function("main", (value, gamma), (output, ))

        return _Module().build()

    value = torch.randn((2, 4, 8), dtype=torch.bfloat16)
    gamma = torch.randn((4, 8), dtype=torch.float32)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    fused, = evaluator.run(_build(True), {"value": value, "scale": gamma})
    explicit, = evaluator.run(_build(False), {"value": value, "scale": gamma})
    torch.testing.assert_close(fused, explicit, rtol=0, atol=0)
