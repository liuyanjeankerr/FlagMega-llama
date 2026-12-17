# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A broadcast_to marked runtime_only must stay a runtime op, not be constant-frozen.

Qwen4 hc_norm broadcasts a per-stream gamma (hc, e) to (tokens, hc, e) before math.mul. If that
broadcast is constant-frozen it materializes a token-replicated gamma in rdata (prefill 512x decode),
so the prefill rdata image differs from decode's and the ggml-flagos single shared pool cannot serve
both. Marking the broadcast runtime_only keeps gamma frozen once at (hc, e) and broadcasts at runtime
into workspace, leaving decode and prefill rdata identical.
"""
import torch
from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.passes.constants import ConstnessAnalysis, freeze_constant_islands


def _module(mark: bool) -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="packed")
    gamma_type = fm.tensor_type("float32", (2, 4))        # (hc, e)
    value_type = fm.tensor_type("float32", (3, 2, 4))     # (tokens, hc, e)
    gamma = builder.weight("gamma", gamma_type, source="test.safetensors", key="gamma", id="gamma")
    value = builder.var("value", value_type, id="value")
    broadcast = builder.call(
        "tensors.broadcast_to", (gamma, ), value_type, id="broadcast",
        attrs={"shape": (3, 2, 4)}, metadata={"runtime_only": True} if mark else {})
    scaled = builder.call("math.mul", (value, broadcast), value_type, id="scaled")
    builder.function("main", (value, ), (scaled, ))
    return fm.verify_module(builder.build(entry="main"))


def test_marked_broadcast_is_not_constant():
    constants = ConstnessAnalysis.analyze(_module(mark=True))
    assert constants.is_constant("gamma")
    assert not constants.is_constant("broadcast")
    assert not constants.is_constant("scaled")


def test_unmarked_broadcast_is_constant():
    constants = ConstnessAnalysis.analyze(_module(mark=False))
    assert constants.is_constant("gamma")
    assert constants.is_constant("broadcast")


def test_marked_broadcast_freezes_gamma_once_and_stays_runtime():
    frozen = freeze_constant_islands(_module(mark=True))
    recipe_outputs = {output for recipe in frozen.constant_recipes for output in recipe.outputs}
    assert "gamma" in recipe_outputs
    assert "broadcast" not in recipe_outputs
    assert frozen.node_map["broadcast"].op == "tensors.broadcast_to"


def test_marked_broadcast_is_numerically_identical():
    gamma = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    value = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    evaluator = TorchEvaluator(DictWeightResolver({"gamma": gamma}))
    marked = evaluator.run(_module(mark=True), {"value": value})
    plain = evaluator.run(_module(mark=False), {"value": value})
    torch.testing.assert_close(marked, plain, rtol=0, atol=0)


def test_runtime_splat_freezes_unit_constant_not_token_payload():
    # The hc_mix/ple_module scalar scales: a unit splat frozen once + a runtime broadcast, so the rdata
    # constant is token-count independent (a token-shaped splat would be frozen at prefill 512x decode).
    builder = fm.IRBuilder(dialect="high_level", stage="packed")
    value_type = fm.tensor_type("bfloat16", (3, 2, 4))
    value = builder.var("value", value_type, id="value")
    unit = builder.call("builtin.splat_const", (), fm.tensor_type("bfloat16", (1, 1, 1)),
                        id="unit_const", attrs={"value": 0.5})
    broadcast = builder.call("tensors.broadcast_to", (unit, ), value_type, id="broadcast",
                             attrs={"shape": (3, 2, 4)}, metadata={"runtime_only": True})
    scaled = builder.call("math.mul", (value, broadcast), value_type, id="scaled")
    builder.function("main", (value, ), (scaled, ))
    module = fm.verify_module(builder.build(entry="main"))

    constants = ConstnessAnalysis.analyze(module)
    assert constants.is_constant("unit_const")
    assert not constants.is_constant("broadcast")
    frozen = freeze_constant_islands(module)
    recipe_outputs = {output for recipe in frozen.constant_recipes for output in recipe.outputs}
    assert "unit_const" in recipe_outputs
    assert "broadcast" not in recipe_outputs
    assert frozen.node_map["broadcast"].op == "tensors.broadcast_to"