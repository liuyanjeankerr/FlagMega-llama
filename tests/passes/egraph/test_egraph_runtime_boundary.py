# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A runtime_only broadcast is a per-function boundary, never a globally shared e-class.

Qwen4 freezes a scalar scale once as a unit splat and broadcasts it at runtime in every layer.
Those broadcasts are structurally identical (same shared unit constant, same shape), so equality
saturation would otherwise merge them into one node owned by every layer function. Its result lives
in function-local workspace, which the bufferizer forbids sharing across functions. Marking the
broadcast runtime_only keeps it an opaque per-function boundary so each function retains its own.
"""
from flagmega import ir as fm
from flagmega.egraph import EGraphRewriter
from flagmega.passes.functions import function_nodes


def _module(mark: bool) -> fm.IRModule:
    b = fm.IRBuilder(dialect="high_level", stage="decomposed")
    value_type = fm.tensor_type("float32", (4, 2))
    unit_type = fm.tensor_type("float32", (1, 1))
    x = b.var("x", value_type, id="x")
    unit = b.call("builtin.splat_const", (), unit_type, id="unit", attrs={"value": 0.5})
    meta = {"runtime_only": True} if mark else {}
    b0 = b.call("tensors.broadcast_to", (unit, ), value_type, id="b0",
                attrs={"shape": (4, 2)}, metadata=meta)
    m0 = b.call("math.mul", (x, b0), value_type, id="m0")
    b1 = b.call("tensors.broadcast_to", (unit, ), value_type, id="b1",
                attrs={"shape": (4, 2)}, metadata=meta)
    m1 = b.call("math.mul", (x, b1), value_type, id="m1")
    b.function("f0", (x, ), (m0, ), attrs={"reusable": True, "calling_convention": "device"})
    b.function("f1", (x, ), (m1, ), attrs={"reusable": True, "calling_convention": "device"})
    c0 = b.call("builtin.call", (x, ), value_type, attrs={"callee": "f0"}, id="c0")
    c1 = b.call("builtin.call", (x, ), value_type, attrs={"callee": "f1"}, id="c1")
    b.function("main", (x, ), (c0, c1))
    return fm.verify_module(b.build(entry="main"))


def _broadcasts(module):
    return [n for n in module.nodes if n.op == "tensors.broadcast_to"]


def test_runtime_only_broadcasts_stay_per_function():
    result = EGraphRewriter(()).rewrite(_module(mark=True))
    broadcasts = _broadcasts(result)
    assert len(broadcasts) == 2
    for node in broadcasts:
        owners = [f.name for f in result.functions if node.id in {n.id for n in function_nodes(result, f)}]
        assert len(owners) == 1, f"{node.id} shared across {owners}"


def test_unmarked_broadcasts_are_globally_shared():
    result = EGraphRewriter(()).rewrite(_module(mark=False))
    assert len(_broadcasts(result)) == 1