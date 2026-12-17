# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NormApplyCandidateProvider handles the wider_parameters (qwen4 fused hc_norm) form.

A rank-2 scale end-aligned on the value shape previously produced no candidates
(DistributedType policy-count mismatch), which aborted the whole auto-distribution
search with `AutoDistributed produced no candidates for '..._norm'`. The solver now
aligns parameter policies to the value's trailing axes; rank-equal parameters keep
the exact suffix policies.
"""
from flagmega import ir as fm
from flagmega.passes.auto_distributed.candidates import DistributedCandidateContext
from flagmega.passes.auto_distributed.norm_providers import NormApplyCandidateProvider


def _module(wider):
    value = fm.Node("value", "builtin.var", (), fm.tensor_type("bfloat16", (2, 4, 8)),
                    attrs={"name": "value"})
    stats = fm.Node("stats", "builtin.var", (), fm.tensor_type("float32", (1, 2, 4, 1)),
                    attrs={"name": "stats"})
    scale_type = fm.tensor_type("float32", (4, 8) if wider else (8, ))
    scale = fm.Node("scale", "builtin.var", (), scale_type, attrs={"name": "scale"})
    bias = fm.Node("bias", "builtin.var", (), fm.tensor_type("float32", (8, )), attrs={"name": "bias"})
    attrs = {"axis": -1, "epsilon": 1e-6, "use_mean": False, "round_before_scale": True,
             "output_dtype": "bfloat16"}
    if wider:
        attrs["wider_parameters"] = True
    call = fm.get_definition("nn.norm_apply").prepare((value, stats, scale, bias), attrs)
    node = fm.Node("output", "nn.norm_apply", (value.id, stats.id, scale.id, bias.id),
                   call.result_type, call.effect, call.attrs)
    return fm.IRModule(
        "high_level", "packed", (value, stats, scale, bias, node),
        (fm.Function("main", (value.id, scale.id, bias.id), (node.id, )), ), "main",
    ), node


def _context(module, node):
    mesh = fm.Placement((1, 1), "yx", "bb")
    tensor = fm.tensor_type("bfloat16", (2, 4, 8))
    broad = fm.DistributedType(tensor, (fm.SBP.broadcast(), ) * 3, mesh)
    stats = fm.DistributedType(fm.tensor_type("float32", (1, 2, 4, 1)), (fm.SBP.broadcast(), ) * 4, mesh)
    scale = fm.DistributedType(fm.tensor_type("float32", (4, 8)), (fm.SBP.broadcast(), ) * 2, mesh)
    bias = fm.DistributedType(fm.tensor_type("float32", (8, )), (fm.SBP.broadcast(), ), mesh)
    return DistributedCandidateContext(
        module, node, mesh, ((broad, ), (stats, ), (scale, ), (bias, )),
    )


def test_wider_parameters_scale_yields_candidates():
    module, node = _module(wider=True)
    candidates = NormApplyCandidateProvider().get_candidates(_context(module, node))
    assert candidates, "wider_parameters scale produced no distribution candidates"


def test_rank_equal_scale_keeps_the_suffix_candidates():
    module, node = _module(wider=False)
    candidates = NormApplyCandidateProvider().get_candidates(_context(module, node))
    assert candidates
