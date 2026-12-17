# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-distribution boundary rewriting and explicit multi-input fusion."""

from flagmega.ir.backend import backend_for
from flagmega.passes.rewriter import DataflowPass
from flagmega.passes.functions.reduction_rounding import fuse_materialized_reduction_rounding
from flagmega.passes.tir.fuse_attention_gate import fuse_attention_gate
from flagmega.passes.tir.lower_sparse_experts import lower_sparse_experts
from flagmega.passes.tir.promote_partial_matmul import promote_partial_matmul
from flagmega.rules.ftt.fuse_gather_reduce_add_norm_apply import fuse_gather_reduce_add_norm_apply_rule as _ftt_fuse_gather_reduce_add_norm_apply_rule
from flagmega.rules.ntt.fuse_gather_reduce_add_norm_apply import fuse_gather_reduce_add_norm_apply_rule as _ntt_fuse_gather_reduce_add_norm_apply_rule
from flagmega.rules.ftt.fuse_gather_reduce_add_norm_apply import fuse_gather_reduce_add_norm_apply_rule
from flagmega.rules.ftt.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule as _ftt_fuse_gather_reduce_norm_apply_rule
from flagmega.rules.ntt.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule as _ntt_fuse_gather_reduce_norm_apply_rule
from flagmega.rules.ftt.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule
from flagmega.rules.ftt.fuse_gather_reduce_qkv_rope_with_cache import fuse_gather_reduce_qkv_rope_with_cache_rule as _ftt_fuse_gather_reduce_qkv_rope_with_cache_rule
from flagmega.rules.ntt.fuse_gather_reduce_qkv_rope_with_cache import fuse_gather_reduce_qkv_rope_with_cache_rule as _ntt_fuse_gather_reduce_qkv_rope_with_cache_rule
from flagmega.rules.ftt.fuse_gather_reduce_qkv_rope_with_cache import fuse_gather_reduce_qkv_rope_with_cache_rule


def fuse_distributed_ops(module, *, fusion_rules=(), allow_direct_qkv_linear=False):
    # Preserve the explicit BF16 boundary before generic fusion absorbs its
    # widening into an elementwise producer. A partial owner sum still needs
    # that boundary to prove that local fan-in is one before early rounding.
    fuse_gather_reduce_add_norm_apply_rule = _ntt_fuse_gather_reduce_add_norm_apply_rule if backend_for(module) == "ntt" else _ftt_fuse_gather_reduce_add_norm_apply_rule
    fuse_gather_reduce_norm_apply_rule = _ntt_fuse_gather_reduce_norm_apply_rule if backend_for(module) == "ntt" else _ftt_fuse_gather_reduce_norm_apply_rule
    if backend_for(module) == "ntt":
        qkv_rope_fusion_rule = _ntt_fuse_gather_reduce_qkv_rope_with_cache_rule(
            allow_direct_linear=allow_direct_qkv_linear)
    else:
        qkv_rope_fusion_rule = _ftt_fuse_gather_reduce_qkv_rope_with_cache_rule()
    module = fuse_materialized_reduction_rounding(module)
    module = promote_partial_matmul(module)
    rewritten = DataflowPass(
        "FuseDistributedOps",
        (qkv_rope_fusion_rule,
         fuse_gather_reduce_add_norm_apply_rule(), fuse_gather_reduce_norm_apply_rule(),
         *fusion_rules),
        rewrite_constants=False,
    ).run(module)
    # Promotion may introduce a typed narrowing combine. Private statistics
    # consume it above; other materialized users retain ordinary boxing and
    # per-field rounding before target pre/post-op fusion.
    from flagmega.rules.ftt.packed_qkv_parallel_linear_combine import lower_packed_qkv_parallel_linear_combine_rule as _ftt_lower_packed_qkv_parallel_linear_combine_rule
    from flagmega.rules.ntt.packed_qkv_parallel_linear_combine import lower_packed_qkv_parallel_linear_combine_rule as _ntt_lower_packed_qkv_parallel_linear_combine_rule
    from flagmega.rules.ftt.packed_qkv_parallel_linear_combine import lower_packed_qkv_parallel_linear_combine_rule
    lowered = DataflowPass("LowerQKVMaterializationRounding",
                           (lower_packed_qkv_parallel_linear_combine_rule(materialize_rounding=True),),
                           rewrite_constants=False).run(rewritten)
    if lowered is not rewritten and fusion_rules:
        lowered = DataflowPass("FuseQKVMaterializationRounding", fusion_rules,
                               rewrite_constants=False).run(lowered)
    rewritten = lowered
    return lower_sparse_experts(fuse_attention_gate(rewritten))
