"""Staged BF16 MegaMoE with a caller-owned DeepEP A3 buffer."""

import math

import torch

from .. import _C
from ..a3 import _group_spans, _m_grouped_product, dense, is_a3


_dense_nt = dense('nt')


def _expert_spans(handle, groups, rows, device):
    endpoints = handle.psum_num_recv_tokens_per_expert
    if endpoints.is_inference():
        return _group_spans(endpoints, groups, rows, device)
    key = (endpoints._version, groups, rows, device)
    cached = getattr(handle, '_deepgemm_expert_spans', None)
    if cached is not None and cached[0] is endpoints and cached[1] == key:
        return cached[2]
    spans = _group_spans(endpoints, groups, rows, device)
    handle._deepgemm_expert_spans = (endpoints, key, spans)
    return spans


def bf16_mega_moe(x, topk_idx, topk_weights, l1_weights, l2_weights, ep, *,
                  handle=None, shared_l1_weights=None, shared_l2_weights=None, activation_clamp=7.0):
    """Run BF16 dispatch, expert GEMMs, weighted SwiGLU and combine.

    Weights are in NT layout with gate rows before up rows. Each rank supplies
    its local experts. Pass the returned handle and set topk_idx to None to
    replay identical routing. Supply FP32 topk_weights on every call.
    Shared expert weights are optional matrices replicated on every rank.
    Each rank must call with the same expert configuration and cache mode.
    Returns the combined activation tensor and the dispatch handle.
    """
    if not is_a3():
        raise ValueError('BF16 MegaMoE requires an A3 device and a DeepEP A3 buffer')
    return _staged_bf16_mega_moe(x, topk_idx, topk_weights, l1_weights, l2_weights, ep, handle=handle,
                                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                                activation_clamp=activation_clamp)


def _staged_bf16_mega_moe(x, topk_idx, topk_weights, l1_weights, l2_weights, ep, *,
                          handle=None, shared_l1_weights=None, shared_l2_weights=None, activation_clamp=7.0):
    """Use the same staged BF16 implementation for cross-device controls."""
    import torch_npu
    from deep_ep.buffers.ep_a3 import EPBufferA3

    if not isinstance(ep, EPBufferA3):
        raise ValueError('Staged BF16 MegaMoE requires a DeepEP A3 buffer')
    if x.ndim != 2 or l1_weights.ndim != 3 or l2_weights.ndim != 3:
        raise ValueError('Expected a matrix X and rank-3 local expert weights')
    local_experts, hidden, intermediate = l2_weights.shape
    if l1_weights.shape != (local_experts, 2 * intermediate, hidden) or x.shape[1] != hidden:
        raise ValueError('Expert projection dimensions must match the activation and SwiGLU dimensions')
    weight_tensors = (l1_weights, l2_weights)
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError('Supply both shared expert projections together')
    if shared_l2_weights is not None:
        if (shared_l2_weights.ndim != 2 or shared_l2_weights.shape[0] != hidden or not shared_l2_weights.shape[1]
                or shared_l1_weights.shape != (2 * shared_l2_weights.shape[1], hidden)):
            raise ValueError('Shared expert projection dimensions do not match')
        weight_tensors += (shared_l1_weights, shared_l2_weights)
    if (not local_experts or not intermediate or not hidden or x.dtype != torch.bfloat16 or x.device.type != 'npu'
            or any(weight.device != x.device or weight.dtype != x.dtype for weight in weight_tensors)
            or topk_weights is None or not math.isfinite(activation_clamp) or activation_clamp <= 0):
        raise ValueError('BF16 MegaMoE requires valid BF16 operands and routing weights')

    num_experts = local_experts * ep.num_ranks
    alignment = _C.get_mk_alignment_for_contiguous_layout()
    fresh = handle is None
    if fresh and topk_idx is not None and topk_idx.is_inference():
        # An inference tensor has no version counter. Give the handle a
        # snapshot so recycling the caller's tensor cannot change its routing.
        with torch.inference_mode(False), torch.no_grad():
            topk_idx = topk_idx.clone()
    dispatched, _, route_weights, handle, _ = ep.dispatch(
        x, topk_idx=topk_idx, topk_weights=topk_weights, handle=handle,
        num_experts=num_experts, expert_alignment=alignment, do_expand=True, do_zero_padding=True)
    if fresh and torch.is_inference_mode_enabled():
        # DeepEP's caches rely on versioned metadata. Copy the new handle's
        # metadata without changing the caller's mode for the EP workspace.
        with torch.inference_mode(False), torch.no_grad():
            handle.psum_num_recv_tokens_per_expert = handle.psum_num_recv_tokens_per_expert.clone()
            if hasattr(handle, '_a3_shmem_layout'):
                handle.recv_src_metadata = handle.recv_src_metadata.clone()

    rows = dispatched.shape[0]
    l2 = x.new_empty((rows, hidden))
    if rows:
        spans = _expert_spans(handle, local_experts, rows, x.device)
        matmul = _C.aclnn_bf16_gemm_nt
        l1 = x.new_empty((rows, 2 * intermediate))
        _m_grouped_product(matmul, dispatched, l1_weights, l1, spans)
        activated = torch_npu.npu_clipped_swiglu(l1, alpha=1.0, limit=activation_clamp, bias=0.0, interleaved=False)
        weighted = (activated.float() * route_weights[:, None]).to(x.dtype)
        _m_grouped_product(matmul, weighted, l2_weights, l2, spans)

    shared = None
    if shared_l1_weights is not None:
        shared = torch.empty_like(x)
        if x.shape[0]:
            shared_l1 = x.new_empty((x.shape[0], shared_l1_weights.shape[0]))
            _dense_nt(x, shared_l1_weights, shared_l1)
            activated = torch_npu.npu_clipped_swiglu(
                shared_l1, alpha=1.0, limit=activation_clamp, bias=0.0, interleaved=False)
            _dense_nt(activated, shared_l2_weights, shared)
    combined, _, _ = ep.combine(l2, handle, bias=shared)
    return combined, handle
