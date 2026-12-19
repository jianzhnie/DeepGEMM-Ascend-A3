"""DAV-2201 GEMM and attention implementations backed by CANN 9.1."""

from functools import wraps
from operator import index

import torch

from . import _C


def is_a3():
    return _C.get_npu_arch() == 2201


def dispatch(native, a3, *, name=None):
    @wraps(native)
    def run(*args, **kwargs):
        return (a3 if is_a3() else native)(*args, **kwargs)

    # Resolve Python wrappers by their public name, including pybind aliases.
    run.__module__ = __package__
    run.__name__ = run.__qualname__ = name or native.__name__
    return run


def require_a5(native, *, name):
    def unavailable(*args, **kwargs):
        raise NotImplementedError(f'{name} requires the A5 kernel backend')
    return dispatch(native, unavailable, name=name)


def _check_output(out, *inputs):
    if out.device.type != 'npu':
        raise ValueError('A3 GEMM requires tensors on an NPU')
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError('A3 GEMM output must be BF16 or FP32')
    if any(tensor.device != out.device or tensor.dtype != torch.bfloat16 for tensor in inputs):
        raise ValueError('A3 GEMM requires BF16 operands on the output device')


def _check_epilogue(epilogue):
    if epilogue is not None and not isinstance(epilogue, _C.epilogue.Identity):
        raise NotImplementedError('This A3 GEMM supports the Identity epilogue')


def _shares_storage(out, *inputs):
    address = out.untyped_storage().data_ptr()
    return address != 0 and any(tensor.untyped_storage().data_ptr() == address for tensor in inputs)


def _product(op, a, b, out, c=None, alpha=None):
    if out.numel() == 0:
        return
    direct = c is None and alpha is None and out.is_contiguous() and not _shares_storage(out, a, b)
    result = out if direct else out.new_empty(out.shape, dtype=torch.float32)
    op(a, b, result)
    if alpha is not None:
        result.mul_(alpha)
    if c is not None:
        result.add_(c)
    if not direct:
        out.copy_(result)


def dense(layout):
    op = getattr(_C, f'aclnn_bf16_gemm_{layout}')

    def run(a, b, d, c=None, compiled_dims='nk', alpha=None, epilogue=None):
        if _C.get_dry_run():
            return
        _check_output(d, a, b)
        if isinstance(epilogue, _C.epilogue.Alpha):
            if alpha is not None:
                raise ValueError('Specify alpha or an Alpha epilogue')
            alpha = epilogue.value
        else:
            _check_epilogue(epilogue)
            if alpha is not None and epilogue is not None:
                raise ValueError('Specify alpha or the epilogue')
        if a.ndim != 2 or b.ndim != 2 or d.ndim != 2:
            raise ValueError('Dense GEMM operands must be matrices')
        m, k = a.shape if layout[0] == 'n' else reversed(a.shape)
        n, rhs_k = b.shape if layout[1] == 't' else reversed(b.shape)
        if k != rhs_k or d.shape != (m, n):
            raise ValueError('Dense GEMM dimensions do not match')
        aliases_output = False
        if c is not None:
            aliases_output = c.shape == d.shape and c.data_ptr() == d.data_ptr() and c.stride() == d.stride()
            if c.dtype != d.dtype or c.device != d.device or (
                    not aliases_output and (c.shape != (1, d.shape[1]) or not c.is_contiguous())):
                raise ValueError('C must alias D or be a contiguous [1, N] bias on the output device')
            if alpha is not None and not aliases_output:
                raise RuntimeError('alpha and bias cannot be used together')
        if k == 0:
            if c is None:
                d.zero_()
            elif not aliases_output:
                d.copy_(c)
            return
        _product(op, a, b, d, c, alpha)

    return run


def _group_spans(layout, groups, capacity, device):
    if (layout.shape != (groups,) or layout.dtype != torch.int32
            or layout.device != device or not layout.is_contiguous()):
        raise ValueError('Grouped GEMM endpoints must be a contiguous int32 vector on the output device')
    alignment = _C.get_mk_alignment_for_contiguous_layout()
    spans = []
    start = 0
    for end in layout.tolist():
        if not start <= end <= capacity:
            raise ValueError('Grouped GEMM endpoints must describe spans within the padded operand')
        spans.append((start, end))
        start = (end + alignment - 1) // alignment * alignment
    return spans


def _m_grouped_product(op, a, b, d, spans):
    cursor = 0
    for group, (start, end) in enumerate(spans):
        if cursor < start:
            d[cursor:start].zero_()
        if start < end:
            _product(op, a[start:end], b[group], d[start:end])
        cursor = end
    if cursor < d.shape[0]:
        d[cursor:].zero_()


def m_grouped(layout):
    op = getattr(_C, f'aclnn_bf16_gemm_{layout}')

    def run(a, b, d, grouped_layout, compiled_dims='nk', use_psum_layout=True,
            ensure_zero_padding=True, expected_m_for_psum_layout=None, epilogue=None):
        if _C.get_dry_run():
            return
        _check_epilogue(epilogue)
        _check_output(d, a, b)
        if not use_psum_layout:
            raise NotImplementedError('A3 M-grouped GEMM requires padded prefix-sum endpoints')
        if a.ndim != 2 or b.ndim != 3 or d.ndim != 2:
            raise ValueError('Expected matrix A and D and rank-3 grouped weights')
        n, k = b.shape[1:] if layout == 'nt' else (b.shape[2], b.shape[1])
        if a.shape[1] != k or d.shape != (a.shape[0], n):
            raise ValueError('M-grouped GEMM dimensions do not match')
        if _shares_storage(d, a, b):
            raise ValueError('M-grouped output must not share operand storage')
        spans = _group_spans(grouped_layout, b.shape[0], a.shape[0], d.device)
        _m_grouped_product(op, a, b, d, spans)

    return run


def k_grouped(a, b, d, ks_cpu, grouped_layout, c=None, compiled_dims='mn',
              use_psum_layout=True, epilogue=None):
    if _C.get_dry_run():
        return
    _check_epilogue(epilogue)
    _check_output(d, a, b)
    if not use_psum_layout:
        raise NotImplementedError('A3 K-grouped GEMM requires padded prefix-sum endpoints')
    if a.ndim != 2 or b.ndim != 2 or d.ndim != 3:
        raise ValueError('Expected A[K, M], B[K, N], D[G, M, N]')
    if a.shape[0] != b.shape[0] or d.shape[1:] != (a.shape[1], b.shape[1]):
        raise ValueError('K-grouped GEMM dimensions do not match')
    if c is not None and (c.shape != d.shape or c.device != d.device or c.dtype != d.dtype):
        raise ValueError('C must match the output shape, device and dtype')
    if _shares_storage(d, a, b):
        raise ValueError('K-grouped output must not share operand storage')
    shares_output_storage = c is not None and _shares_storage(d, c)
    if shares_output_storage and (c.data_ptr() != d.data_ptr() or c.stride() != d.stride()):
        raise ValueError('K-grouped C must match D exactly when sharing storage')
    for group, (start, end) in enumerate(_group_spans(grouped_layout, d.shape[0], a.shape[0], d.device)):
        if start < end:
            _product(_C.aclnn_bf16_gemm_tn, a[start:end], b[start:end], d[group],
                     None if c is None else c[group])
        elif c is None:
            d[group].zero_()
        elif not shares_output_storage:
            d[group].copy_(c[group])


def einsum(expr, a, b, d, c=None, use_cublaslt=False, epilogue=None):
    if _C.get_dry_run():
        return
    _check_epilogue(epilogue)
    _check_output(d, a, b)
    if use_cublaslt or expr not in ('bhr,hdr->bhd', 'bhd,hdr->bhr', 'bhd,bhr->hdr'):
        raise NotImplementedError('A3 einsum supports the three DeepGEMM BF16 contractions')
    if a.ndim != 3 or b.ndim != 3 or d.ndim != 3:
        raise ValueError('A3 einsum requires rank-3 operands and output')
    inputs, output = expr.split('->')
    lhs, rhs = inputs.split(',')
    sizes = dict(zip(lhs, a.shape))
    for axis, size in zip(rhs, b.shape):
        if sizes.setdefault(axis, size) != size:
            raise ValueError('Einsum input dimensions must agree')
    if d.shape != tuple(sizes[axis] for axis in output):
        raise ValueError('Einsum D must match the result shape')
    if c is not None and (c.shape != d.shape or c.device != d.device or c.dtype != d.dtype):
        raise ValueError('Einsum C must match D')
    result = torch.einsum(expr, a.float(), b.float())
    d.copy_(result if c is None else result.add_(c))


def hc_prenorm(a, b, d, sqr_sum, num_splits=None):
    if _C.get_dry_run():
        return
    if (a.ndim != 2 or b.ndim != 2 or a.dtype not in (torch.bfloat16, torch.float32)
            or b.dtype != torch.float32 or d.dtype != torch.float32 or sqr_sum.dtype != torch.float32):
        raise ValueError('HC prenorm requires BF16/FP32 input and FP32 weights and outputs')
    m, k = a.shape
    n = b.shape[0]
    splits = 1 if num_splits is None else index(num_splits)
    if b.shape[1] != k or k == 0 or k % 256 or not 1 <= splits <= min(k // 256, _C.get_num_sms()):
        raise ValueError('HC prenorm requires matching K in 256-element blocks and a valid split count')
    shape = (m,) if num_splits is None else (splits, m)
    if sqr_sum.shape != shape or d.shape != (*shape, n):
        raise ValueError('HC prenorm output shapes must match the split count')
    if a.device.type != 'npu' or any(tensor.device != a.device for tensor in (b, d, sqr_sum)):
        raise ValueError('HC prenorm requires all tensors on the same NPU')
    if _shares_storage(d, a, b, sqr_sum) or _shares_storage(sqr_sum, a, b):
        raise ValueError('HC prenorm output storage must be separate from inputs and other outputs')
    if m == 0:
        return
    if num_splits is None:
        d, sqr_sum = d.unsqueeze(0), sqr_sum.unsqueeze(0)
    blocks, extra = divmod(k // 256, splits)
    start = 0
    for split in range(splits):
        end = start + (blocks + (split < extra)) * 256
        x = a[:, start:end]
        torch.mm(x.float(), b[:, start:end].T, out=d[split])
        # Reduce with FP32 accumulation without materializing the squared matrix.
        sums = sqr_sum[split]
        torch.linalg.vector_norm(x, dim=-1, dtype=torch.float32, out=sums)
        sums.square_()
        start = end


def bf16_mqa_logits(q, kv, weights, *, kv_chunk_size=None):
    """Dense MQA with shared keys and FP32 head-weighted accumulation."""
    if (q.ndim != 3 or kv.ndim != 2 or q.shape[2] != kv.shape[1] or weights.shape != q.shape[:2]
            or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16
            or weights.dtype not in (torch.bfloat16, torch.float32)
            or kv.device != q.device or weights.device != q.device):
        raise ValueError('Expected BF16 Q[T,H,D], BF16 KV[S,D] and floating weights[T,H]')
    if kv_chunk_size is not None:
        kv_chunk_size = index(kv_chunk_size)
        if kv_chunk_size <= 0:
            raise ValueError('kv_chunk_size must be positive')
    tokens, heads, dim = q.shape
    result = torch.empty((tokens, kv.shape[0]), dtype=torch.float32, device=q.device)
    if result.numel() == 0:
        return result
    if heads == 0:
        return result.zero_()
    use_bmm = (q.device.type == 'npu' and weights.dtype == torch.bfloat16
               and not (torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad or weights.requires_grad))
               and hasattr(torch.ops.aten.bmm, 'dtype')
               and torch._C._dispatch_has_kernel_for_dispatch_key('aten::bmm.dtype', 'PrivateUse1'))
    if kv_chunk_size is None:
        query_rows = tokens * heads
        blocks = (1 << 17) // query_rows
        kv_chunk_size = 256 * min(16, max(1, blocks))
        if not use_bmm and q.device.type == 'npu' and query_rows >= 1 << 17 and kv.shape[0] >= 1024:
            # Keep the FP32 vector reduction's score tile smaller for prefill.
            kv_chunk_size = 128
    queries = q.reshape(tokens * heads, dim)
    weights = weights.unsqueeze(1) if use_bmm else weights.float().unsqueeze(-1)
    for start in range(0, kv.shape[0], kv_chunk_size):
        end = min(start + kv_chunk_size, kv.shape[0])
        scores = torch.mm(queries, kv[start:end].T).reshape(tokens, heads, end - start).relu_()
        if use_bmm:
            # Contract the head dimension directly with FP32 accumulation.
            logits = torch.bmm(weights, scores, out_dtype=torch.float32).squeeze(1)
        else:
            logits = scores.float().mul_(weights).sum(dim=1)
        result[:, start:end] = logits
    return result
