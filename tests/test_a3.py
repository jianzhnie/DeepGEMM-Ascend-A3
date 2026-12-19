"""Exercise A3-specific contracts with the installed DeepGEMM extension."""

import pickle

import pytest
import torch
import torch_npu

import deep_gemm


@pytest.fixture(scope='module', autouse=True)
def a3_device():
    if not torch_npu.npu.is_available():
        pytest.skip('requires an Ascend NPU')
    torch_npu.npu.set_device(0)
    if deep_gemm.get_npu_arch() != 2201:
        pytest.skip('requires DAV-2201')


def bf16(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device='npu')


def test_dense_bias_alpha_and_empty_k():
    a, b = bf16(13, 33), bf16(17, 33)
    out = torch.empty((13, 17), dtype=torch.float32, device='npu')
    bias = torch.randn((1, 17), device='npu', dtype=out.dtype)
    ref = a.float() @ b.float().T
    deep_gemm.bf16_gemm_nt(a, b, out, c=bias)
    torch.testing.assert_close(out, ref + bias, atol=2e-4, rtol=2e-4)
    with pytest.raises(RuntimeError, match='alpha and bias cannot be used together'):
        deep_gemm.bf16_gemm_nt(a, b, out, c=bias, alpha=0.5)
    deep_gemm.bf16_gemm_nt(a, b, out, c=out, epilogue=deep_gemm.epilogue.Alpha(0.5))
    torch.testing.assert_close(out, 1.5 * ref + bias, atol=2e-4, rtol=2e-4)
    deep_gemm.bf16_gemm_nt(a[:, :0], b[:, :0], out, c=bias)
    torch.testing.assert_close(out, bias.expand_as(out), atol=0, rtol=0)
    deep_gemm.bf16_gemm_nt(a[:, :0], b[:, :0], out, alpha=float('nan'))
    assert not out.count_nonzero()


@pytest.mark.parametrize('shape', ((6, 19), (3, 6, 19)))
def test_batched_syrk_and_empty_k(shape):
    a = bf16(*shape)
    d = a.new_full((*shape[:-1], shape[-2]), float('nan'))
    deep_gemm.batched_syrk(a, d)
    torch.testing.assert_close(d, (a.float() @ a.float().mT).to(a.dtype))
    deep_gemm.batched_syrk(a[..., :0], d)
    assert not d.count_nonzero()


def test_m_grouped_zero_padding_and_invalid_endpoint():
    a, b = bf16(768, 32), bf16(3, 16, 32)
    out = torch.full((768, 16), float('nan'), device='npu', dtype=torch.bfloat16)
    endpoints = torch.tensor([3, 256, 513], device='npu', dtype=torch.int32)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, out, endpoints)
    torch.testing.assert_close(out[:3], a[:3] @ b[0].T)
    torch.testing.assert_close(out[256:513], a[256:513] @ b[2].T)
    assert not out[3:256].count_nonzero() and not out[513:].count_nonzero()
    saved = out.clone()
    endpoints[-1] = 800
    with pytest.raises(ValueError, match='endpoints'):
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, out, endpoints)
    torch.testing.assert_close(out, saved, atol=0, rtol=0)


def test_k_grouped_empty_shard_accumulation():
    a, b = bf16(512, 16), bf16(512, 24)
    out = torch.randn((2, 16, 24), device='npu', dtype=torch.float32)
    out[1, 0, 0] = -0.0
    expected = out.clone()
    expected[0].add_(a[:17].float().T @ b[:17].float())
    endpoints = torch.tensor([17, 256], device='npu', dtype=torch.int32)
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(a, b, out, [256, 0], endpoints, c=out)
    torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
    assert torch.equal(out[1].view(torch.int32), expected[1].view(torch.int32))


def test_grouped_empty_operands():
    endpoints = torch.zeros(1, device='npu', dtype=torch.int32)
    a, b, out = bf16(0, 32), bf16(1, 16, 32), bf16(0, 16)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, out, endpoints)
    assert out.shape == (0, 16)

    a, b, out = bf16(0, 16), bf16(0, 24), bf16(1, 16, 24)
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(a, b, out, [0], endpoints)
    assert not out.count_nonzero()


def test_mega_expert_spans_follow_endpoint_changes():
    from types import SimpleNamespace
    from deep_gemm.mega.a3 import _expert_spans

    endpoints = torch.tensor([3, 260], device='npu', dtype=torch.int32)
    handle = SimpleNamespace(psum_num_recv_tokens_per_expert=endpoints)
    first = _expert_spans(handle, 2, 512, endpoints.device)
    assert first == [(0, 3), (256, 260)]
    assert _expert_spans(handle, 2, 512, endpoints.device) is first
    endpoints[1] = 264
    assert _expert_spans(handle, 2, 512, endpoints.device) == [(0, 3), (256, 264)]
    replacement = endpoints.clone()
    replacement[0] = 5
    assert replacement._version == endpoints._version
    handle.psum_num_recv_tokens_per_expert = replacement
    assert _expert_spans(handle, 2, 512, endpoints.device) == [(0, 5), (256, 264)]
    with pytest.raises(ValueError, match='endpoints'):
        _expert_spans(handle, 2, 260, endpoints.device)
    with torch.inference_mode():
        handle.psum_num_recv_tokens_per_expert = replacement.clone()
        inference_endpoints = handle.psum_num_recv_tokens_per_expert
        assert _expert_spans(handle, 2, 512, endpoints.device) == [(0, 5), (256, 264)]
        inference_endpoints[1] = 272
        assert _expert_spans(handle, 2, 512, endpoints.device) == [(0, 5), (256, 272)]


def test_dense_uses_tensor_device():
    if torch_npu.npu.device_count() < 2:
        pytest.skip('requires two visible NPUs')
    with torch_npu.npu.device(1):
        a, b = bf16(16, 32), bf16(24, 32)
        out = torch.empty((16, 24), dtype=torch.bfloat16, device=a.device)
    assert torch_npu.npu.current_device() == 0
    deep_gemm.bf16_gemm_nt(a, b, out)
    assert torch_npu.npu.current_device() == 0
    torch.testing.assert_close(out, a @ b.T)


def test_hc_split_and_bf16_einsum():
    a = bf16(7, 768)
    b, out, sums = (torch.empty(shape, device='npu', dtype=torch.float32)
                    for shape in ((24, 768), (2, 7, 24), (2, 7)))
    b.normal_()
    deep_gemm.tf32_hc_prenorm_gemm(a, b, out, sums, num_splits=2)
    torch.testing.assert_close(out.sum(0), a.float() @ b.T, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(sums.sum(0), a.float().square().sum(-1))
    with pytest.raises(TypeError, match='integer'):
        deep_gemm.tf32_hc_prenorm_gemm(a, b, out, sums, num_splits=2.0)
    x, y = bf16(4, 5, 16), bf16(5, 7, 16)
    z = torch.zeros((4, 5, 7), dtype=torch.float32, device='npu')
    deep_gemm.einsum('bhr,hdr->bhd', x, y, z)
    torch.testing.assert_close(z, torch.einsum('bhr,hdr->bhd', x.float(), y.float()))
    with pytest.raises(ValueError, match='input dimensions must agree'):
        deep_gemm.einsum('bhr,hdr->bhd', x, y[:1], z)


@pytest.mark.parametrize('weight_dtype', (torch.bfloat16, torch.float32))
def test_bf16_mqa_tail_chunk_and_empty_keys(weight_dtype):
    q, kv = bf16(4, 3, 16), bf16(7, 16)
    weights = torch.randn((4, 3), device='npu', dtype=weight_dtype)
    expected_scores = torch.einsum('thd,sd->ths', q.cpu().float(), kv.cpu().float()).bfloat16().float()
    expected = (expected_scores.relu() * weights.cpu().float().unsqueeze(-1)).sum(1)
    actual = deep_gemm.bf16_mqa_logits(q, kv, weights, kv_chunk_size=4)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(deep_gemm.bf16_mqa_logits(q, kv, weights), actual)
    assert deep_gemm.bf16_mqa_logits(q, kv[:0], weights).shape == (4, 0)
    assert not deep_gemm.bf16_mqa_logits(q[:, :0], kv, weights[:, :0]).count_nonzero()
    with pytest.raises(TypeError, match='integer'):
        deep_gemm.bf16_mqa_logits(q, kv[:0], weights, kv_chunk_size=2.0)


def test_bf16_mqa_preserves_head_product_precision():
    # The BF16 products cancel exactly if the first product is rounded before
    # accumulation. The FP32 residual must survive in the public output.
    q = torch.tensor([[[1.0078125], [1.015625], [-2.0]]], dtype=torch.bfloat16, device='npu')
    kv = torch.ones((5, 1), dtype=q.dtype, device=q.device)
    weights = torch.tensor([[1.0078125, -1.0, 1.0]], dtype=q.dtype, device=q.device)
    actual = deep_gemm.bf16_mqa_logits(q, kv, weights, kv_chunk_size=3)
    expected = torch.full((1, 5), 2.0 ** -14, dtype=torch.float32, device=q.device)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    fp32_weights = weights.float()
    fp32_weights[0, 1] += 2.0 ** -15
    expected += 1.015625 * 2.0 ** -15
    torch.testing.assert_close(
        deep_gemm.bf16_mqa_logits(q, kv, fp32_weights, kv_chunk_size=3), expected, atol=0, rtol=0)


def test_bf16_mqa_uses_autograd_for_bf16_weights():
    q = torch.tensor([[[1, 2], [-3, 1]]], device='npu', dtype=torch.bfloat16, requires_grad=True)
    kv = q.new_tensor([[1, 1], [2, 1], [4, -1]], requires_grad=True)
    weights = q.new_tensor([[0.5, 0.25]], requires_grad=True)
    result = deep_gemm.bf16_mqa_logits(q, kv, weights, kv_chunk_size=2)
    dq, dkv, dw = torch.autograd.grad(result.sum(), (q, kv, weights))
    torch.testing.assert_close(dq, q.new_tensor([[[3.5, 0.5], [0, 0]]]), atol=0, rtol=0)
    torch.testing.assert_close(dkv, q.new_tensor([[0.5, 1]]).expand_as(kv), atol=0, rtol=0)
    torch.testing.assert_close(dw, q.new_tensor([[9, 0]]), atol=0, rtol=0)


def test_low_precision_dispatch_stops_before_jit():
    with pytest.raises(NotImplementedError, match='fp8_gemm_nt requires the A5'):
        deep_gemm.fp8_gemm_nt(None, None, None)


def test_public_dispatch_uses_exported_names():
    for name in ('bf16_gemm_nt', 'fp8_gemm_nt', 'fp8_fp4_gemm_nt'):
        function = getattr(deep_gemm, name)
        assert function.__name__ == name
        assert pickle.loads(pickle.dumps(function)) is function
