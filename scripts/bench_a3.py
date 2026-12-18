"""Measure the README shape matrix using BF16 counterparts on Ascend A3."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm


DENSE = tuple(
    (m, n, k) for m in (128, 4096)
    for n, k in ((2112, 7168), (576, 7168), (24576, 1536), (32768, 512),
                 (7168, 16384), (4096, 7168), (7168, 2048))
)
GROUPED = tuple(
    (groups, rows, n, k) for groups, rows in ((4, 8192), (8, 4096))
    for n, k in ((6144, 7168), (7168, 3072), (4096, 4096), (4096, 2048))
)
MEGA = tuple(
    (experts, hidden, intermediate, tokens)
    for experts, token_counts in ((96, (64, 256)), (384, (4096, 16384)))
    for hidden, intermediate in ((5120, 2304), (7168, 3072))
    for tokens in token_counts
)
FAMILIES = ('dense', 'grouped', 'hc', 'mqa', 'mega')


def profile_forward(fn, directory, group):
    from torch_npu import profiler

    rank = group.rank() if group is not None else 0
    handler = profiler.tensorboard_trace_handler(str(directory), worker_name=f'rank{rank}')
    if group is not None:
        dist.barrier(group=group)
    torch.npu.synchronize()
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=handler,
        experimental_config=config,
    ) as trace:
        with torch.profiler.record_function('a3_benchmark_forward'):
            fn()
            torch.npu.synchronize()
        trace.step()


def sample(fn, args, group=None):
    for _ in range(args.warmups):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(args.iters):
        if group is not None:
            dist.barrier(group=group)
            torch.npu.synchronize()
        start = time.perf_counter_ns()
        fn()
        torch.npu.synchronize()
        times.append((time.perf_counter_ns() - start) / 1000)
    if group is not None:
        slowest = torch.tensor(times, device='npu', dtype=torch.float32)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
        times = slowest.tolist()
    p95 = torch.tensor(times, dtype=torch.float64, device='cpu').quantile(0.95).item()
    if args.profile_dir is not None:
        profile_forward(fn, args.profile_dir, group)
    return times, statistics.median(times), p95


def randn(*shape):
    return torch.randn(shape, device='npu', dtype=torch.bfloat16)


def relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    diff = (actual - expected).square().sum()
    return (diff / (actual.square().sum() + expected.square().sum()).clamp_min(1e-30)).item()


def check(actual, expected, limit=1e-4):
    error = relative_error(actual, expected)
    if not 0 <= error < limit:
        raise AssertionError(f'relative squared error {error} exceeds {limit}')
    return error


def dense(shape, layout, args):
    m, n, k = shape
    a, b = randn(m, k), randn(n, k)
    out = torch.empty((m, n), device='npu', dtype=a.dtype)
    lhs = a.T.contiguous() if layout[0] == 't' else a
    rhs = b if layout[1] == 't' else b.T.contiguous()
    op = getattr(deep_gemm, f'bf16_gemm_{layout}')

    def run():
        op(lhs, rhs, out)

    run()
    error = check(out, a.float() @ b.float().T)
    return error, 2 * m * n * k, sample(run, args)


def grouped(shape, layout, args):
    groups, rows, n, k = shape
    a, b = randn(groups * rows, k), randn(groups, n, k)
    out = torch.empty((groups * rows, n), device='npu', dtype=a.dtype)
    endpoints = torch.arange(1, groups + 1, device='npu', dtype=torch.int32) * rows
    weights = b if layout == 'nt' else b.transpose(1, 2).contiguous()
    op = getattr(deep_gemm, f'm_grouped_bf16_gemm_{layout}_contiguous')

    def run():
        op(a, weights, out, endpoints)

    run()
    error = max(check(out[i * rows:(i + 1) * rows], a[i * rows:(i + 1) * rows].float() @ b[i].float().T)
                for i in range(groups))
    return error, 2 * groups * rows * n * k, sample(run, args)


def hc(shape, args):
    m, n, k = shape
    a = randn(m, k)
    b = torch.randn((n, k), device='npu', dtype=torch.float32)
    out, sums = b.new_empty((m, n)), b.new_empty(m)

    def run():
        deep_gemm.tf32_hc_prenorm_gemm(a, b, out, sums)

    run()
    error = max(check(out, a.float() @ b.T, 1e-6), check(sums, a.float().square().sum(-1), 1e-6))
    return error, 2 * m * n * k, sample(run, args)


def mqa(shape, args):
    tokens, keys, heads, dim = shape
    q, kv, weights = randn(tokens, heads, dim), randn(keys, dim), randn(tokens, heads)

    def run():
        return deep_gemm.bf16_mqa_logits(q, kv, weights)

    actual = run()
    q_heads = q.float().transpose(0, 1).contiguous()
    errors = []
    for start in range(0, keys, 256):
        end = min(keys, start + 256)
        ref = (torch.matmul(q_heads, kv[start:end].float().T).relu_() * weights.float().T[:, :, None]).sum(0)
        errors.append(check(actual[:, start:end], ref))
    return max(errors), 2 * tokens * keys * heads * dim, sample(run, args)


def mega_reference(x, routes, weights, l1, l2, shared_l1, shared_l2, group):
    """Independently evaluate a first/last-token sample from every rank."""
    def gather(t):
        peers = [torch.empty_like(t) for _ in range(group.size())]
        dist.all_gather(peers, t.contiguous(), group=group)
        return torch.cat(peers)

    def activation(z):
        gate, up = z.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate.clamp(max=7)) * up.clamp(-7, 7)

    rows = torch.tensor([0, len(x) - 1], device=x.device)
    inp, ids, scores = gather(x[rows]), gather(routes[rows]), gather(weights[rows])
    contributions = torch.zeros((*ids.shape, x.shape[1]), dtype=x.dtype, device=x.device)
    begin = group.rank() * l1.shape[0]
    for expert in (ids[(ids >= begin) & (ids < begin + l1.shape[0])].unique().tolist()):
        sample_ids, slots = (ids == expert).nonzero(as_tuple=True)
        local = expert - begin
        l1_result = (inp[sample_ids].float() @ l1[local].float().T).to(x.dtype)
        activated = activation(l1_result.float()).to(x.dtype)
        weighted = (activated.float() * scores[sample_ids, slots, None]).to(x.dtype)
        contributions[sample_ids, slots] = (weighted.float() @ l2[local].float().T).to(x.dtype)
    # Exactly one rank provides each route. Accumulate in FP32 for the reference.
    ref = contributions.float().sum(1)
    dist.all_reduce(ref, group=group)
    shared_l1_output = (x[rows].float() @ shared_l1.float().T).to(x.dtype)
    shared = (activation(shared_l1_output.float()).to(x.dtype).float() @ shared_l2.float().T).to(x.dtype)
    return rows, ref[group.rank() * 2:group.rank() * 2 + 2] + shared.float()


def _max_across_ranks(value, device, group):
    result = torch.tensor([value], device=device, dtype=torch.float32)
    dist.all_reduce(result, op=dist.ReduceOp.MAX, group=group)
    return result.item()


def mega(shape, args, group):
    import deep_ep
    from deep_ep.buffers.ep_a3_fused import EPBufferA3Fused

    experts, hidden, intermediate, tokens = shape
    if experts % group.size():
        raise ValueError('Experts must divide evenly across the EP group')
    local_experts = experts // group.size()
    topk = 6
    x = randn(tokens, hidden)
    logits = torch.rand((tokens, experts), device='npu', dtype=torch.float32)
    weights, routes = logits.topk(topk)
    weights /= weights.sum(-1, keepdim=True)
    l1 = randn(local_experts, 2 * intermediate, hidden).mul_(hidden ** -0.5)
    l2 = randn(local_experts, hidden, intermediate).mul_(intermediate ** -0.5)
    shared_l1 = randn(2 * intermediate, hidden).mul_(hidden ** -0.5)
    shared_l2 = randn(hidden, intermediate).mul_(intermediate ** -0.5)
    ep = deep_ep.EPBuffer(group, num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=topk,
                          explicitly_destroy=True)

    def run(value, handle=None, route_weights=weights):
        return deep_gemm.bf16_mega_moe(
            value, routes if handle is None else None, route_weights, l1, l2, ep, handle=handle,
            shared_l1_weights=shared_l1, shared_l2_weights=shared_l2)

    try:
        actual, handle = run(x)
        is_fused = isinstance(ep, EPBufferA3Fused)
        fallback = is_fused and hasattr(handle, '_a3_hccl_plan')
        if args.require_shmem and _max_across_ranks(not is_fused or fallback, x.device, group):
            raise RuntimeError('MegaMoE benchmark requires a SHMEM dispatch handle')
        transport = ('hccl-fallback' if fallback else 'shmem') if is_fused else 'hccl'
        replay, _ = run(x, handle)
        rows, expected = mega_reference(x, routes, weights, l1, l2, shared_l1, shared_l2, group)
        original_error = relative_error(actual[rows], expected)
        changed_x, changed_weights = x.mul(0.5), weights.flip(-1)
        changed, _ = run(changed_x, handle, changed_weights)
        fresh, fresh_handle = run(changed_x, route_weights=changed_weights)
        if args.require_shmem and _max_across_ranks(hasattr(fresh_handle, '_a3_hccl_plan'), x.device, group):
            raise RuntimeError('MegaMoE fresh SHMEM dispatch fell back to HCCL')
        rows, expected = mega_reference(changed_x, routes, changed_weights, l1, l2, shared_l1, shared_l2, group)
        changed_error = relative_error(changed[rows], expected)
        error = _max_across_ranks(
            max(original_error, changed_error) if all(map(math.isfinite, (original_error, changed_error)))
            else float('inf'), x.device, group)
        if error >= 1e-4:
            raise AssertionError(f'MegaMoE relative squared error {error} exceeds 0.0001')
        if _max_across_ranks(not (torch.equal(actual, replay) and torch.equal(changed, fresh)), x.device, group):
            raise AssertionError('MegaMoE cached replay differs from fresh dispatch')
        if shape == MEGA[0]:
            # Reuse the caller's inference tensor while the handle keeps a
            # snapshot of the original routing.
            saved_routes = routes.clone()
            routes.fill_(-1)
            recycled, _ = run(x, handle)
            routes.copy_(saved_routes)
            if _max_across_ranks(not torch.equal(recycled, actual), x.device, group):
                raise AssertionError('MegaMoE replay changed after reusing the caller route tensor')
        timing = sample(lambda: run(x, handle), args, group)
        if transport == 'shmem':
            # Leave a replay queued on the current stream before reusing the
            # same workspace on another stream. Order only the input tensors
            # here; DeepEP must order workspace reuse itself.
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            last, _ = run(x, handle)
            with torch.npu.stream(stream):
                switched, _ = run(changed_x, handle, changed_weights)
            torch.npu.current_stream().wait_stream(stream)
            if _max_across_ranks(not torch.equal(switched, fresh), x.device, group):
                raise AssertionError('MegaMoE replay changed when switching streams')
        else:
            last, _ = run(x, handle)
        if _max_across_ranks(not torch.equal(last, actual), x.device, group):
            raise AssertionError('MegaMoE replay changed after timing')
        return error, 6 * group.size() * tokens * hidden * intermediate * (topk + 1), timing, transport
    finally:
        ep.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=FAMILIES)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--case-index', type=int)
    parser.add_argument('--require-shmem', action='store_true')
    parser.add_argument('--profile-dir', type=Path, help='Profile an extra forward pass for the selected case')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.iters <= 0:
        parser.error('warmups must be nonnegative and iters must be positive')
    if args.require_shmem and args.family != 'mega':
        parser.error('--require-shmem applies to MegaMoE')
    if args.profile_dir is not None and args.case_index is None:
        parser.error('--profile-dir requires --case-index')

    cases = {
        'dense': [(shape, layout) for shape in DENSE for layout in ('nt', 'nn', 'tn', 'tt')],
        'grouped': [(shape, layout) for shape in GROUPED for layout in ('nt', 'nn')],
        'hc': [((m, 24, 28672), None) for m in (13, 137, 512, 4096, 8192)],
        'mqa': [((m, 8192, 32, 128), original) for m in (4096, 256) for original in ('fp8', 'fp4')],
        'mega': [(shape, None) for shape in MEGA],
    }[args.family]
    if args.case_index is not None:
        if not 0 <= args.case_index < len(cases):
            parser.error('case-index is outside the selected family')
        cases = [cases[args.case_index]]

    group, rank = None, 0
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if args.family == 'mega':
        if int(os.environ.get('WORLD_SIZE', '1')) != 8 or int(os.environ.get('LOCAL_WORLD_SIZE', '1')) != 8:
            parser.error('Launch the MegaMoE benchmark with torchrun and eight processes on one node')
    elif 'LOCAL_RANK' in os.environ:
        parser.error('Launch only the MegaMoE benchmark with torchrun')
    torch_npu.npu.set_device(local_rank)
    if deep_gemm.get_npu_arch() != 2201:
        raise RuntimeError('This benchmark requires DAV-2201')
    if args.family == 'mega':
        dist.init_process_group('hccl', device_id=torch.device(f'npu:{local_rank}'))
        group, rank = dist.group.WORLD, dist.get_rank()

    results = []
    try:
        with torch.inference_mode():
            for shape, layout in cases:
                torch.manual_seed(2026 + rank)
                transport = None
                if args.family in ('dense', 'grouped'):
                    error, flops, timing = (dense if args.family == 'dense' else grouped)(shape, layout, args)
                elif args.family == 'mega':
                    error, flops, timing, transport = mega(shape, args, group)
                else:
                    error, flops, timing = (hc if args.family == 'hc' else mqa)(shape, args)
                times, median, p95 = timing
                result = dict(family=args.family, shape=shape, input_dtype='bf16', samples_us=times,
                              median_us=median, p95_us=p95, tflops=flops / median / 1e6,
                              relative_squared_error=error, status='PASS')
                result['output_dtype'] = 'fp32' if args.family in ('hc', 'mqa') else 'bf16'
                if args.family == 'mqa':
                    result['readme_format'] = layout
                elif transport:
                    result['transport'] = transport
                else:
                    result['layout'] = layout
                if rank == 0:
                    results.append(result)
                    print(json.dumps(result), flush=True)
        if rank == 0:
            args.output.write_text(json.dumps(results, indent=2) + '\n')
    finally:
        if group is not None:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
