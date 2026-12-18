"""Run matched DeepGEMM controls on 910C and 950DT."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import sys

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm
from deep_gemm import a3
from deep_gemm.mega.a3 import _staged_bf16_mega_moe
from bench_a3 import check, mega_reference, relative_error, sample


CASES = {
    'dense': ((128, 2112, 7168), (4096, 7168, 16384)),
    'grouped': ((4, 8192, 4096, 2048),),
    'hc': ((137, 24, 28672), (8192, 24, 28672)),
    'mqa': ((256, 8192, 32, 128), (4096, 8192, 32, 128)),
    'mega': ((96, 5120, 2304, 256), (384, 7168, 3072, 16384)),
}
BASELINE = {
    'dense': 'aclnn-bf16-nt',
    'grouped': 'per-group-aclnn-bf16-nt',
    'hc': 'bf16-input-fp32-matmul-and-norm',
    'mqa': 'dense-bf16-full-range',
    'mega': 'staged-bf16-hccl-cached',
}
NATIVE = {
    'dense': 'native-fp8-fp8',
    'grouped': 'native-fp8-fp4-grouped',
    'hc': 'native-fused-hc-bf16-input',
    'mqa': 'native-fp8-full-range',
    'mega': 'native-fused-fp8-fp4',
}
NATIVE_BF16 = {'dense': 'native-bf16-nt', 'grouped': 'native-bf16-grouped-nt'}


class Inputs:
    def __init__(self, rank):
        self.generator = torch.Generator(device='cpu').manual_seed(2026 + rank)
        self.digest = hashlib.sha256()

    def to_npu(self, tensor):
        tensor = tensor.contiguous()
        self.digest.update(memoryview(tensor.view(torch.uint8).numpy()))
        return tensor.npu()

    def normal(self, shape, dtype=torch.bfloat16):
        return self.to_npu(torch.randn(shape, generator=self.generator, dtype=dtype))

    def representable(self, shape):
        # These dyadic values are exact in BF16 and in the scaled FP4/FP8 inputs.
        values = torch.randint(-3, 4, shape, generator=self.generator, dtype=torch.int8)
        scale = 2.0 ** -((shape[-1] - 1).bit_length() // 2)
        return self.to_npu(values.to(torch.bfloat16).mul_(scale))


def stats(times):
    return {
        'samples_us': times,
        'median_us': statistics.median(times),
        'p95_us': torch.tensor(times, dtype=torch.float64).quantile(0.95).item(),
    }


def measure(fn, args, group):
    wall, _, _ = sample(fn, args, group)
    # Time the current stream separately to keep event instrumentation out of
    # the wall-clock samples. A stream interval can include submission gaps.
    for _ in range(args.warmups):
        fn()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.synchronize()
    stream = []
    for _ in range(args.iters):
        if group is not None:
            dist.barrier(group=group)
            torch.npu.synchronize()
        start.record()
        fn()
        end.record()
        end.synchronize()
        stream.append(start.elapsed_time(end) * 1000)
    if group is not None:
        slowest = torch.tensor(stream, device='npu', dtype=torch.float32)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
        stream = slowest.tolist()
    return {'wall': stats(wall), 'stream': stats(stream)}


def quantize_gemm(x, fp4=False):
    from generators import quantize_with_major

    dtype = torch.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn
    return quantize_with_major(x, [1] * (x.ndim - 1) + [32], dtype, x.ndim - 1)


def dense(shape, inputs, mode):
    m, n, k = shape
    a, b = inputs.normal((m, k)), inputs.normal((n, k))
    d = a.new_empty((m, n))
    if mode == 'native':
        qa, a = quantize_gemm(a)
        qb, b = quantize_gemm(b)

        def forward():
            deep_gemm.fp8_fp4_gemm_nt(qa, qb, d, recipe=(1, 1, 32))
    else:
        op = deep_gemm.bf16_gemm_nt if mode == 'native-bf16' else deep_gemm.aclnn_bf16_gemm_nt

        def forward():
            op(a, b, d)

    forward()
    return forward, check(d, a.float() @ b.float().T), {'rows': m}


def grouped(shape, inputs, mode):
    groups, m, n, k = shape
    a, b = inputs.normal((groups * m, k)), inputs.normal((groups, n, k))
    d = a.new_empty((groups * m, n))
    layout = torch.arange(1, groups + 1, device='npu', dtype=torch.int32) * m
    if mode == 'native':
        qa, a = quantize_gemm(a)
        qb, b = quantize_gemm(b, fp4=True)

        def forward():
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(qa, qb, d, layout, recipe=(1, 1, 32))
    else:
        op = deep_gemm.m_grouped_bf16_gemm_nt_contiguous if mode == 'native-bf16' else a3.m_grouped('nt')

        def forward():
            op(a, b, d, layout)

    forward()
    error = max(check(d[i * m:(i + 1) * m], a[i * m:(i + 1) * m].float() @ b[i].float().T) for i in range(groups))
    return forward, error, {'rows': groups * m}


def hc(shape, inputs, mode):
    m, n, k = shape
    a, b = inputs.normal((m, k)), inputs.normal((n, k), torch.float32)
    d, sums = b.new_empty((m, n)), b.new_empty(m)
    op = deep_gemm.tf32_hc_prenorm_gemm if mode == 'native' else a3.hc_prenorm

    def forward():
        op(a, b, d, sums)

    forward()
    error = max(check(d, a.float() @ b.T, 1e-6), check(sums, a.float().square().sum(-1), 1e-6))
    return forward, error, {'rows': m}


def mqa(shape, inputs, mode):
    queries, keys, heads, dim = shape
    q = inputs.normal((queries, heads, dim))
    kv = inputs.normal((keys, dim))
    weights = inputs.normal((queries, heads))
    if mode == 'native':
        from test_attention import quantize_mqa_tensor

        qdata, qscale, q = quantize_mqa_tensor(q, use_fp4=False)
        kdata, kscale, kv = quantize_mqa_tensor(kv, use_fp4=False)
        first = torch.zeros(queries, device='npu', dtype=torch.int32)
        last = torch.full_like(first, keys)

        def forward():
            return deep_gemm.fp8_fp4_mqa_logits((qdata, qscale), (kdata, kscale), weights, first, last, keys)
    else:
        def forward():
            return a3.bf16_mqa_logits(q, kv, weights).to(torch.bfloat16)

    actual = forward()
    assert actual.shape == (queries, keys) and actual.dtype == torch.bfloat16
    q_heads = q.float().transpose(0, 1).contiguous()
    scores = []
    for start in range(0, keys, 256):
        end = min(start + 256, keys)
        expected = (torch.matmul(q_heads, kv[start:end].float().T).relu_() * weights.float().T[:, :, None]).sum(0)
        scores.append(check(actual[:, start:end], expected.to(torch.bfloat16), 5e-4))
    return forward, max(scores), {'queries': queries, 'keys_per_query': keys, 'query_key_pairs': queries * keys}


def pack_mx(tensor, fp4=False):
    from test_attention import quantize_mqa_tensor

    flat = tensor.flatten(0, -2)
    data, scales = zip(*(quantize_mqa_tensor(rows, use_fp4=fp4)[:2] for rows in flat.split(2048)))
    return tuple(torch.cat(parts).reshape(*tensor.shape[:-1], -1) for parts in (data, scales))


def mega(shape, inputs, native, args, group):
    from deep_ep.buffers.ep_a3 import EPBufferA3

    experts, hidden, intermediate, tokens = shape
    local = experts // group.size()
    topk = 6
    x = inputs.representable((tokens, hidden))
    route_scores = torch.randn((tokens, experts), generator=inputs.generator)
    weights, routes = route_scores.topk(topk)
    routes = inputs.to_npu(routes)
    weights = inputs.to_npu(weights.softmax(-1))
    l1 = inputs.representable((local, 2 * intermediate, hidden))
    l2 = inputs.representable((local, hidden, intermediate))
    shared_l1 = inputs.representable((2 * intermediate, hidden))
    shared_l2 = inputs.representable((hidden, intermediate))
    if native:
        buffer = deep_gemm.SymmBuffer(group, experts, tokens, topk, hidden, intermediate, num_shared_experts=1)
        xdata, xscale = pack_mx(x)
        buffer.x[:tokens].copy_(xdata)
        buffer.x_sf[:tokens].copy_(xscale)
        buffer.topk_idx[:tokens].copy_(routes)
        buffer.topk_weights[:tokens].copy_(weights)
        packed_l1, packed_l2 = deep_gemm.transform_weights_for_mega_moe(pack_mx(l1, fp4=True), pack_mx(l2, fp4=True))
        packed_s1, packed_s2 = deep_gemm.transform_weights_for_mega_moe(pack_mx(shared_l1), pack_mx(shared_l2))

        def forward():
            deep_gemm.fp8_fp4_mega_moe(out, packed_l1, packed_l2, buffer,
                                      shared_l1_weights=packed_s1, shared_l2_weights=packed_s2)
            return out

        out = torch.empty_like(x)
    else:
        buffer_type = EPBufferA3
        if args.mega_backend == 'shmem':
            from deep_ep.buffers.ep_a3_fused import EPBufferA3Fused

            buffer_type = EPBufferA3Fused
        buffer = buffer_type(group, num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=topk,
                             explicitly_destroy=True)

        def run(indices, handle=None):
            return _staged_bf16_mega_moe(x, indices, weights, l1, l2, buffer, handle=handle,
                                        shared_l1_weights=shared_l1, shared_l2_weights=shared_l2)

        def forward():
            return run(None, handle)[0]

    try:
        if not native:
            fresh, handle = run(routes)
            if args.mega_backend == 'shmem':
                fallback = torch.tensor([hasattr(handle, '_a3_hccl_plan')], device='npu', dtype=torch.int32)
                dist.all_reduce(fallback, op=dist.ReduceOp.MAX, group=group)
                if fallback.item():
                    raise RuntimeError('The SHMEM benchmark fell back to HCCL')
        actual = forward()
        rows, expected = mega_reference(x, routes, weights, l1, l2, shared_l1, shared_l2, group)
        # The native kernel quantizes the intermediate activation to FP8.
        error = relative_error(actual[rows], expected)
        checks = torch.tensor([error, 0 if native or torch.equal(actual, fresh) else 1],
                              device='npu', dtype=torch.float32)
        checks.nan_to_num_(nan=float('inf'))
        dist.all_reduce(checks, op=dist.ReduceOp.MAX, group=group)
        error, replay_mismatch = checks.tolist()
        limit = 1e-3 if native else 1e-4
        if not 0 <= error < limit or replay_mismatch:
            raise AssertionError(f'MegaMoE validation failed: error={error}, replay_mismatch={replay_mismatch}')
        timing = measure(forward, args, group)
        return timing, error, {'tokens_per_rank': tokens, 'routes_per_rank': tokens * topk, 'ep_size': group.size()}
    finally:
        torch.npu.synchronize()
        buffer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=CASES)
    parser.add_argument('--mode', choices=('baseline', 'native-bf16', 'native'), default='baseline')
    parser.add_argument('--case-index', type=int)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--mega-backend', choices=('hccl', 'shmem'), default='hccl')
    parser.add_argument('--profile-dir', type=Path, help='Profile an extra forward pass for the selected case')
    parser.add_argument('--cann-version', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = CASES[args.family]
    if args.warmups < 0 or args.iters <= 0:
        parser.error('warmups must be nonnegative and iters must be positive')
    if args.case_index is not None:
        if not 0 <= args.case_index < len(cases):
            parser.error('case-index is outside the selected family')
        cases = (cases[args.case_index],)
    if args.mode == 'native-bf16' and args.family not in NATIVE_BF16:
        parser.error('native-bf16 applies to dense and grouped GEMM')
    if args.mega_backend == 'shmem' and (args.family != 'mega' or args.mode != 'baseline'):
        parser.error('--mega-backend shmem applies to the staged MegaMoE baseline')
    if args.profile_dir is not None and args.case_index is None:
        parser.error('--profile-dir requires --case-index')
    if args.family == 'mega':
        if int(os.environ.get('WORLD_SIZE', 1)) != 8 or int(os.environ.get('LOCAL_WORLD_SIZE', 1)) != 8:
            parser.error('Use single-node torchrun with eight ranks for MegaMoE')
    elif 'LOCAL_RANK' in os.environ:
        parser.error('Run single-device families directly')

    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    arch, device = deep_gemm.get_npu_arch(), torch.npu.get_device_name()
    if args.mode != 'baseline' and (arch == 2201 or '950' not in device):
        parser.error(f'Native mode requires Ascend 950, got {device} (arch {arch})')
    if args.mode == 'native':
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
    group = None
    if args.family == 'mega':
        dist.init_process_group('hccl', device_id=torch.device('npu', torch.npu.current_device()))
        group = dist.group.WORLD
    rank = group.rank() if group is not None else 0
    metadata = dict(host=socket.gethostname(), device=device, arch=arch, cann=args.cann_version,
                    torch=torch.__version__, torch_npu=torch_npu.__version__,
                    warmups=args.warmups, iters=args.iters, task_queue=os.environ.get('TASK_QUEUE_ENABLE'))
    implementations = {'baseline': BASELINE, 'native-bf16': NATIVE_BF16, 'native': NATIVE}
    implementation = implementations[args.mode][args.family]
    if args.mega_backend == 'shmem':
        implementation = 'staged-bf16-shmem-cached'
        metadata['shmem_stream_barrier'] = os.environ.get('DEEP_EP_A3_STREAM_BARRIER') == '1'
        metadata['shmem_stream_pre_barrier'] = os.environ.get('DEEP_EP_A3_STREAM_PRE_BARRIER') == '1'
    data = []
    try:
        with torch.inference_mode():
            for shape in cases:
                inputs = Inputs(rank)
                if group is not None:
                    timing, error, work = mega(shape, inputs, args.mode == 'native', args, group)
                else:
                    forward, error, work = globals()[args.family](shape, inputs, args.mode)
                    timing = measure(forward, args, None)
                    del forward
                digests = [inputs.digest.hexdigest()]
                if group is not None:
                    # Collect digests outside the measured interval using integer tensors.
                    local = torch.tensor(list(inputs.digest.digest()), device='npu', dtype=torch.int32)
                    gathered = [torch.empty_like(local) for _ in range(group.size())]
                    dist.all_gather(gathered, local, group=group)
                    digests = [bytes(t.tolist()).hex() for t in gathered]
                if rank == 0:
                    record = dict(family=args.family, shape=shape, work=work, input_sha256=digests,
                                  implementation=implementation,
                                  relative_squared_error=error, **timing)
                    print(json.dumps(record), flush=True)
                    data.append(record)
        if rank == 0:
            args.output.write_text(json.dumps({'environment': metadata, 'results': data}, indent=2) + '\n')
    finally:
        if group is not None:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
