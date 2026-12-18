"""Measure a staged BF16 paged MQA Decode baseline on Ascend 910C."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import socket
import statistics
import time

import torch
import torch_npu


REQUESTS = 256
NOMINAL_KV = 8192
HEADS = 32
DIM = 128
KEY_BUCKET = 1024


def make_inputs(page_size, seed):
    generator = torch.Generator().manual_seed(seed)
    query_counts = torch.randint(3, 8, (REQUESTS,), generator=generator).tolist()
    base_contexts = torch.randint(int(0.7 * NOMINAL_KV), int(1.3 * NOMINAL_KV),
                                  (REQUESTS,), generator=generator).tolist()
    contexts = [base + offset for base, count in zip(base_contexts, query_counts) for offset in range(count)]
    final_contexts = [base + count - 1 for base, count in zip(base_contexts, query_counts)]
    width = math.ceil(max(final_contexts) / KEY_BUCKET) * KEY_BUCKET
    page_counts = [math.ceil(length / page_size) for length in final_contexts]
    num_pages = sum(page_counts)
    physical_pages = torch.randperm(num_pages, generator=generator)
    blocks = torch.full((REQUESTS, width // page_size), num_pages, dtype=torch.int64)
    offset = 0
    for request, count in enumerate(page_counts):
        blocks[request, :count] = physical_pages[offset:offset + count]
        offset += count

    torch.manual_seed(seed)
    queries = torch.randn((len(contexts), HEADS, DIM), dtype=torch.bfloat16, device='npu')
    weights = torch.randn((len(contexts), HEADS), dtype=torch.bfloat16, device='npu')
    pages = torch.randn((num_pages + 1, page_size, DIM), dtype=torch.bfloat16, device='npu')
    pages[-1].zero_()
    return query_counts, base_contexts, contexts, width, queries, weights, pages, blocks.npu()


def make_metadata(query_counts, base_contexts, device):
    """Build the host batch plan and upload request and query indices once."""
    buckets = defaultdict(lambda: ([], []))
    first_query = 0
    for request, (count, base) in enumerate(zip(query_counts, base_contexts)):
        keys = math.ceil((base + count - 1) / KEY_BUCKET) * KEY_BUCKET
        requests, rows = buckets[count, keys]
        requests.append(request)
        rows.extend(range(first_query, first_query + count))
        first_query += count

    packed, spans = [], []
    for (count, keys), (requests, rows) in sorted(buckets.items()):
        start = len(packed)
        query_start = start + len(requests)
        packed.extend(requests)
        packed.extend(rows)
        spans.append((count, keys, start, query_start, len(packed)))
    indices = torch.tensor(packed, dtype=torch.int64).to(device)
    return [(count, keys, indices[start:query_start], indices[query_start:end])
            for count, keys, start, query_start, end in spans]


def paged_logits(queries, weights, pages, blocks, context_lens, width, metadata):
    """Gather pages, batch QK by request and reduce the BF16 scores in FP32."""
    page_size = pages.shape[1]
    result = queries.new_empty((queries.shape[0], width))
    key_positions = torch.arange(width, device=queries.device)
    for count, keys, requests, rows in metadata:
        page_ids = blocks.index_select(0, requests)[:, :keys // page_size].reshape(-1)
        kv = pages.index_select(0, page_ids).reshape(requests.numel(), keys, DIM)
        q = queries.index_select(0, rows).reshape(requests.numel(), count * HEADS, DIM)
        scores = torch.bmm(q, kv.transpose(1, 2)).reshape(rows.numel(), HEADS, keys).relu_()
        w = weights.index_select(0, rows).unsqueeze(1)
        logits = torch.bmm(w, scores, out_dtype=torch.float32).squeeze(1).to(queries.dtype)
        logits.masked_fill_(key_positions[:keys] >= context_lens.index_select(0, rows)[:, None], 0)
        result[:, :keys].index_copy_(0, rows, logits)
        if keys < width:
            result[:, keys:].index_fill_(0, rows, 0)
    return result


def check_logits(result, queries, weights, pages, blocks, context_lens, query_counts):
    """Check every query at evenly spaced keys, independent of the batch plan."""
    device = queries.device
    request_ids = torch.arange(REQUESTS, device=device).repeat_interleave(
        torch.tensor(query_counts, device=device), output_size=queries.shape[0])
    # Include key 0 and the last valid key of each query.
    positions = ((context_lens[:, None] - 1) * torch.arange(128, device=device)[None, :]) // 127
    page_size = pages.shape[1]
    page_ids = blocks[request_ids[:, None], positions // page_size]
    kv = pages[page_ids, positions % page_size].float()
    scores = torch.bmm(queries.float(), kv.transpose(1, 2)).relu_()
    reference = (scores * weights.float().unsqueeze(-1)).sum(1).bfloat16().float()
    measured = result.gather(1, positions).float()
    error = ((measured - reference).square().sum()
             / (measured.square().sum() + reference.square().sum()).clamp_min(1e-30)).item()
    padding = torch.arange(result.shape[1], device=device)[None, :] >= context_lens[:, None]
    if not 0 <= error < 5e-4 or result.masked_select(padding).count_nonzero().item():
        raise AssertionError(f'BF16 paged logits check failed: relative squared error={error}')
    return error


def measure(fn, warmups, iters):
    for _ in range(warmups):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter_ns()
        result = fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
        del result
    p95 = torch.tensor(samples, dtype=torch.float64, device='cpu').quantile(0.95).item()
    return {'samples_us': samples, 'mean_us': statistics.mean(samples),
            'median_us': statistics.median(samples), 'p95_us': p95}


def profile(fn, directory, label, iters):
    from torch_npu import profiler

    handler = profiler.tensorboard_trace_handler(str(directory), worker_name=label)
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level0,
        aic_metrics=profiler.AiCMetrics.AiCoreNone,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=1, active=iters, repeat=1),
        on_trace_ready=handler,
        experimental_config=config,
    ) as trace:
        for _ in range(iters + 1):
            with torch.profiler.record_function(label):
                fn()
                torch.npu.synchronize()
            trace.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page-size', type=int, choices=(64, 128), default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--iters', type=int, default=30)
    parser.add_argument('--profile-dir', type=Path)
    parser.add_argument('--profile-iters', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.iters < 2 or args.profile_iters < 1:
        parser.error('warmups must be nonnegative, iters at least 2 and profile-iters positive')
    torch_npu.npu.set_device(0)
    with torch.inference_mode():
        counts, bases, contexts, width, q, w, pages, blocks = make_inputs(args.page_size, args.seed)
        lengths = torch.tensor(contexts, dtype=torch.int64, device=q.device)

        def prepare():
            return make_metadata(counts, bases, q.device)

        metadata = prepare()

        def forward():
            return paged_logits(q, w, pages, blocks, lengths, width, metadata)

        error = check_logits(forward(), q, w, pages, blocks, lengths, counts)
        metrics = {
            'host': socket.gethostname(), 'device': torch_npu.npu.get_device_name(0),
            'torch': torch.__version__, 'torch_npu': torch_npu.__version__,
            'requests': REQUESTS, 'nominal_kv': NOMINAL_KV, 'heads': HEADS, 'head_dim': DIM,
            'page_size': args.page_size, 'seed': args.seed, 'query_counts': counts,
            'base_contexts': bases, 'actual_queries': len(contexts), 'valid_qk_pairs': sum(contexts),
            'computed_qk_pairs': sum(keys * rows.numel() for _, keys, _, rows in metadata),
            'num_physical_pages': pages.shape[0] - 1, 'output_width': width,
            'relative_squared_error': error, 'checked_keys_per_query': 128,
            'warmups': args.warmups, 'iters': args.iters, 'l2_flush': False,
            'profile_iters': args.profile_iters if args.profile_dir is not None else 0,
            'logits': measure(forward, args.warmups, args.iters),
            'metadata': measure(prepare, args.warmups, args.iters),
        }
        args.output.write_text(json.dumps(metrics, indent=2) + '\n')
        if args.profile_dir is not None:
            profile(forward, args.profile_dir / 'logits', 'paged_mqa_bf16_logits', args.profile_iters)
            profile(prepare, args.profile_dir / 'metadata', 'paged_mqa_bf16_metadata', args.profile_iters)
        print(f"PASS page_size={args.page_size}, queries={len(contexts)}, "
              f"valid_qk_pairs={sum(contexts)}, result={args.output}", flush=True)


if __name__ == '__main__':
    main()
