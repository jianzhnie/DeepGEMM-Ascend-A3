# DeepGEMM Ascend · 910C（A3）适配版

本仓库基于 DeepGEMM-Ascend，提供昇腾 910C（A3）适配、benchmark 和验证文档。[910C 适配与验证指南](docs/a3.md)

DeepGEMM Ascend is a port of DeepGEMM to the HUAWEI Ascend platform. It is fully API-compatible with DeepGEMM and supports BF16, FP8, FP4 GEMM, MQA logits, and MegaMoE. On Ascend platforms, users can simply install the package and use the same APIs and development workflow as DeepGEMM on other supported platforms.

DeepGEMM Ascend provides a lightweight abstraction over the Ascend MAD (matrix multiply-add) primitives, hiding much of the complexity associated with fractal layouts, alignment constraints, address calculations, and verbose low-level parameters. This enables GEMM kernels to remain both concise and efficient. DeepGEMM Ascend makes extensive use of Ascend-specific optimization techniques, such as sparse data loading and coroutine-based pipelining, to approach the performance limits of the Ascend hardware. These implementations can also serve as references for extreme performance optimization on the Ascend platform.

Despite its lightweight codebase, DeepGEMM Ascend can achieve peak hardware performance across a wide range of matrix shapes.

DeepGEMM Ascend 是华为昇腾平台上的 DeepGEMM 实现。它完全兼容 DeepGEMM 的 API，支持 BF16、FP8、FP4 GEMM、MQA logits 和 MegaMoE 算子。DeepGEMM Ascend 和 DeepGEMM 使用相同的包名，用户只需安装当前包，即可沿用其他平台上 DeepGEMM 的 API 和开发流程。

DeepGEMM Ascend 对昇腾平台的矩阵乘加原语（MAD）提供了一个轻量的抽象，能够隐藏分形矩阵布局、对齐约束、地址计算、参数转换等细节，让 GEMM kernel 的实现保持简洁高效。DeepGEMM Ascend 广泛采用昇腾平台特有的优化技术，包括稀疏数据加载、基于协程的流水线等，以接近硬件的性能极限。这些实现也可以作为昇腾平台极致性能优化的参考。

DeepGEMM Ascend 代码轻量，并且在多种矩阵形状上能达到硬件极限性能。

## News

- 2026.11.26: New release with latest features, optimizations, and fixes. Please see [#35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35) for more details.
- 2026.09.30: Initial release of DeepGEMM Ascend, with support for Ascend 950 devices. The kernels are designed to achieve near-peak hardware performance.

## Quick Start

### Requirements

- HUAWEI Ascend NPU (developed and validated on the Ascend 950 series)
- CANN 9.3.0 toolkit providing `bin/bisheng`, `bin/ld.lld`, with `aclnnGemmSyrk` headers and library installed
- Torch NPU package `torch_npu`
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- `tilelang`, used by the HC prenorm kernel (declared as a package dependency)
- `tree-sitter` and `tree-sitter-cpp`, used to generate Python type stubs when building from source

### Development

```bash
# Submodule must be cloned
git clone --recursive https://github.com/jianzhnie/DeepGEMM-Ascend-A3.git
cd DeepGEMM-Ascend-A3

# Link some essential includes and build the C++ extension
cat develop.sh
./develop.sh
```

### Installation

```bash
pip install . --no-build-isolation
```

### Ascend 910C（A3）

在 CANN 9.1 上使用 `DG_A3_ONLY=1` 构建。DAV-2201 使用 ACLNN BF16 GEMM，并支持
BF16 Einsum、HC Prenorm、稠密 BF16 MQA 和基于 DeepEP A3 的分阶段 BF16 MegaMoE。
参见 [910C 构建与回归测试](docs/a3.md#构建与回归测试)和 [benchmark 复现命令](docs/a3.md#复现-97-项测试)。

## Interfaces

### Kernel Interface

Please refer to [DeepGEMM's interfaces](https://github.com/deepseek-ai/DeepGEMM#interfaces) for the kernel APIs.

> [!NOTE]
> The scaling factor format on Ascend differs from NVIDIA's: each pair of UE8M0 scaling factors along the K dimension is packed into an `int16`, and the packed values are stored in MN-major order for optimal hardware efficiency.

Dense BF16, FP8, FP4 and mixed FP8×FP4 GEMMs accept `c` with shape `[M, N]` or `[1, N]`
and the same dtype as `d`. Full C uses atomic add. A contiguous `[1, N]` bias is loaded
and added in the AIV epilogue before the output cast.
The `bf16_gemm_nn` and `fp8_fp4_gemm_nn` interfaces take `A[M, K]` and `B[K, N]`:

```python
deep_gemm.bf16_gemm_nn(a, b, c=bias, d=d)
```

### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the number of AI cores the kernels may use
- `deep_gemm.set_npu_arch` / `get_npu_arch`: override/query the `dav-*` NPU architecture used for JIT compilation, `0` queries the device
- `deep_gemm.set_mk_alignment_for_contiguous_layout` / `get_mk_alignment_for_contiguous_layout`: set/get the group-level M/K alignment for contiguous layout
- `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout`: get the theoretical minimum M/K alignment
- `deep_gemm.use_deterministic_algorithms` / `get_deterministic_algorithms`: enable/disable deterministic algorithms
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the required layout
- `deep_gemm.transform_k_grouped_sf_into_required_layout`: transform K-grouped scaling factors into the required layout
- `deep_gemm.get_paged_mqa_logits_metadata`: build the scheduling metadata for the paged MQA kernels
- `deep_gemm.aclnn_fp8_fp4_gemm_{nt, nn, tn, tt}` and `deep_gemm.aclnn_bf16_gemm_{nt, nn, tn, tt}`: ACLNN reference GEMMs used to cross-check the kernels in tests
- `deep_gemm.batched_syrk` and `deep_gemm.batched_symm`: ACLNN wrappers computing `D = A @ A.mT` and `D = A @ B` (symmetric `A`), respectively; support 2D and batched 3D tensors.

### Environment Variables

Ascend home path is given by `ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME`.

Each `DG_JIT_*` variable falls back to the corresponding global `DJ_JIT_*` variable when unset, and is snapshotted when the JIT runtime is first created.

- General
    - `DG_JIT_DEBUG`: `0` or `1`, enable JIT debugging features, including compiler commands, load-time reporting, and the selected config per shape; `0` by default
    - `DG_PRINT_CONFIGS`: `0` or `1`, print the selected config for each shape, `0` by default
- JIT cache
    - `DG_JIT_CACHE_DIR`: string, cache directory (or a `:`-separated list of directories) for compiled kernels; lookup searches all paths front-to-back (first hit wins) and a cache miss compiles into the first path, `$HOME/.dj` by default
- Compiler output and artifacts
    - `DG_JIT_PRINT_COMPILER_COMMAND`: `0` or `1`, print compiler and disassembler commands, `0` by default
    - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print kernel load time, `0` by default
    - `DG_JIT_KERNEL_DEBUG_INFO`: `0` or `1`, add Bisheng kernel debug information, `0` by default
- Debugging
    - `DG_JIT_LAUNCH_TIMEOUT`: integer, Ascend kernel launch timeout in seconds; `300` by default, `0` disables it
    - `ASCEND_LAUNCH_BLOCKING`: synchronize the device after every launch, turning asynchronous launch errors into in-line failures

## Performance

Measured on Ascend 950DT (CANN 9.20) using `bench_msprof` with cold L2. Shapes and cases follow the DeepGEMM test suite and cover inference and training workloads of the DeepSeek model series; see `tests/` for reproduction.

Computation rates divide the benchmark's FLOP count by the profiled kernel duration. GEMM counts a multiply-add as two FLOPs. Bandwidth divides the benchmark's logical byte count by that duration. The published bandwidth reflects the workload's byte model. HBM and link traffic require separate measurements.

The 950DT results use the 32-Cube-core configuration. Its per-chip Cube peaks are 432 TFLOPS for BF16, 865 for FP8/MXFP8, 1730 for MXFP4, and 216 for TF32. For reference, the 486 TFLOPS BF16 specification combines Cube and Vector throughput on this configuration. [Huawei architecture white paper, Table 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14) · [Upstream benchmark configuration](https://github.com/deepseek-ai/DeepGEMM-Ascend/issues/1)

The 910C guide uses 376 TFLOPS per logical device (one die) as its BF16 reference and measures synchronized end-to-end wall-clock medians. Its cross-device ratios divide those medians by the published 950DT kernel times. The ratios reflect the reported workloads and timing scopes. A hardware comparison requires matching the implementation, precision, effective work, and timing. [910C comparison methods](docs/a3.md#benchmark-metrics) · [97 measured cases](docs/a3.md#measured-results)

### Dense GEMM

The published utilization divides the reported computation rate by the Cube peak for the operand precision. In the FP8×FP4 path, the Vector cores unpack the FP4 weights into FP8 for the Cube GEMM. This gives FP8×FP4 and FP8×FP8 the same 865 TFLOPS denominator. The BF16 row reports **99.8%** from the published rate of 431 TFLOPS and a 432 TFLOPS peak. [FP8×FP4 kernel](csrc/jit_kernels/fp8_dequant_gemm.hpp)

| Type | M | N | K | Latency (us) | Computation (TFLOPS) | Cube peak (TFLOPS) | Utilization (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP4×FP4 | 4096 | 7168 | 16384 | 565.6 | 1701 | 1730 | 98.3 |
| FP8×FP4 | 4096 | 7168 | 16384 | 1117.8 | 861 | 865 | 99.5 |
| FP8×FP8 | 4096 | 7168 | 16384 | 1117.6 | 861 | 865 | 99.5 |
| BF16×BF16 | 4096 | 7168 | 16384 | 2229.9 | 431 | 432 | 99.8 |

FP8 GEMM for inference uses the same 865 TFLOPS Cube peak. The matching 910C shapes use BF16.

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 2112 | 7168 | 15.0 | 258 | 1205 |
| 128 | 576 | 7168 | 10.1 | 105 | 564 |
| 128 | 24576 | 1536 | 20.6 | 468 | 2068 |
| 128 | 32768 | 512 | 10.4 | 415 | 1829 |
| 128 | 7168 | 16384 | 54.8 | 549 | 2456 |
| 128 | 4096 | 7168 | 19.0 | 397 | 1797 |
| 128 | 7168 | 2048 | 10.1 | 373 | 1670 |
| 4096 | 2112 | 7168 | 156.9 | 790 | 319 |
| 4096 | 576 | 7168 | 54.6 | 619 | 689 |
| 4096 | 24576 | 1536 | 362.2 | 854 | 137 |
| 4096 | 32768 | 512 | 164.3 | 837 | 129 |
| 4096 | 7168 | 16384 | 1117.6 | 861 | 186 |
| 4096 | 4096 | 7168 | 282.9 | 850 | 234 |
| 4096 | 7168 | 2048 | 143.4 | 838 | 181 |

### M-Grouped GEMM

Grouped GEMM for DeepSeek MoE experts (FP8×FP4, BF16 output). The Cube executes FP8 GEMMs, so the utilization denominator is 865 TFLOPS. `#Groups` is the number of experts and `M per group` is the nominal token count per expert. The release counted FLOPs using the generated, alignment-padded total row count. The current benchmark uses the sum of valid rows across groups. The 910C measurements use equally sized BF16 groups, so matching the nominal shape alone can leave different FLOP counts. [Release GEMM benchmark](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/tests/common.py#L177-L194) · [Current GEMM benchmark](tests/common.py)

| #Groups | M per group | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 8192 | 6144 | 7168 | 3722.4 | 818 | 104 |
| 4 | 8192 | 7168 | 3072 | 1778.0 | 856 | 98 |
| 4 | 8192 | 4096 | 4096 | 1356.1 | 855 | 148 |
| 4 | 8192 | 4096 | 2048 | 680.6 | 852 | 148 |
| 8 | 4096 | 6144 | 7168 | 3689.4 | 831 | 136 |
| 8 | 4096 | 7168 | 3072 | 1778.9 | 862 | 130 |
| 8 | 4096 | 4096 | 4096 | 1356.5 | 861 | 180 |
| 8 | 4096 | 4096 | 2048 | 681.0 | 858 | 179 |

### MQA Logits

MQA scoring for the DeepSeek Lightning Indexer. Computation counts QK dot products over each query's valid key interval, using `2 × sum(valid keys per query) × heads × head dimension` FLOPs. The FP8 and FP4 rows use matching precisions for Q and K, with Cube peaks of 865 and 1730 TFLOPS respectively. The reported 99% FIX-pipe utilization is a separate profiler metric. [MQA benchmark](tests/test_attention.py)

| Type | Format | Query or batch label | KV length label | #Heads | Dim | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill | FP8 | 4096 | 8192 | 32 | 128 | 302.6 | 681 | 283 |
| Prefill | FP4 | 4096 | 8192 | 32 | 128 | 277.4 | 743 | 277 |
| Decode | FP8 | 256 | 8192 | 32 | 128 | 150.9 | 565 | 2006 |
| Decode | FP4 | 256 | 8192 | 32 | 128 | 124.2 | 708 | 1349 |

**Decode provenance.** Both rows date to the first public release. The release's paged script uses 256 requests, a nominal KV length of 8192, and defaults to 3–7 query tokens per request. It reports the mean `paged_mqa_logits_impl` kernel time with L2 eviction between samples and times metadata construction separately. [First public README](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/README.md#L140-L149) · [Release benchmark](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/tests/test_attention.py#L379-L419) · [Default query counts](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/tests/test_attention.py#L492-L495) · [Profiler defaults](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/deep_gemm/testing/bench.py#L284-L357)

The published Prefill rows imply about 25.16 million valid QK pairs each, versus 33.55 million in the full-range 910C Prefill. The published Decode rows imply 10.41 million pairs for FP8 and 10.73 million for FP4. A contiguous run with 256 query tokens and 8192 keys can count at most 2.10 million pairs. The Decode figures support reading the published label as a paged request count. The original run configuration remains unverified. [Decode history and 910C paged results](docs/a3.md#mqa-decode-provenance)

### MegaMoE

MegaMoE fuses EP dispatch, two grouped GEMMs, SwiGLU, and combine. This test uses EP8, top-k 6 and one shared expert. Latency is the maximum of the eight per-rank profiler times. The table divides the mean work or logical bytes per rank by that same latency, so the reported TFLOPS/rank already include the division by eight. GEMM work for each rank uses its received routed tokens and counts `6 × hidden × intermediate × (received routed tokens + local tokens × shared experts)` FLOPs. The communication model counts remote FP8 pulls and BF16 pushes. [MegaMoE benchmark](tests/test_mega_moe.py)

Each rank uses one 950DT chip. The routed experts unpack FP4 weights into FP8 and the shared expert uses FP8 weights, so Cube peak utilization divides the published TFLOPS/rank by 865 TFLOPS/rank. The 910C guide computes mean BF16 work per rank from the eight-rank total and uses the median of the per-sample maximum wall-clock latency. The two paths have different precision, timing, and transport. [950DT fused kernel](deep_gemm/include/deep_gemm/mega_moe.hpp) · [910C per-rank calculation](docs/a3.md#ep8-metrics)

| #Experts | Hidden | Intermediate | Tokens/rank | Latency (us) | Computation (TFLOPS/rank) | Memory bandwidth (GB/s/rank) | Communication bandwidth (GB/s/rank) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 5120 | 2304 | 64 | 138.7 | 228.5 | 1850.0 | 37.5 |
| 96 | 5120 | 2304 | 256 | 225.5 | 562.5 | 1257.4 | 91.6 |
| 96 | 7168 | 3072 | 64 | 222.2 | 266.4 | 2136.9 | 32.8 |
| 96 | 7168 | 3072 | 256 | 359.2 | 659.2 | 1425.4 | 80.5 |
| 384 | 5120 | 2304 | 4096 | 2567.7 | 790.3 | 567.5 | 128.8 |
| 384 | 5120 | 2304 | 16384 | 9768.6 | 831.0 | 325.0 | 135.2 |
| 384 | 7168 | 3072 | 4096 | 4600.7 | 823.4 | 531.3 | 100.6 |
| 384 | 7168 | 3072 | 16384 | 17904.2 | 846.3 | 269.3 | 103.3 |

### HC Prenorm GEMM

Prenorm GEMM for the DeepSeek mHC (Manifold-Constrained Hyper-Connections) module. Computation counts `2 × M × N × K` GEMM FLOPs. The 950DT TileLang kernel uses HF32 mode, which maps to the 216 TFLOPS TF32 Cube peak. The 910C path converts BF16 activations to FP32 and uses FP32 matrix multiplication. Both timings include the row-wise sum of squares. [950DT kernel](deep_gemm/tilelang_ops/hc_prenorm.py) · [910C path](docs/a3.md#hc-prenorm-gemm)

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 13 | 24 | 28672 | 6.7 | 3 | 519 |
| 137 | 24 | 28672 | 9.6 | 20 | 1110 |
| 512 | 24 | 28672 | 15.4 | 46 | 2082 |
| 4096 | 24 | 28672 | 72.7 | 78 | 3276 |
| 8192 | 24 | 28672 | 136.7 | 82 | 3463 |

## Contributors

* Project Leads: Kexing Zhou, Zhean Xu, Chenggang Zhao
* GEMM Kernels: Kexing Zhou, Zhean Xu, Yunfan Xiao, Yuhao Meng
* MQA Logits: Anyi Xu, Zhean Xu, Kaifeng Chen
* mHC Kernel: Yuxuan Zhou, Chenggang Zhao, Ruifan Xu, Huanqi Cao, Chenhao Xu
* MegaMoE: Zhean Xu
* SF Layout Kernels: Guanglin Li
* Infrastructure: Kexing Zhou, Kuai Yu

## Acknowledgements

DeepGEMM-Ascend follows the design of the upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) project, which is inspired by [CUTLASS](https://github.com/nvidia/cutlass). The JIT runtime is provided by [DeepJIT](https://github.com/deepseek-ai/DeepJIT). The mHC kernel is backed by [Tilelang](https://github.com/tile-ai/tilelang). We sincerely thank the developers of these projects for their contributions, and gratefully acknowledge Huawei for its technical support and engineering expertise throughout the development of DeepGEMM-Ascend.

## License

This code repository is released under the [MIT License](LICENSE).

## Citation

If you use DeepGEMM-Ascend in your work, please cite:

```bibtex
@misc{deepgemm_ascend2026,
  title     = {DeepGEMM-Ascend: Clean and Efficient BLAS Kernel Library on Ascend NPU},
  author    = {Kexing Zhou and Zhean Xu and Anyi Xu and Chenggang Zhao and
               Yuxuan Zhou and Yunfan Xiao and Guanglin Li and Kaifeng Chen and Yuhao Meng and
               Huanqi Cao and Ruifan Xu and Chenhao Xu and Kuai Yu},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/deepseek-ai/DeepGEMM-Ascend}
}
```
