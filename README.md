# Forge MLIR

A small C++ compiler for the feed-forward projection `Y = GELU(X @ W + bias)`. It reads an MLIR tensor graph, fuses a single-use chain, plans scratch buffers, generates tiled LLVM IR and uses LLVM's NVPTX backend to emit CUDA PTX. The runtime loads that PTX directly through the CUDA Driver API.

The [example](examples/projection.mlir) multiplies a 128 × 768 activation by a 768 × 3072 weight matrix and broadcasts a length-3072 bias. Compile it both ways to inspect what fusion changes.

| Compiler output for this shape | Separate operations | Fused |
| --- | ---: | ---: |
| Kernel launches in the plan | 3 | 1 |
| Intermediate tensors | 2 | 0 |
| Global scratch allocation | 3 MiB | 0 |
| Logical reads and writes of intermediates | 6 MiB | 0 |

These figures follow from the emitted plans. Actual GPU time and DRAM traffic depend on the hardware, caches and workload. The benchmark and Nsight Compute tools below measure them separately.

## Build and test on Linux

Use LLVM and MLIR 19 built with shared libraries and the NVPTX target, CMake 3.20+, Ninja, Python 3.10+ and a C++ compiler with C++20 support. The compiler itself uses C++17. On Debian 13 the packages are `build-essential cmake ninja-build python3 llvm-19-dev libmlir-19-dev mlir-19-tools`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure

build/forgec examples/projection.mlir --out out/separate --no-fuse
build/forgec examples/projection.mlir --out out/fused --tile 2x2
cat out/fused/graph.mlir
cat out/fused/plan.json
grep '.visible .entry' out/{separate,fused}/kernels.ptx
```

If you have multiple LLVM installations, pass `-DLLVM_CONFIG=/path/to/llvm-config-19` to CMake in a fresh build directory. The tests use `c++` to build a small host simulator. No GPU, CUDA headers or Python packages are required for this path.

For a custom shape, pass `M K N` in that order.

```sh
python3 tools/graph.py 17 19 23 > out/tail.mlir
build/forgec out/tail.mlir --out out/tail --arch sm_80 --tile 4x2 --host
python3 tools/bench.py --plans-only --shape 128 768 3072 --shape 32 1024 4096
```

The compiler writes `graph.mlir` after rewriting, `device.ll`, `kernels.ptx` and `plan.json`. The optional `--host` switch also emits `host.ll` and `host.o` for numerical checks. The plan specifies dispatch order, grid, block, scratch slots and per-block shared memory. A slot index of −1 denotes the external input or output.

## How the compiler works

1. **Parse and verify.** [graph.cpp](compiler/graph.cpp) registers a small `forge` dialect with MLIR. The graph verifier accepts one static dense FP32 function with inputs `[M,K]`, `[K,N]` and `[N]`, followed by one matrix product and a chain of bias additions or tanh-approximate GELUs. It checks SSA wiring, ranks, shapes, uses, index sizes and launch limits.
2. **Fuse.** The rewriter walks from `forge.gelu` to its `forge.bias_add` and `forge.matmul` producers. It replaces the matched chain with `forge.matmul_bias_gelu`. The unfused path is available with `--no-fuse`. Reversed epilogues remain separate.
3. **Plan buffers.** A result stays live through its consumer. The scheduler alternates between scratch slots for longer chains and directs the final store straight to the caller's output. The fused kernel holds partial sums in registers.
4. **Generate code.** [codegen.cpp](compiler/codegen.cpp) uses LLVM IRBuilder to stage two tiles in shared memory. A 16 × 16 block loads contiguous columns, synchronizes, accumulates with FP32 FMAs and synchronizes again before reuse. The reduction advances by 16. Invalid lanes contribute zero, and output stores are masked after the barriers. The epilogue broadcasts bias and uses `tanh.approx.f32`.
5. **Tune.** [bench.py](tools/bench.py) searches 1 × 1, 2 × 2, 4 × 2 and 4 × 4 outputs per thread. It checks each candidate against eager PyTorch, selects separate winners for the fused and unfused plans and retimes both in a fresh measurement window. [cuda_driver.py](tools/cuda_driver.py) binds preallocated PyTorch CUDA tensors to each compiled entry point.

## What the tests cover

The default tests check bad shapes and unsupported graphs, nonmatching operation order, buffer reuse and the number of PTX entries. They also run the generated host objects for both execution plans over six shapes, including 1 × 1, full tiles, multiple blocks and tails in M, K and N.

[simulator.cpp](tests/simulator.cpp) maps the 256 lanes to host threads and executes one block at a time. The host backend uses the same indexing, shared tile loads, barriers, accumulation and writes. It substitutes CPU coordinates and `tanhf` for GPU builtins. This checks the generated algorithm against an independent scalar implementation. GPU instructions, numerical approximations on device and runtime performance require a separate CUDA run.

If `ptxas` is on PATH or `PTXAS` names its executable, tests assemble the generated kernels. With PyTorch installed in CMake's Python environment, the following command enables a second numerical reference.

```sh
FORGE_TEST_TORCH=1 ctest --test-dir build -V
```

## Benchmark on NVIDIA hardware

Use a GPU with compute capability 7.5 or later, a driver supporting PTX 8.0 and CUDA-enabled PyTorch. No CUDA toolkit is needed to dispatch kernels through the driver. Run from the repository root.

```sh
python3 tools/bench.py --shape 128 768 3072 --shape 32 1024 4096
cat out/128x768x3072/timings.json
```

The benchmark uses the same FP32 inputs, disables TF32, and runs eager matrix multiplication, bias addition and `gelu(approximate="tanh")` with preallocated outputs. It verifies results with absolute and relative tolerances of 0.0002. CUDA events time batches of 30 invocations over 11 samples after 10 warmups. Compilation, PTX loading, allocations and checks are outside timing. The report retains the GPU, software versions, candidate and final timings, winning tile sizes and the median eager time divided by the median fused time. This ratio can be below one. Highly optimized vendor matrix multiplication can outweigh the savings from fusion.

### Measure DRAM bytes

Install NVIDIA Nsight Compute, make `ncu` available and ensure the GPU permits performance counter access. Start from a completed timings report for the same GPU.

```sh
python3 tools/dram.py out/128x768x3072/timings.json
cat out/128x768x3072/dram.json
```

The script profiles one warmed invocation per mode with cache flushing disabled. It sums `dram__bytes_read.sum` and `dram__bytes_write.sum` across the captured kernels. It saves the raw CSV reports beside `dram.json`. Report the GPU, shape, cache policy and repeated measurements with any speedup or traffic claim. Workspace size alone cannot establish a DRAM reduction.

## Scope

This is a forward-only compiler for static row-major FP32 graphs. There is no general PyTorch importer, training pass, dynamic shape support or Tensor Core path. The runtime assumes contiguous buffers on a single device. A projection benchmark measures this layer only.
