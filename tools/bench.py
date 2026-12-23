#!/usr/bin/env python3
"""Compile, validate and time a transformer feed-forward projection."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from graph import projection

ROOT = Path(__file__).resolve().parents[1]
TILES = ("1x1", "2x2", "4x2", "4x4")


def compile_variants(args, shape, arch):
    root = args.out / "x".join(map(str, shape))
    root.mkdir(parents=True, exist_ok=True)
    source = root / "projection.mlir"
    source.write_text(projection(*shape))
    variants = {}
    for kind in ["unfused", "fused"]:
        for tile in [args.tile] if args.tile else TILES:
            folder = root / f"{kind}-{tile}"
            cmd = [
                args.compiler,
                source,
                "--out",
                folder,
                "--arch",
                arch,
                "--tile",
                tile,
            ]
            if kind == "unfused":
                cmd.append("--no-fuse")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            plan = json.loads((folder / "plan.json").read_text())
            variants[(kind, tile)] = folder
            print(
                f"{shape} {kind:7} {tile}: {plan['launches']} kernel(s), "
                f"{plan['workspace_bytes']} scratch bytes"
            )
    return root, variants


def eager_fn(torch, inputs):
    """PyTorch eager with preallocated outputs, matching the compiled ABI."""
    x, w, bias = inputs
    tmp, summed, y = [x.new_empty((x.shape[0], w.shape[1])) for _ in range(3)]

    def run():
        torch.mm(x, w, out=tmp)
        torch.add(tmp, bias, out=summed)
        return torch.ops.aten.gelu.out(summed, approximate="tanh", out=y)

    return run


def check(torch, program, expected):
    result = program()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-4)


def measure(torch, run, args):
    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(args.samples):
        start.record()
        for _ in range(args.iters):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / args.iters)
    return {"median_ms": statistics.median(times), "samples_ms": times}


def profile_once(torch, run):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        run()
        torch.cuda.synchronize()


def benchmark(args, torch, shape, arch):
    from cuda_driver import Driver, Program

    root, folders = compile_variants(args, shape, arch)
    m, k, n = shape
    torch.manual_seed(47)
    inputs = (
        torch.randn(m, k, device="cuda"),
        torch.randn(k, n, device="cuda") / k**0.5,
        torch.randn(n, device="cuda"),
    )
    stream = torch.cuda.current_stream()
    driver = Driver()
    eager = eager_fn(torch, inputs)
    reference = eager().clone()
    if args.profile == "torch":
        profile_once(torch, eager)
        return
    results = {}
    for (kind, tile), folder in folders.items():
        if args.profile and kind != args.profile:
            continue
        program = Program(driver, folder, inputs, stream)
        try:
            check(torch, program, reference)
            if args.profile:
                profile_once(torch, program)
                return
            result = measure(torch, program, args)
            results.setdefault(kind, {})[tile] = result
            print(f"{kind:8} {tile} {result['median_ms']:.5f} ms")
        finally:
            program.close()

    # Retest the winners against eager in a separate time window rather than
    # reporting the best sample of the search as the final measurement.
    best = {
        kind: min(tiles, key=lambda t: tiles[t]["median_ms"])
        for kind, tiles in results.items()
    }
    final = {"torch_eager": measure(torch, eager, args)}
    for kind, tile in best.items():
        program = Program(driver, folders[kind, tile], inputs, stream)
        try:
            check(torch, program, reference)
            final[kind] = measure(torch, program, args)
        finally:
            program.close()
    speedup = final["torch_eager"]["median_ms"] / final["fused"]["median_ms"]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "arch": arch,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "shape": shape,
        "tf32": False,
        "dtype": "float32",
        "warmup": args.warmup,
        "iters_per_sample": args.iters,
        "search": results,
        "best": best,
        "final": final,
        "eager_over_fused": speedup,
    }
    path = root / "timings.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"best tiles {best}, eager/fused = {speedup:.3f}x; {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=3, action="append", metavar=("M", "K", "N")
    )
    parser.add_argument("--compiler", type=Path, default=ROOT / "build" / "forgec")
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    parser.add_argument("--arch", choices=["sm_75", "sm_80", "sm_86", "sm_89", "sm_90"])
    parser.add_argument(
        "--tile", choices=TILES, help="restrict search to one thread tile"
    )
    parser.add_argument(
        "--plans-only", action="store_true", help="compile all variants without CUDA"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument(
        "--profile",
        choices=["torch", "unfused", "fused"],
        help="run one profiled call with Nsight Compute",
    )
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.samples) < 1:
        parser.error("timing parameters must be positive")
    shapes = args.shape or [[128, 768, 3072]]
    if args.profile and (not args.tile or len(shapes) != 1 or args.plans_only):
        parser.error("--profile requires --tile, one shape and a GPU")
    if args.plans_only:
        for shape in shapes:
            compile_variants(args, shape, args.arch or "sm_80")
        return
    try:
        import torch
    except ImportError:
        parser.error("install PyTorch with CUDA or use --plans-only")
    if not torch.cuda.is_available():
        parser.error(
            "a CUDA GPU and CUDA-enabled PyTorch are required; use --plans-only for CPU"
        )
    major, minor = torch.cuda.get_device_capability()
    capability = 10 * major + minor
    if capability < 75:
        parser.error("tanh.approx requires compute capability 7.5 or newer")
    target = max(sm for sm in [75, 80, 86, 89, 90] if sm <= capability)
    arch = args.arch or f"sm_{target}"
    if int(arch[3:]) > capability:
        parser.error("PTX target exceeds device capability")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for shape in shapes:
            benchmark(args, torch, shape, arch)


if __name__ == "__main__":
    main()
