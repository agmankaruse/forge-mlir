"""Compile, optionally assemble with ptxas, and execute LLVM host objects."""

import argparse
import ctypes as ct
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from graph import projection

COMPILER = ROOT / "build" / "forgec"
PTXAS = os.getenv("PTXAS") or shutil.which("ptxas")


def reference(a, w, bias, m, k, n):
    values = []
    for i in range(m):
        for j in range(n):
            v = sum(a[i * k + d] * w[d * n + j] for d in range(k)) + bias[j]
            values.append(
                0.5
                * v
                * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)))
            )
    return values


def host_run(directory, plan, arrays):
    lib = directory / "kernels.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-pthread",
            str(SIM),
            str(directory / "host.o"),
            "-o",
            str(lib),
            "-lm",
        ],
        check=True,
    )
    so = ct.CDLL(str(lib))
    launch = so.simulate
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 4
    x, w, bias = arrays
    m, _, n = plan["shape"]

    def buffer():
        return (ct.c_float * (m * n))(*([float("nan")] * (m * n)))

    scratch = [buffer() for _ in range(plan["slots"])]
    y = buffer()
    for op in plan["kernels"]:
        src = x if op["input"] < 0 else scratch[op["input"]]
        dst = y if op["output"] < 0 else scratch[op["output"]]
        rc = launch(
            getattr(so, op["name"]),
            src,
            w,
            bias,
            dst,
            *op["grid"][:2],
            *op["block"][:2],
        )
        if rc:
            raise RuntimeError("host validation needs 256 concurrent threads")
    return list(y)


class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def compile(self, source, *options, reject=False):
        folder = self.root / str(len(list(self.root.iterdir())))
        folder.mkdir()
        file = folder / "test.mlir"
        file.write_text(source)
        proc = subprocess.run(
            [COMPILER, file, "--out", folder, *options],
            text=True,
            capture_output=True,
            check=False,
            timeout=40,
        )
        if reject:
            self.assertEqual(proc.returncode, 1, proc.stderr + source)
            self.assertFalse((folder / "plan.json").exists())
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads((folder / "plan.json").read_text())
        ptx = folder / "kernels.ptx"
        self.assertEqual(ptx.read_text().count(".visible .entry "), plan["launches"])
        if PTXAS:
            subprocess.run(
                [PTXAS, "-arch=" + plan["arch"], ptx, "-o", folder / "kernels.cubin"],
                check=True,
            )
        return folder, plan

    def test_fusion_and_buffers(self):
        src = (ROOT / "examples/projection.mlir").read_text()
        path, fused = self.compile(src)
        self.assertIn("forge.matmul_bias_gelu", (path / "graph.mlir").read_text())
        self.assertIn("bar.sync", (path / "kernels.ptx").read_text())
        self.assertIn("tanh.approx.f32", (path / "kernels.ptx").read_text())
        self.assertEqual(fused["launches"], 1)
        self.assertEqual(fused["workspace_bytes"], 0)
        self.assertEqual(fused["intermediate_tensors"], 0)
        _, base = self.compile(src, "--no-fuse")
        self.assertEqual(base["launches"], 3)
        self.assertEqual(base["workspace_bytes"], 2 * 128 * 3072 * 4)
        self.assertEqual(base["logical_intermediate_io_bytes"], 4 * 128 * 3072 * 4)
        _, chain = self.compile(projection(3, 8, 12, ["gelu"] * 6))
        self.assertEqual(chain["launches"], 7)
        self.assertEqual(chain["slots"], 2)
        self.assertEqual(
            [k["output"] for k in chain["kernels"]], [0, 1, 0, 1, 0, 1, -1]
        )

    def test_invalid_graphs_and_options(self):
        src = projection(3, 5, 7)
        for text in (
            src.replace("tensor<7xf32>", "tensor<9xf32>"),
            src.replace("5x7xf32", "8x7xf32"),
            src.replace("gelu", "relu"),
            src.replace("3x5", "?x5"),
            src.replace("f32", "f64"),
            src.replace("return %2", "return %0"),
            projection(0, 3, 5),
            projection(50000, 50000, 2),
            projection(2097153, 1, 1),
        ):
            self.compile(text, reject=True)
        self.compile(src, "--tile", "3x3", reject=True)
        self.compile(src, "--arch", "sm_60", reject=True)

    def test_pattern_order(self):
        _, plan = self.compile(projection(3, 5, 7, ["gelu", "bias_add"]))
        self.assertEqual(plan["launches"], 3)

    def test_host_lowering(self):
        rng = random.Random(71)
        for m, k, n, tile in [
            (1, 1, 1, "1x1"),
            (17, 19, 23, "1x1"),
            (32, 16, 32, "2x2"),
            (33, 31, 35, "2x2"),
            (9, 20, 37, "4x2"),
            (65, 17, 9, "4x4"),
        ]:
            with self.subTest(shape=(m, k, n), tile=tile):
                arrays = [
                    (ct.c_float * size)(*[rng.uniform(-1, 1) for _ in range(size)])
                    for size in (m * k, k * n, n)
                ]
                expected = reference(*arrays, m, k, n)
                for opts in [[], ["--no-fuse"]]:
                    path, plan = self.compile(
                        projection(m, k, n), "--host", "--tile", tile, *opts
                    )
                    result = host_run(path, plan, arrays)
                    self.assertTrue(
                        all(
                            math.isclose(a, b, rel_tol=2e-5, abs_tol=2e-5)
                            for a, b in zip(result, expected)
                        )
                    )
                    if os.getenv("FORGE_TEST_TORCH") == "1":
                        import torch

                        torch.set_num_threads(1)
                        x, w, bias = [torch.tensor(list(a)) for a in arrays]
                        eager = torch.nn.functional.gelu(
                            x.reshape(m, k) @ w.reshape(k, n) + bias, approximate="tanh"
                        )
                        torch.testing.assert_close(
                            torch.tensor(result), eager.flatten(), atol=2e-5, rtol=2e-5
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", type=Path, default=COMPILER)
    args, remaining = parser.parse_known_args()
    COMPILER = args.compiler.resolve()
    if not PTXAS:
        print("ptxas unavailable: skipping offline device assembly", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        SIM = Path(folder) / "simulator.o"
        subprocess.run(
            [
                "c++",
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-pthread",
                "-c",
                ROOT / "tests/simulator.cpp",
                "-o",
                SIM,
            ],
            check=True,
        )
        unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
