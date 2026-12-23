"""Render static MLIR inputs for benchmarks and small numerical tests."""

import argparse


def projection(m, k, n, stages=("bias_add", "gelu")):
    a, w = f"tensor<{m}x{k}xf32>", f"tensor<{k}x{n}xf32>"
    bias, out = f"tensor<{n}xf32>", f"tensor<{m}x{n}xf32>"
    lines = [
        "module {",
        f"  func.func @projection(%x: {a}, %w: {w}, %b: {bias}) -> {out} {{",
        f'    %0 = "forge.matmul"(%x, %w) : ({a}, {w}) -> {out}',
    ]
    for i, stage in enumerate(stages):
        args, types = f"%{i}", out
        if stage == "bias_add":
            args += ", %b"
            types += ", " + bias
        lines.append(f'    %{i + 1} = "forge.{stage}"({args}) : ({types}) -> {out}')
    lines.extend((f"    return %{len(stages)} : {out}", "  }", "}"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", metavar="DIM", type=int, nargs=3, help="M K N")
    print(projection(*parser.parse_args().shape), end="")
