#!/usr/bin/env python3
"""Collect actual DRAM read and write bytes for one projection using Nsight Compute."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum")
BENCH = Path(__file__).with_name("bench.py")


def parse_report(path):
    """Read --page raw --units base. Fail closed on missing counters or units."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(
            (row for row in rows if all(name in row for name in METRICS)), None
        )
        if header is None or "Kernel Name" not in header:
            raise ValueError(f"no DRAM counters in {path}; check Nsight permissions")
        indices = [header.index(name) for name in METRICS]
        kernel = header.index("Kernel Name")
        units = next(rows, [])
        if any(
            i >= len(units) or units[i].lower() not in ("byte", "bytes", "b")
            for i in indices
        ):
            raise ValueError(f"expected base bytes in {path}")
        launches = []
        for row in rows:
            if len(row) != len(header) or not row[kernel]:
                continue
            counts = [int(row[i].replace(",", "")) for i in indices]
            launches.append(
                {"kernel": row[kernel], "read": counts[0], "write": counts[1]}
            )
    if not launches:
        raise ValueError(f"no profiled launches in {path}")
    return {
        "launches": launches,
        "bytes": sum(s["read"] + s["write"] for s in launches),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path, help="timings.json from bench.py")
    parser.add_argument(
        "--compiler", type=Path, default=BENCH.parents[1] / "build" / "forgec"
    )
    args = parser.parse_args()
    if not shutil.which("ncu"):
        parser.error("Nsight Compute (ncu) must be on PATH")
    timings = json.loads(args.timings.read_text())
    root = args.timings.resolve().parent
    import torch

    if not torch.cuda.is_available() or timings["gpu"] != torch.cuda.get_device_name():
        parser.error("run the benchmark and the profiling pass on the same GPU")
    report = {"shape": timings["shape"], "gpu": timings["gpu"], "best": timings["best"]}
    for kind in ["torch", "unfused", "fused"]:
        path = root / f"dram-{kind}.csv"
        tile = timings["best"].get(kind, timings["best"]["fused"])
        command = [
            "ncu",
            "--profile-from-start",
            "off",
            "--page",
            "raw",
            "--csv",
            "--units",
            "base",
            "--cache-control",
            "none",
            "--metrics",
            ",".join(METRICS),
            "--log-file",
            str(path),
            sys.executable,
            str(BENCH),
            "--profile",
            kind,
            "--tile",
            tile,
            "--compiler",
            str(args.compiler),
            "--arch",
            timings["arch"],
            "--shape",
            *map(str, timings["shape"]),
            "--out",
            str(root / "profile"),
        ]
        subprocess.run(command, check=True, env={**os.environ, "LC_ALL": "C"})
        report[kind] = parse_report(path)
        if kind != "torch" and len(report[kind]["launches"]) != (
            1 if kind == "fused" else 3
        ):
            raise ValueError(f"unexpected number of profiled kernels for {kind}")
    eager = report["torch"]["bytes"]
    if not eager:
        raise ValueError("zero measured eager DRAM bytes; cannot form a percentage")
    report["reduction_percent"] = 100 * (1 - report["fused"]["bytes"] / eager)
    (root / "dram.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
