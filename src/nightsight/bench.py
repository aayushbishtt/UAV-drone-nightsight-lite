"""CPU latency benchmark for ONNX models with ONNX Runtime.

Protocol: for each thread count, `repeats` fresh sessions; each session does
`warmup` untimed runs, then `runs` timed runs on the same input. We report the
median and p95 over all timed runs, and the spread (min-max) of the per-session
medians, which shows run-to-run noise (thermal throttling on a fanless laptop
shows up here). Every result carries machine, runtime version and thread count.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def machine_info() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Linux":
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    import onnxruntime as ort

    return {
        "cpu": cpu,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "logical_cpus": os.cpu_count(),
    }


@dataclass
class BenchResult:
    model: str
    size_mb: float
    threads: int
    runs: int
    repeats: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    session_p50_min_ms: float
    session_p50_max_ms: float
    machine: dict = field(default_factory=dict)

    def row(self) -> str:
        return (
            f"{Path(self.model).name:<28} {self.size_mb:6.2f} MB  threads={self.threads:<2} "
            f"p50={self.p50_ms:6.2f} ms  p95={self.p95_ms:6.2f} ms  "
            f"(session p50 {self.session_p50_min_ms:.2f}-{self.session_p50_max_ms:.2f})"
        )


def _session(model: str | Path, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])


def bench_model(
    model: str | Path,
    threads: int = 1,
    runs: int = 200,
    warmup: int = 20,
    repeats: int = 5,
    input_array: np.ndarray | None = None,
) -> BenchResult:
    times: list[float] = []
    session_medians: list[float] = []
    for _ in range(repeats):
        sess = _session(model, threads)
        inp = sess.get_inputs()[0]
        x = input_array if input_array is not None else np.random.default_rng(0).random(
            [d if isinstance(d, int) else 1 for d in inp.shape], dtype=np.float32
        )
        feed = {inp.name: x}
        for _ in range(warmup):
            sess.run(None, feed)
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, feed)
            t.append((time.perf_counter() - t0) * 1000)
        times += t
        session_medians.append(float(np.median(t)))
    arr = np.array(times)
    return BenchResult(
        model=str(model),
        size_mb=round(Path(model).stat().st_size / 1e6, 2),
        threads=threads,
        runs=runs,
        repeats=repeats,
        p50_ms=round(float(np.median(arr)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        mean_ms=round(float(arr.mean()), 3),
        session_p50_min_ms=round(min(session_medians), 3),
        session_p50_max_ms=round(max(session_medians), 3),
        machine=machine_info(),
    )


def save(results: list[BenchResult], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(r) for r in results], indent=2))
