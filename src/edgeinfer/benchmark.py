"""Run matched CPU benchmarks in sequential, fresh worker processes."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from edgeinfer.hardware import collect_metadata

REVIEW = "I loved this movie and would happily watch it again with friends."
MODEL_DIR = Path("models/distilbert-sst2")
BACKENDS = (
    ("pytorch_fp32", "FP32", MODEL_DIR / "model.safetensors", "n/a"),
    ("onnx_fp32", "FP32", Path("models/model_fp32.onnx"), "all"),
    ("onnx_int8", "dynamic INT8", Path("models/model_int8.onnx"), "all"),
    ("onnx_fp32", "FP32", Path("models/model_fp32.onnx"), "disabled"),
)


def peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import psutil

        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    return None


def run_worker(job: dict) -> dict:
    with np.load(job["inputs"]) as tokens:
        arrays = {key: np.ascontiguousarray(tokens[key]) for key in ("input_ids", "attention_mask")}

    if job["backend"] == "pytorch_fp32":
        import torch

        from edgeinfer.pytorch_backend import load_model

        torch.set_num_threads(job["intra_threads"])
        torch.set_num_interop_threads(1)
        _, model = load_model(Path(job["artifact"]).parent)
        feeds = {name: torch.from_numpy(value) for name, value in arrays.items()}
        with torch.inference_mode():
            samples, scores = time_calls(lambda: model(**feeds).logits, job)
        scores = scores.numpy()
    else:
        from edgeinfer.onnx_backend import load_session

        session = load_session(
            Path(job["artifact"]), job["intra_threads"], optimize=job["graph_opt"] == "all"
        )
        samples, scores = time_calls(lambda: session.run(["logits"], arrays)[0], job)

    if scores.shape != (job["batch_size"], 2) or not np.isfinite(scores).all():
        raise ValueError("Benchmark produced invalid scores")
    return {"samples_ns": samples, "peak_rss_bytes": peak_rss_bytes()}


def time_calls(infer, job: dict) -> tuple[list[int], object]:
    for _ in range(job["warmups"]):
        infer()
    samples = []
    for _ in range(job["iterations"]):
        started = perf_counter_ns()
        scores = infer()
        samples.append(perf_counter_ns() - started)
    return samples, scores


def summarize(samples_ns: list[int], batch_size: int) -> dict:
    milliseconds = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {
        "mean_ms": float(milliseconds.mean()),
        "median_ms": float(np.median(milliseconds)),
        "p95_ms": float(np.percentile(milliseconds, 95)),
        "throughput_samples_s": 1e9 * batch_size * len(samples_ns) / sum(samples_ns),
    }


def benchmark(args) -> None:
    from transformers import AutoTokenizer

    from edgeinfer.graph_inspector import inspect_graph
    from edgeinfer.pytorch_backend import MODEL_ID, MODEL_REVISION

    metadata = collect_metadata(Path.cwd())
    available = metadata["logical_cpus"] or 1
    if min(args.batch_size, args.sequence_length, args.threads, args.iterations, args.trials) < 1:
        raise ValueError("Batch size, sequence length, threads, iterations and trials must be positive")
    if not 2 <= args.sequence_length <= 512 or args.threads > available or args.warmups < 0:
        raise ValueError("Use sequence length 2–512, available CPU threads and nonnegative warmups")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    tokens = tokenizer(
        [REVIEW] * args.batch_size, padding="max_length", truncation=True,
        max_length=args.sequence_length, return_tensors="np",
    )
    inputs = {name: np.ascontiguousarray(tokens[name]) for name in ("input_ids", "attention_mask")}
    sizes = {}
    for artifact in {item[2] for item in BACKENDS}:
        external = inspect_graph(artifact)["external_data_files"] if artifact.suffix == ".onnx" else []
        sizes[artifact] = artifact.stat().st_size + sum(
            (artifact.parent / file).stat().st_size for file in external
        )

    started = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, raw = [], {}
    with TemporaryDirectory(dir=args.output) as folder:
        file = Path(folder) / "inputs.npz"
        np.savez(file, **inputs)
        for trial in range(1, args.trials + 1):
            # Rotate execution order so one backend does not always run first.
            offset = (trial - 1) % len(BACKENDS)
            for name, precision, artifact, graph_opt in BACKENDS[offset:] + BACKENDS[:offset]:
                row = {
                    "backend": name, "precision": precision,
                    "provider": "PyTorch CPU" if graph_opt == "n/a" else "CPUExecutionProvider",
                    "graph_opt": graph_opt, "batch_size": args.batch_size,
                    "sequence_length": args.sequence_length, "intra_threads": args.threads,
                    "inter_threads": 1, "warmups": args.warmups, "iterations": args.iterations,
                    "trial": trial, "artifact_bytes": sizes[artifact], "timing_scope": "model_only",
                }
                job = {**row, "inputs": str(file.resolve()), "artifact": str(artifact)}
                result = subprocess.run(
                    [sys.executable, "-m", "edgeinfer.benchmark"], input=json.dumps(job),
                    text=True, capture_output=True, check=True,
                )
                measured = json.loads(result.stdout)
                samples = measured["samples_ns"]
                raw[f"{trial}:{name}:{graph_opt}"] = samples
                row.update(summarize(samples, args.batch_size))
                row.update(peak_rss_bytes=measured["peak_rss_bytes"], status="ok")
                rows.append(row)
                print(f"Trial {trial} {name} ({graph_opt}): {row['median_ms']:.2f} ms median", flush=True)

    with (args.output / "timings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {
        "started_utc": started, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "command_args": ["python", "-m", "edgeinfer.cli", *sys.argv[1:]],
        "hardware": metadata,
        "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "input": {
            "source": "fixed synthetic review repeated per batch", "text": REVIEW,
            "padding": "right to fixed length", "truncation": True, "seed": None,
            "sha256": hashlib.sha256(b"".join(value.tobytes() for value in inputs.values())).hexdigest(),
        },
        "timing": "Synchronous CPU model calls; excludes tokenization, model load, input conversion and postprocessing",
        "memory": f"Fresh process lifetime peak RSS ({platform.system()}); includes setup, weights and inference",
        "samples_ns": raw,
    }
    (args.output / "metadata.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(run_worker(json.load(sys.stdin))))
