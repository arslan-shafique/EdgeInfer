"""Profile ONNX Runtime CPU operator events separately from latency benchmarks."""

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from edgeinfer.benchmark import MODEL_DIR, REVIEW
from edgeinfer.graph_inspector import inspect_graph
from edgeinfer.hardware import collect_metadata
from edgeinfer.onnx_backend import load_session

MODELS = {
    "onnx_fp32": Path("models/model_fp32.onnx"),
    "onnx_int8": Path("models/model_int8.onnx"),
}


def aggregate_kernels(events: list[dict]) -> list[dict]:
    """Count complete node kernel events, excluding session and fence durations."""
    totals = defaultdict(list)
    nodes = defaultdict(set)
    for event in events:
        if (
            event.get("cat") != "Node" or event.get("ph") != "X"
            or not event.get("name", "").endswith("_kernel_time")
        ):
            continue
        details = event.get("args", {})
        operator = details.get("op_name")
        provider = details.get("provider")
        duration = event.get("dur")
        if not operator or not provider or not isinstance(duration, (int, float)) or duration < 0:
            continue
        key = (provider, operator)
        totals[key].append(duration)
        nodes[key].add(details.get("node_index", event["name"]))

    rows = []
    for (provider, operator), durations in totals.items():
        rows.append({
            "provider": provider, "operator": operator,
            "distinct_nodes": len(nodes[(provider, operator)]), "calls": len(durations),
            "total_us": sum(durations), "mean_us": sum(durations) / len(durations),
        })
    return sorted(rows, key=lambda row: (-row["total_us"], row["operator"]))


def profile_model(path: Path, feeds: dict, args, prefix: Path) -> dict:
    session = load_session(path, optimize=not args.no_optimize, profile_prefix=prefix)
    providers = session.get_providers()
    try:
        for _ in range(args.iterations):
            scores = session.run(["logits"], feeds)[0]
            if scores.shape != (1, 2) or not np.isfinite(scores).all():
                raise ValueError("Profiled model returned invalid scores")
    finally:
        trace_path = Path(session.end_profiling())

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    operators = aggregate_kernels(trace)
    run_events = sum(
        e.get("cat") == "Session" and e.get("ph") == "X" and e.get("name") == "model_run"
        for e in trace
    )
    if not operators or run_events != args.iterations:
        raise ValueError("Profile trace did not contain the expected inference and kernel events")
    graph = inspect_graph(path)
    return {
        "trace": str(trace_path),
        "num_model_runs": run_events,
        "provider": providers,
        "saved_graph_node_count": graph["node_count"],
        "saved_graph_ops": graph["operators"],
        "distinct_executed_nodes": sum(row["distinct_nodes"] for row in operators),
        "kernel_events": sum(row["calls"] for row in operators),
        "summed_kernel_us": sum(row["total_us"] for row in operators),
        "operators": operators,
    }


def profile(args) -> None:
    if args.iterations < 1:
        raise ValueError("Profile iterations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    batch = tokenizer(
        [REVIEW], padding="max_length", truncation=True, max_length=64, return_tensors="np"
    )
    feeds = {name: np.ascontiguousarray(batch[name]) for name in ("input_ids", "attention_mask")}
    profiles = {}
    started = datetime.now(timezone.utc).isoformat()
    for backend, model in MODELS.items():
        profiles[backend] = profile_model(model, feeds, args, args.trace_dir / backend)
        print(f"{backend}: {profiles[backend]['distinct_executed_nodes']} executed nodes")
        for row in profiles[backend]["operators"][:5]:
            print(f"  {row['operator']}: {row['total_us'] / 1000:.2f} ms across {row['calls']} calls")
    report = {
        "started_utc": started, "ort_version": ort.__version__, "hardware": collect_metadata(Path.cwd()),
        "input_shape": [1, 64], "text": REVIEW, "intra_threads": 1, "inter_threads": 1,
        "input_sha256": hashlib.sha256(b"".join(v.tobytes() for v in feeds.values())).hexdigest(),
        "trace_warmups": 0, "iterations": args.iterations,
        "graph_optimization": "disabled" if args.no_optimize else "all",
        "duration_scope": "Summed complete node kernel spans in microseconds; excludes session spans",
        "profiles": profiles,
    }
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "operators.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["backend", "provider", "operator", "distinct_nodes", "calls", "total_us", "mean_us"]
        )
        writer.writeheader()
        for backend, result in profiles.items():
            writer.writerows({"backend": backend, **row} for row in result["operators"])
