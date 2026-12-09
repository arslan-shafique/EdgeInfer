"""Command-line entry point for EdgeInfer."""

import argparse
import json
from pathlib import Path

from edgeinfer.hardware import collect_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="EdgeInfer CPU inference experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    hardware = commands.add_parser("hardware", help="Show hardware and dependency metadata")
    hardware.add_argument("--output", type=Path, help="Also save the JSON to this path")
    predict = commands.add_parser("predict", help="Classify one or more reviews with PyTorch")
    predict.add_argument("--backend", choices=["torch"], default="torch")
    predict.add_argument("--text", required=True, action="append", help="Review; repeat for a batch")
    predict.add_argument("--model-dir", type=Path, default=Path("models/distilbert-sst2"))
    export = commands.add_parser("export", help="Export and verify FP32 ONNX on CPU")
    export.add_argument("--model-dir", type=Path, default=Path("models/distilbert-sst2"))
    export.add_argument("--output", type=Path, default=Path("models/model_fp32.onnx"))
    export.add_argument("--report", type=Path, default=Path("results/m2_onnx_parity.json"))
    inspect = commands.add_parser("inspect", help="List saved ONNX graph operators")
    inspect.add_argument("--model", type=Path, default=Path("models/model_fp32.onnx"))
    quantize = commands.add_parser("quantize", help="Create and verify a dynamic INT8 ONNX model")
    quantize.add_argument("--input", type=Path, default=Path("models/model_fp32.onnx"))
    quantize.add_argument("--output", type=Path, default=Path("models/model_int8.onnx"))
    quantize.add_argument("--model-dir", type=Path, default=Path("models/distilbert-sst2"))
    quantize.add_argument("--report", type=Path, default=Path("results/m3_int8.json"))
    evaluate = commands.add_parser("evaluate", help="Compare all three models on labeled SST-2")
    evaluate.add_argument("--dataset-dir", type=Path, default=Path(".cache/sst2"))
    evaluate.add_argument("--model-dir", type=Path, default=Path("models/distilbert-sst2"))
    evaluate.add_argument("--fp32", type=Path, default=Path("models/model_fp32.onnx"))
    evaluate.add_argument("--int8", type=Path, default=Path("models/model_int8.onnx"))
    evaluate.add_argument("--report", type=Path, default=Path("results/m4_sst2.json"))
    benchmark = commands.add_parser("benchmark", help="Compare CPU latency, throughput and memory")
    benchmark.add_argument("--batch-size", type=int, default=1)
    benchmark.add_argument("--sequence-length", type=int, default=64)
    benchmark.add_argument("--threads", type=int, default=1)
    benchmark.add_argument("--warmups", type=int, default=5)
    benchmark.add_argument("--iterations", type=int, default=20)
    benchmark.add_argument("--trials", type=int, default=1)
    benchmark.add_argument("--output", type=Path, default=Path("results/m5_quick"))
    profile = commands.add_parser("profile", help="Profile CPU operator execution in the ONNX models")
    profile.add_argument("--iterations", type=int, default=10)
    profile.add_argument("--no-optimize", action="store_true")
    profile.add_argument("--output", type=Path, default=Path("results/m6_profile"))
    profile.add_argument("--trace-dir", type=Path, default=Path("results/traces/m6"))
    args = parser.parse_args()

    if args.command == "export":
        from edgeinfer.export_onnx import export_and_verify

        if args.output.suffix.lower() != ".onnx" or args.report.suffix.lower() != ".json":
            parser.error("export requires an .onnx output path and a .json report path")
        result = export_and_verify(args.model_dir, args.output)
        report = json.dumps(result, indent=2)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
        print(report)
        return

    if args.command == "inspect":
        from edgeinfer.graph_inspector import inspect_graph

        print(json.dumps(inspect_graph(args.model), indent=2))
        return

    if args.command == "quantize":
        from edgeinfer.quantize_onnx import quantize_and_verify

        if args.output.suffix.lower() != ".onnx" or args.report.suffix.lower() != ".json":
            parser.error("quantize requires an .onnx output path and a .json report path")
        try:
            report = json.dumps(quantize_and_verify(args.input, args.output, args.model_dir), indent=2)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
        print(report)
        return

    if args.command == "evaluate":
        from edgeinfer.evaluate import evaluate as evaluate_models

        if args.report.suffix.lower() != ".json":
            parser.error("evaluate requires a .json report path")
        try:
            result = evaluate_models(args.dataset_dir, args.model_dir, args.fp32, args.int8)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Evaluated {result['dataset']['count']} labeled reviews")
        for name, metrics in result["metrics"].items():
            print(f"{name}: accuracy={metrics['accuracy']:.2%}, "
                  f"macro F1={metrics['macro_f1']:.4f}, "
                  f"agreement={metrics['agreement_with_pytorch']:.2%}")
        print(f"Report: {args.report}")
        return

    if args.command == "benchmark":
        from edgeinfer.benchmark import benchmark as measure

        try:
            measure(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    if args.command == "profile":
        from edgeinfer.profiling import profile as collect_profile

        try:
            collect_profile(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    if args.command == "predict":
        from edgeinfer.pytorch_backend import predict as predict_sentiment

        try:
            result = predict_sentiment(args.text, args.model_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return

    report = json.dumps(collect_metadata(Path.cwd()), indent=2)
    print(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
