"""Dynamic INT8 weight quantization and CPU verification of the exported graph."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoTokenizer

from edgeinfer.export_onnx import tokenize
from edgeinfer.graph_inspector import inspect_graph
from edgeinfer.onnx_backend import load_session

OP_TYPES = ["MatMul"]
PER_CHANNEL = True
REDUCE_RANGE = True


def compare_quantized(fp32_path: Path, int8_path: Path, model_dir: Path) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    fp32 = load_session(fp32_path)
    int8 = load_session(int8_path)
    cases = []
    for batch_size, sequence_length in ((1, 32), (1, 64), (4, 32), (4, 64)):
        batch = tokenize(tokenizer, batch_size, sequence_length)
        feeds = {name: batch[name].contiguous().numpy() for name in ("input_ids", "attention_mask")}
        reference = fp32.run(["logits"], feeds)[0]
        candidate = int8.run(["logits"], feeds)[0]
        if candidate.shape != (batch_size, 2) or not np.isfinite(candidate).all():
            raise ValueError(f"Invalid quantized scores for {(batch_size, sequence_length)}")
        reference_ids = reference.argmax(axis=1)
        candidate_ids = candidate.argmax(axis=1)
        cases.append({
            "input_shape": list(feeds["input_ids"].shape),
            "output_shape": list(candidate.shape),
            "max_abs_logit_error": float(np.max(np.abs(candidate - reference))),
            "top1_matches": int(np.count_nonzero(reference_ids == candidate_ids)),
            "fp32_class_ids": reference_ids.tolist(),
            "int8_class_ids": candidate_ids.tolist(),
        })
    return {"execution_providers": int8.get_providers(), "cases": cases}


def quantize_and_verify(fp32: Path, output: Path, model_dir: Path) -> dict:
    if fp32.resolve() == output.resolve():
        raise ValueError("The INT8 output must be separate from the FP32 baseline")
    baseline_graph = inspect_graph(fp32)
    baseline_bytes = fp32.stat().st_size + sum(
        (fp32.parent / file).stat().st_size for file in baseline_graph["external_data_files"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        preprocessed = Path(temporary) / "preprocessed.onnx"
        candidate = Path(temporary) / output.name
        # Infer tensor shapes without graph fusion, keeping MatMul weights visible.
        quant_pre_process(
            fp32, preprocessed, skip_optimization=True, skip_symbolic_shape=True,
            skip_onnx_shape=False, save_as_external_data=False,
        )
        quantize_dynamic(
            preprocessed, candidate, op_types_to_quantize=OP_TYPES,
            per_channel=PER_CHANNEL, weight_type=QuantType.QInt8, reduce_range=REDUCE_RANGE,
            use_external_data_format=False,
        )
        onnx.checker.check_model(str(candidate))
        graph = inspect_graph(candidate)
        if not graph["initializer_dtypes"].get("INT8") or not graph["operators"].get("MatMulInteger"):
            raise ValueError("Quantized graph lacks signed INT8 tensors or integer matrix multiplication")
        verification = compare_quantized(fp32, candidate, model_dir)
        candidate_bytes = candidate.stat().st_size
        candidate.replace(output)
    return {
        "fp32_artifact": str(fp32),
        "int8_artifact": str(output),
        "fp32_bytes": baseline_bytes,
        "int8_bytes": candidate_bytes,
        "size_reduction_pct": 100 * (1 - candidate_bytes / baseline_bytes),
        "settings": {
            "mode": "dynamic",
            "op_types": OP_TYPES,
            "weight_type": "QInt8",
            "per_channel": PER_CHANNEL,
            "reduce_range": REDUCE_RANGE,
            "preprocess": "ONNX shape inference only",
        },
        "graph": graph,
        **verification,
    }
