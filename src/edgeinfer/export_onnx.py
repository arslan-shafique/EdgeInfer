"""Export a local FP32 checkpoint and verify PyTorch/ONNX Runtime parity."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch

from edgeinfer.graph_inspector import inspect_graph
from edgeinfer.onnx_backend import load_session
from edgeinfer.pytorch_backend import load_model

OPSET = 18
RTOL = 1e-3
ATOL = 1e-4
REVIEWS = [
    "I loved this movie.",
    "Awful.",
    "The performances were excellent but the ending was disappointing.",
    "I would happily watch it again with my friends.",
]


class LogitsModel(torch.nn.Module):
    """Expose just the two token tensors and the classification scores."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def tokenize(tokenizer, batch_size: int, sequence_length: int):
    return tokenizer(
        REVIEWS[:batch_size], padding="max_length", truncation=True,
        max_length=sequence_length, return_tensors="pt",
    )


def compare_outputs(path: Path, tokenizer, model: LogitsModel) -> dict:
    session = load_session(path)
    cases = []
    label_map = model.model.config.id2label
    for batch_size, sequence_length in ((1, 32), (1, 64), (4, 32), (4, 64)):
        batch = tokenize(tokenizer, batch_size, sequence_length)
        with torch.inference_mode():
            expected = model(batch.input_ids, batch.attention_mask).numpy()
        feeds = {name: batch[name].contiguous().numpy() for name in ("input_ids", "attention_mask")}
        actual = session.run(["logits"], feeds)[0]
        if actual.shape != (batch_size, 2) or not np.isfinite(actual).all():
            raise ValueError(f"Invalid ONNX scores for input shape {feeds['input_ids'].shape}")
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
        expected_ids = expected.argmax(axis=1)
        actual_ids = actual.argmax(axis=1)
        error = np.abs(actual - expected)
        margins = np.abs(expected[:, 0] - expected[:, 1])
        near_ties = margins <= (ATOL + RTOL * np.abs(expected)).sum(axis=1)
        if np.any((expected_ids != actual_ids) & ~near_ties):
            raise ValueError(f"Top-1 mismatch outside a near tie for {(batch_size, sequence_length)}")
        cases.append({
            "input_shape": list(feeds["input_ids"].shape),
            "output_shape": list(actual.shape),
            "padding_tokens": int((feeds["attention_mask"] == 0).sum()),
            "max_abs_logit_error": float(error.max()),
            "top1_matches": int((expected_ids == actual_ids).sum()),
            "near_ties": int(near_ties.sum()),
            "pytorch_labels": [label_map[int(index)] for index in expected_ids],
            "onnx_labels": [label_map[int(index)] for index in actual_ids],
        })
    return {
        "execution_providers": session.get_providers(),
        "inputs": [{"name": arg.name, "shape": arg.shape, "type": arg.type} for arg in session.get_inputs()],
        "outputs": [{"name": arg.name, "shape": arg.shape, "type": arg.type} for arg in session.get_outputs()],
        "rtol": RTOL,
        "atol": ATOL,
        "cases": cases,
    }


def export_and_verify(model_dir: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    tokenizer, baseline = load_model(model_dir)
    model = LogitsModel(baseline).eval()
    sample = tokenize(tokenizer, 4, 32)
    batch = torch.export.Dim("batch", min=1)
    sequence = torch.export.Dim("sequence", min=2, max=baseline.config.max_position_embeddings)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        with torch.no_grad():
            torch.onnx.export(
                model, (sample.input_ids, sample.attention_mask), str(pending),
                input_names=["input_ids", "attention_mask"], output_names=["logits"],
                opset_version=OPSET, dynamo=True, external_data=False,
                dynamic_shapes=({0: batch, 1: sequence}, {0: batch, 1: sequence}),
                verbose=False,
            )
        onnx.checker.check_model(str(pending))
        validation = compare_outputs(pending, tokenizer, model)
        graph = inspect_graph(pending)
        size_bytes = pending.stat().st_size
        pending.replace(output)

    return {
        "artifact": str(output),
        "artifact_bytes": size_bytes,
        "exporter": "dynamo",
        "torch_threads": 1,
        "graph": graph,
        **validation,
    }
