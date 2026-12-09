"""Summarize the saved graph before inference-time optimization."""

from collections import Counter
from pathlib import Path

import onnx


def inspect_graph(path: Path) -> dict:
    model = onnx.load(path, load_external_data=False)
    operators = Counter(node.op_type for node in model.graph.node)
    initializer_dtypes = Counter(
        onnx.TensorProto.DataType.Name(value.data_type) for value in model.graph.initializer
    )
    external_files = {
        entry.value
        for value in model.graph.initializer
        for entry in value.external_data
        if entry.key == "location"
    }
    return {
        "opsets": {entry.domain or "ai.onnx": entry.version for entry in model.opset_import},
        "node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "initializer_dtypes": dict(sorted(initializer_dtypes.items())),
        "external_data_files": sorted(external_files),
        "operators": dict(sorted(operators.items())),
        "input_names": [value.name for value in model.graph.input],
        "output_names": [value.name for value in model.graph.output],
    }
