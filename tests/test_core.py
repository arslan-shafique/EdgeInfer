import sys

import numpy as np
import pytest
from onnx import TensorProto, helper, save

from edgeinfer.benchmark import summarize
from edgeinfer.cli import main
from edgeinfer.evaluate import classification_metrics
from edgeinfer.graph_inspector import inspect_graph
from edgeinfer.int8_demo import symmetric_int8


def test_quantization_zero_vector():
    scale, integers, reconstructed = symmetric_int8(np.zeros(4))
    assert scale == 1.0
    assert integers.dtype == np.int8
    np.testing.assert_array_equal(integers, np.zeros(4))
    np.testing.assert_array_equal(reconstructed, np.zeros(4))


def test_quantization_round_trip():
    values = np.array([-1.0, -0.3, 0.0, 0.4, 1.0])
    scale, integers, reconstructed = symmetric_int8(values)
    assert scale == pytest.approx(1 / 127)
    assert integers[[0, -1]].tolist() == [-127, 127]
    assert np.max(np.abs(values - reconstructed)) <= scale / 2


def test_classification_metrics():
    metrics = classification_metrics(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 1]))
    assert metrics["confusion_matrix"] == [[1, 1], [0, 3]]
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 6 / 7) / 2)


def test_benchmark_summary_counts_every_review_in_a_batch():
    metrics = summarize([1_000_000, 3_000_000], batch_size=4)
    assert metrics["mean_ms"] == 2
    assert metrics["median_ms"] == 2
    assert metrics["p95_ms"] == pytest.approx(2.9)
    assert metrics["throughput_samples_s"] == 2000


def test_graph_inspection_counts_saved_operator_and_initializer(tmp_path):
    input_value = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])
    output_value = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [1], [1.0])
    add = helper.make_node("Add", ["input", "weight"], ["output"])
    graph = helper.make_graph([add], "tiny_add", [input_value], [output_value], [weight])
    path = tmp_path / "add.onnx"
    save(helper.make_model(graph), path)

    metadata = inspect_graph(path)
    assert metadata["operators"] == {"Add": 1}
    assert metadata["initializer_dtypes"] == {"FLOAT": 1}
    assert metadata["input_names"] == ["input"]
    assert metadata["output_names"] == ["output"]


def test_export_cli_rejects_wrong_output_extension(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["edgeinfer", "export", "--output", "model.json"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "requires an .onnx output path" in capsys.readouterr().err
