from pathlib import Path

import numpy as np
import pytest
import torch

from edgeinfer.export_onnx import ATOL, RTOL, tokenize
from edgeinfer.onnx_backend import load_session
from edgeinfer.pytorch_backend import load_model

pytestmark = pytest.mark.integration
MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def backends():
    torch.set_num_threads(1)
    tokenizer, model = load_model(MODELS / "distilbert-sst2")
    fp32 = load_session(MODELS / "model_fp32.onnx")
    int8 = load_session(MODELS / "model_int8.onnx")
    assert fp32.get_providers() == int8.get_providers() == ["CPUExecutionProvider"]
    return tokenizer, model, fp32, int8


@pytest.mark.parametrize(("batch_size", "length"), [(1, 32), (1, 64), (4, 32), (4, 64)])
def test_local_models_agree_on_reference_reviews(backends, batch_size, length):
    tokenizer, model, fp32, int8 = backends
    inputs = tokenize(tokenizer, batch_size, length)
    assert inputs["input_ids"].shape == inputs["attention_mask"].shape == (batch_size, length)
    with torch.inference_mode():
        expected = model(**inputs).logits.numpy()

    feeds = {name: inputs[name].contiguous().numpy() for name in ("input_ids", "attention_mask")}
    scores = fp32.run(["logits"], feeds)[0]
    quantized = int8.run(["logits"], feeds)[0]
    assert scores.shape == quantized.shape == (batch_size, 2)
    assert np.isfinite(quantized).all()
    np.testing.assert_allclose(scores, expected, rtol=RTOL, atol=ATOL)

    classes = expected.argmax(axis=1)
    np.testing.assert_array_equal(scores.argmax(axis=1), classes)
    np.testing.assert_array_equal(quantized.argmax(axis=1), classes)
    expected_labels = ["POSITIVE", "NEGATIVE"] if batch_size == 4 else ["POSITIVE"]
    assert [model.config.id2label[int(index)] for index in classes[:2]] == expected_labels
