"""Evaluate all three model artifacts on the same labeled SST-2 examples."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from edgeinfer.onnx_backend import load_session
from edgeinfer.pytorch_backend import MODEL_ID, MODEL_REVISION, load_model

DATASET_ID = "nyu-mll/glue"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
SPLIT_SIZE = 872
LABELS = ["negative", "positive"]
BATCH_SIZE = 16
MAX_LENGTH = 64


def load_validation(pages_dir: Path) -> tuple[list[dict], str]:
    """Verify and combine the official dataset-viewer pages in split order."""
    rows = []
    fingerprint = hashlib.sha256()
    for offset in range(0, SPLIT_SIZE, 100):
        contents = (pages_dir / f"page-{offset}.json").read_bytes()
        fingerprint.update(contents)
        page = json.loads(contents)
        label_feature = next((f for f in page["features"] if f["name"] == "label"), None)
        if (
            label_feature is None or label_feature["type"].get("names") != LABELS
            or page.get("num_rows_total") != SPLIT_SIZE or page.get("partial")
        ):
            raise ValueError(f"Unexpected SST-2 metadata on page {offset}")
        expected_count = min(100, SPLIT_SIZE - offset)
        if len(page["rows"]) != expected_count:
            raise ValueError(f"Incomplete SST-2 page at offset {offset}")
        for index, entry in enumerate(page["rows"], start=offset):
            row = entry["row"]
            if entry["row_idx"] != index or row["idx"] != index or row["label"] not in (0, 1):
                raise ValueError(f"Unexpected row ID or label at index {index}")
            if not isinstance(row["sentence"], str) or not row["sentence"].strip():
                raise ValueError(f"Missing sentence at index {index}")
            rows.append(row)
    return rows, fingerprint.hexdigest()


def classification_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Build the confusion matrix with true classes as rows and predictions as columns."""
    matrix = np.bincount(2 * truth + predicted, minlength=4).reshape(2, 2)
    true_positives = matrix.diagonal()
    totals = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * true_positives, totals, out=np.zeros(2), where=totals > 0)
    return {
        "correct": int(true_positives.sum()),
        "accuracy": float(true_positives.sum() / truth.size),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(pages_dir: Path, model_dir: Path, fp32_path: Path, int8_path: Path) -> dict:
    rows, fingerprint = load_validation(pages_dir)
    torch.set_num_threads(1)
    tokenizer, model = load_model(model_dir)
    if [model.config.id2label[i].lower() for i in range(2)] != LABELS:
        raise ValueError("Model class order differs from SST-2 validation")
    sessions = {"onnx_fp32": load_session(fp32_path), "onnx_int8": load_session(int8_path)}
    predictions = {"pytorch_fp32": [], **{name: [] for name in sessions}}
    max_fp32_logit_difference = 0.0
    fp32_within_tolerance = True

    for start in range(0, len(rows), BATCH_SIZE):
        texts = [row["sentence"] for row in rows[start:start + BATCH_SIZE]]
        tokens = tokenizer(
            texts, padding="max_length", truncation=True, max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {name: tokens[name].contiguous() for name in ("input_ids", "attention_mask")}
        feeds = {name: value.numpy() for name, value in inputs.items()}
        with torch.inference_mode():
            reference = model(**inputs).logits.numpy()
        if reference.shape != (len(texts), 2) or not np.isfinite(reference).all():
            raise ValueError(f"PyTorch generated invalid scores at batch offset {start}")
        predictions["pytorch_fp32"].extend(reference.argmax(axis=1).tolist())
        for name, session in sessions.items():
            scores = session.run(["logits"], feeds)[0]
            if scores.shape != (len(texts), 2) or not np.isfinite(scores).all():
                raise ValueError(f"{name} generated invalid scores at batch offset {start}")
            predictions[name].extend(scores.argmax(axis=1).tolist())
            if name == "onnx_fp32":
                max_fp32_logit_difference = max(
                    max_fp32_logit_difference, float(np.abs(scores - reference).max())
                )
                fp32_within_tolerance &= bool(np.allclose(scores, reference, rtol=1e-3, atol=1e-4))

    truth = np.array([row["label"] for row in rows])
    baseline = np.array(predictions["pytorch_fp32"])
    baseline_accuracy = float(np.mean(baseline == truth))
    results = {}
    for name, labels in predictions.items():
        predicted = np.array(labels)
        metrics = classification_metrics(truth, predicted)
        results[name] = {
            **metrics,
            "agreement_with_pytorch": float(np.mean(predicted == baseline)),
            "accuracy_drop_vs_pytorch_pp": 100 * (baseline_accuracy - metrics["accuracy"]),
            "pytorch_correct_only": int(np.count_nonzero((baseline == truth) & (predicted != truth))),
            "candidate_correct_only": int(np.count_nonzero((baseline != truth) & (predicted == truth))),
            "disagreement_ids": [rows[i]["idx"] for i in np.flatnonzero(predicted != baseline)],
        }

    return {
        "dataset": {
            "id": DATASET_ID, "config": "sst2", "split": "validation", "revision": DATASET_REVISION,
            "count": len(rows), "label_order": LABELS, "sampling": "entire split", "seed": None,
            "viewer_pages_sha256": fingerprint, "indices": [row["idx"] for row in rows],
        },
        "model": {
            "checkpoint": MODEL_ID, "revision": MODEL_REVISION,
            "onnx_fp32": str(fp32_path), "onnx_int8": str(int8_path),
        },
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "cpu_threads": 1,
        "fp32_logit_parity": {
            "max_abs_difference": max_fp32_logit_difference,
            "all_within_tolerance": fp32_within_tolerance, "rtol": 1e-3, "atol": 1e-4,
        },
        "metrics": results,
    }
