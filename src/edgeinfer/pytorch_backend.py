"""CPU FP32 sentiment inference with explicit model inputs and outputs."""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"


def load_model(model_dir: Path):
    """Load the local tokenizer and the CPU FP32 baseline in evaluation mode."""
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {model_dir}. See the M1 README.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32,
    ).to("cpu")
    model.eval()
    return tokenizer, model


def predict(texts: list[str], model_dir: Path) -> dict:
    """Run a batch and return predictions with the tensors used to produce them."""
    tokenizer, model = load_model(model_dir)

    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        if logits.shape != (len(texts), 2) or not torch.isfinite(logits).all().item():
            raise ValueError("Expected two finite sentiment scores per review.")
        indices = logits.argmax(dim=-1).tolist()

    labels = model.config.id2label
    return {
        "model": {
            "type": model.config.model_type,
            "device": str(logits.device),
            "hidden_size": model.config.dim,
            "layers": model.config.n_layers,
            "attention_heads": model.config.n_heads,
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "id_to_label": labels,
        },
        "inputs": {
            "shape": list(input_ids.shape),
            "input_ids_dtype": str(input_ids.dtype),
            "attention_mask_dtype": str(attention_mask.dtype),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        },
        "logits": {
            "shape": list(logits.shape),
            "dtype": str(logits.dtype),
            "values": logits.tolist(),
        },
        "predictions": [
            {"text": text, "class_id": index, "label": labels[index]}
            for text, index in zip(texts, indices, strict=True)
        ],
    }
