"""Inference from a saved checkpoint -- no retraining.

Reused unchanged in Stage 2 for hidden_test.csv.

Usage:
    python -m src.predict --input data/public_test.csv --output public_test_predictions.csv
Output columns: id,predicted_label  (0/1)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import clean_text, load_split
from .tokenization import ReviewDataset, get_tokenizer
from .utils import resolve_device


def load_checkpoint(ckpt_dir, device=None):
    """Load model, tokenizer, training config and decision threshold from model_checkpoint/."""
    from transformers import AutoModelForSequenceClassification

    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "training_meta.json").read_text())
    known = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in meta["experiment_config"].items() if k in known})
    device = device or resolve_device(cfg.device)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device).eval()
    tokenizer = get_tokenizer(str(ckpt_dir))
    return model, tokenizer, cfg, meta, device


def predict(texts, model, tokenizer, cfg, threshold: float, device):
    """Returns (predicted labels 0/1, P(positive)). Applies the same cleaning and truncation as training."""
    from .train import make_loader, predict_proba

    cleaned = [clean_text(t) for t in texts]
    ds = ReviewDataset(cleaned, None, tokenizer, cfg)
    loader = make_loader(ds, None, cfg, tokenizer, train=False, seed=cfg.seed)
    probs, _, _ = predict_proba(model, loader, device)
    return (probs >= threshold).astype(int), probs


def predict_file(input_csv, output_csv, ckpt_dir="model_checkpoint"):
    """Write id,predicted_label for every row of `input_csv`."""
    model, tokenizer, cfg, meta, device = load_checkpoint(ckpt_dir)
    df = load_split(input_csv) if "label" in pd.read_csv(input_csv, nrows=1).columns else pd.read_csv(input_csv, dtype={"id": str})
    preds, probs = predict(df["text"].tolist(), model, tokenizer, cfg, meta["threshold"], device)
    out = pd.DataFrame({"id": df["id"], "predicted_label": preds.astype(int)})
    out.to_csv(output_csv, index=False)
    return out, np.asarray(probs)


def main():
    ap = argparse.ArgumentParser(description="Predict sentiment with the saved checkpoint.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint", default="model_checkpoint")
    args = ap.parse_args()
    out, _ = predict_file(args.input, args.output, args.checkpoint)
    print(f"wrote {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    main()
