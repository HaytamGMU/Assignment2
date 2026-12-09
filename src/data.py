"""Stage 1 -- Dataset loading, inspection and preprocessing.

Design principle: change the review text as little as possible. DistilBERT was
pretrained on raw English text and its own tokenizer handles casing (uncased
model), punctuation and subwords, so classic NLP preprocessing (stop-word
removal, stemming, punctuation stripping) would *remove* signal it can use,
e.g. "not", "!" or "n't". The only cleanup is whitespace normalization.

Class imbalance (180 pos / 60 neg) is handled here in two ways:
  * stratified 5-fold cross-validation, so every validation fold keeps the 3:1 ratio
  * inverse-frequency class weights for the loss (computed on the TRAIN part only)
An optional weighted sampler is also provided; use it *instead of* class weights,
not together, or the minority class would be corrected for twice.

public_test.csv is never passed to anything in this module except load_split.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

REQUIRED_COLUMNS = ["id", "text", "label"]
VALID_LABELS = {0, 1}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_split(path: str | Path) -> pd.DataFrame:
    """Read a CSV and validate it: required columns, labels in {0, 1}, unique ids.

    Raises ValueError on any schema problem so bad data fails loudly
    instead of silently training on it.
    """
    df = pd.read_csv(path, dtype={"id": str, "text": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids found")
    bad = set(df["label"].dropna().unique()) - VALID_LABELS
    if bad:
        raise ValueError(f"{path}: unexpected labels {bad}")
    df["label"] = df["label"].astype(int)
    return df


# --------------------------------------------------------------------------- #
# Inspection
# --------------------------------------------------------------------------- #
def inspect_dataset(df: pd.DataFrame, name: str = "dataset") -> dict:
    """Return a summary dict: size, class counts, missing values, duplicates, lengths."""
    words = df["text"].fillna("").str.split().str.len()
    chars = df["text"].fillna("").str.len()
    counts = df["label"].value_counts().sort_index()
    return {
        "name": name,
        "n_rows": len(df),
        "class_counts": counts.to_dict(),
        "class_ratio_pos_to_neg": round(counts.get(1, 0) / max(counts.get(0, 1), 1), 2),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
        "empty_texts": int((df["text"].fillna("").str.strip() == "").sum()),
        "words": words.describe(percentiles=[0.1, 0.5, 0.9]).round(1).to_dict(),
        "chars": chars.describe(percentiles=[0.5]).round(1).to_dict(),
        "words_by_class": words.groupby(df["label"]).median().to_dict(),
    }


def check_overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Leakage check: shared ids or identical texts between two splits."""
    return {
        "shared_ids": len(set(a["id"]) & set(b["id"])),
        "shared_texts": len(set(a["text"]) & set(b["text"])),
    }


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Whitespace-only normalization: CRLF/newlines/tabs/repeated spaces -> one space.

    Words, punctuation, casing and spelling are left untouched (the assignment
    also forbids rewriting examples). The uncased DistilBERT tokenizer does its
    own lowercasing and punctuation splitting.
    """
    if not isinstance(text, str):
        return ""
    return _WHITESPACE.sub(" ", text).strip()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a cleaned `text` column. Rows are never dropped or relabeled."""
    out = df.copy()
    out["text"] = out["text"].map(clean_text)
    return out


# --------------------------------------------------------------------------- #
# Splitting (train.csv only)
# --------------------------------------------------------------------------- #
def make_train_val_split(df: pd.DataFrame, val_fraction: float, seed: int):
    """Stratified split of train.csv into (train_df, val_df), preserving the 3:1 ratio."""
    train_df, val_df = train_test_split(
        df, test_size=val_fraction, stratify=df["label"], random_state=seed, shuffle=True
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def make_folds(df: pd.DataFrame, n_folds: int, seed: int):
    """Stratified k-fold (train_idx, val_idx) pairs: steadier validation on 240 rows."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(df)), df["label"]))


def save_fold_ids(df: pd.DataFrame, folds, path: str | Path) -> pd.DataFrame:
    """Record which validation fold every training review belongs to (reproducibility audit)."""
    fold_of = np.empty(len(df), dtype=int)
    for k, (_, val_idx) in enumerate(folds):
        fold_of[val_idx] = k
    out = df[["id", "label"]].assign(val_fold=fold_of)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def save_split_ids(train_df: pd.DataFrame, val_df: pd.DataFrame, path: str | Path) -> None:
    """Record which ids went to train/val so the exact split can be audited and reused."""
    ids = pd.concat(
        [train_df[["id", "label"]].assign(split="train"), val_df[["id", "label"]].assign(split="val")]
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ids.to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Class-imbalance helpers
# --------------------------------------------------------------------------- #
def compute_class_weights(labels, num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency ("balanced") weights: n_samples / (n_classes * count_c).

    With 144 pos / 48 neg in the training part -> neg = 2.0, pos ~= 0.667,
    so each class contributes equally to the loss in total.
    """
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(float)
    if (counts == 0).any():
        raise ValueError(f"a class has no examples: counts={counts}")
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float)


def make_weighted_sampler(labels, generator: torch.Generator | None = None):
    """Alternative to class weights: oversample the minority class within each epoch."""
    from torch.utils.data import WeightedRandomSampler

    labels = np.asarray(labels)
    class_w = compute_class_weights(labels).numpy()
    sample_w = torch.tensor(class_w[labels], dtype=torch.double)
    return WeightedRandomSampler(sample_w, num_samples=len(labels), replacement=True, generator=generator)
