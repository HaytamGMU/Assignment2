"""Stage 5 -- Performance evaluation.

Used for (a) model selection on validation folds during training and (b) the one-time
public test report in notebook S4. Public test results must NOT feed back into
any training or model-selection decision.

Primary selection metric: macro-F1. Validation folds keep the 3:1 imbalance while the
test sets are balanced, so plain accuracy would reward a model that leans positive.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred) -> dict:
    """accuracy, balanced accuracy, macro-F1 and per-class precision/recall/F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f.mean()),
        "neg_precision": float(p[0]), "neg_recall": float(r[0]), "neg_f1": float(f[0]),
        "pos_precision": float(p[1]), "pos_recall": float(r[1]), "pos_f1": float(f[1]),
    }


def best_threshold(y_true, pos_probs, grid=None) -> tuple[float, float]:
    """Decision threshold on P(positive) that maximizes macro-F1.

    Fit on OUT-OF-FOLD validation probabilities (all 240 training reviews, each scored by
    a model that never trained on it). Ties are broken toward 0.5, the neutral default.
    Returns (threshold, macro_f1_at_threshold).
    """
    y_true, pos_probs = np.asarray(y_true), np.asarray(pos_probs)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    scored = [(compute_metrics(y_true, (pos_probs >= t).astype(int))["macro_f1"], -abs(t - 0.5), t) for t in grid]
    f1, _, t = max(scored)
    return float(t), float(f1)


def confusion(y_true, y_pred) -> np.ndarray:
    """2x2 confusion matrix, rows = true [neg, pos], columns = predicted [neg, pos]."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def plot_confusion_matrix(y_true, y_pred, title: str, out_path=None, ax=None):
    """Annotated 2x2 confusion matrix (counts and row percentages)."""
    import matplotlib.pyplot as plt

    cm = confusion(y_true, y_pred)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    names = ["negative", "positive"]
    ax.set_xticks([0, 1], [f"pred {n}" for n in names])
    ax.set_yticks([0, 1], [f"true {n}" for n in names])
    row = cm.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            pct = 100 * cm[i, j] / max(row[i, 0], 1)
            ax.text(j, i, f"{cm[i, j]}\n({pct:.0f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_title(title)
    if out_path is not None:
        ax.figure.tight_layout()
        ax.figure.savefig(out_path, dpi=120)
    return cm


def error_examples(df, y_pred, probs, k: int = 3, chars: int = 300):
    """The k most confident mistakes per true class, with the start and end of each review.

    `df` needs id, text, label. Confidence = distance of P(positive) from the threshold side.
    """
    import pandas as pd

    out = df[["id", "label"]].copy()
    out["pred"], out["prob_pos"] = y_pred, probs
    out["words"] = df["text"].str.split().str.len()
    out["start"] = df["text"].str[:chars]
    out["end"] = df["text"].str[-chars:]
    wrong = out[out["label"] != out["pred"]].copy()
    wrong["confidence"] = (wrong["prob_pos"] - 0.5).abs()
    parts = [wrong[wrong["label"] == lab].nlargest(k, "confidence") for lab in (0, 1)]
    return pd.concat(parts).drop(columns="confidence")


def error_rate_by_length(df, y_pred, bins=(0, 400, 600, 800, 1000, 10_000)):
    """Error rate per review-length bucket (words), to see whether truncation hurts long reviews."""
    import pandas as pd

    words = df["text"].str.split().str.len()
    bucket = pd.cut(words, bins=list(bins), right=False)
    wrong = (df["label"].to_numpy() != np.asarray(y_pred)).astype(int)
    return (pd.DataFrame({"bucket": bucket, "wrong": wrong})
            .groupby("bucket", observed=True)["wrong"].agg(reviews="size", errors="sum", error_rate="mean")
            .round(3))
