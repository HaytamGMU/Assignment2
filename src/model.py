"""Stage 3 -- Pretrained DistilBERT encoder + classification head.

Architecture (DistilBertForSequenceClassification):

    input_ids, attention_mask  (batch, <=512)
        |
    DistilBERT backbone  (pretrained, 66M params)
        token + position embeddings -> 6 transformer blocks
        (768 hidden, 12 attention heads, 3072 feed-forward)
        |
    hidden state of the [CLS] token  (batch, 768)
        |
    CLASSIFICATION HEAD  (new, randomly initialized, ~0.6M params)
        pre_classifier  Linear(768 -> 768) + ReLU
        dropout         p = cfg.head_dropout
        classifier      Linear(768 -> 2)  -> logits [negative, positive]
        |
    softmax -> P(positive);  loss = class-weighted cross-entropy

Two logits + cross-entropy is mathematically the same as one logit + sigmoid/BCE
for binary classification. It is the Hugging Face default and makes class weights simple.

Transfer-learning configurations (cfg.finetune_mode):
  * "frozen": backbone requires_grad=False and kept in eval mode (dropout off), so it
              acts as a fixed feature extractor; only the head learns.
  * "full":   every parameter is trainable (standard fine-tuning).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import LABELS

HEAD_MODULES = ("pre_classifier", "classifier")
NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")


def build_model(cfg):
    """Load pretrained DistilBERT, attach a fresh 2-way head, and apply cfg.finetune_mode.

    Hugging Face prints a notice that `pre_classifier` and `classifier` weights are
    newly initialized. That is expected: the head is the part we train.
    """
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        id2label=dict(LABELS),
        label2id={v: k for k, v in LABELS.items()},
        dropout=cfg.dropout,
        seq_classif_dropout=cfg.head_dropout,
    )
    apply_finetune_mode(model, cfg.finetune_mode)
    return model


def apply_finetune_mode(model, mode: str) -> None:
    """Freeze or unfreeze the backbone. The head is always trainable."""
    if mode not in ("frozen", "full"):
        raise ValueError(f"unknown finetune mode {mode!r}")
    for p in model.base_model.parameters():
        p.requires_grad = mode == "full"
    for name in HEAD_MODULES:
        for p in getattr(model, name).parameters():
            p.requires_grad = True
    model.finetune_mode = mode  # remembered by set_train_mode


def set_train_mode(model) -> None:
    """model.train(), but keep a frozen backbone in eval mode.

    A frozen backbone should behave like a fixed feature extractor, so its
    dropout must stay off; otherwise its features would change every step.
    """
    model.train()
    if getattr(model, "finetune_mode", "full") == "frozen":
        model.base_model.eval()


def count_parameters(model) -> dict:
    """Total / trainable / frozen parameter counts, plus the head's share."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for n in HEAD_MODULES for p in getattr(model, n).parameters())
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "head": head,
        "trainable_pct": round(100 * trainable / total, 2),
    }


def class_weighted_loss(class_weights: torch.Tensor | None, device, label_smoothing: float = 0.0) -> nn.Module:
    """Cross-entropy; with class weights each class contributes equally despite the 3:1 imbalance."""
    w = None if class_weights is None else class_weights.to(device)
    return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)


def param_groups(model, weight_decay: float, lr: float, head_lr: float | None = None) -> list[dict]:
    """Trainable parameters only, as optimizer groups.

    * biases and LayerNorm weights get no weight decay (standard for transformers)
    * the head can use its own learning rate (`head_lr`): it starts from random init,
      while the pretrained backbone should only move a little
    """
    head_lr = lr if head_lr is None else head_lr
    groups = {(h, d): [] for h in (False, True) for d in (True, False)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.split(".")[0] in HEAD_MODULES
        decay = not any(k in name for k in NO_DECAY)
        groups[(is_head, decay)].append(p)
    return [
        {"params": ps, "weight_decay": weight_decay if d else 0.0, "lr": head_lr if h else lr}
        for (h, d), ps in groups.items() if ps
    ]


def head_forward(model, cls_features: torch.Tensor) -> torch.Tensor:
    """Classification head applied to precomputed [CLS] vectors.

    Mirrors DistilBertForSequenceClassification.forward exactly:
    [CLS] -> pre_classifier -> ReLU -> dropout -> classifier.
    Used by the frozen configuration, whose backbone output never changes.
    """
    x = torch.relu(model.pre_classifier(cls_features))
    return model.classifier(model.dropout(x))


def forward_logits(model, batch: dict, device) -> torch.Tensor:
    """Logits (batch, 2) for a collated batch: token batches go through the whole
    model, cached-feature batches ("features" key) only through the head."""
    if "features" in batch:
        return head_forward(model, batch["features"].to(device))
    out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
    return out.logits
