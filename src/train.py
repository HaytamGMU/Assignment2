"""Stage 4 -- Training, cross-validation and final retraining; Stage 6 -- checkpoint saving.

Methodology (CPU-friendly, ~1-2 h total):
  1. Stratified 5-fold CV on train.csv for BOTH configurations (frozen, finetune).
     Each fold: fresh pretrained model -> train on 192 reviews -> validate on 48 each epoch
     -> early stopping on validation macro-F1 (ties: lower val loss).
  2. Compare configurations by mean +- std of the folds' best macro-F1.
  3. From the chosen configuration: number of epochs = median best epoch across folds,
     decision threshold = the one maximizing macro-F1 on out-of-fold probabilities.
  4. Retrain once on ALL 240 reviews with those fixed settings and save the checkpoint.

Training details: AdamW, linear warmup (10%) then linear decay, gradient accumulation
(effective batch 16), gradient-norm clipping, class-weighted cross-entropy.

Frozen configuration: the backbone never changes and its dropout is off, so each
review's [CLS] vector is computed once and cached; only the head is trained on those
vectors. This gives the same result as running the full model every step, far faster.

CV folds are cached to disk after each fold, so an interrupted run resumes where it
stopped instead of starting over.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from . import model as M
from .config import make_config
from .data import compute_class_weights, make_folds, make_weighted_sampler
from .evaluate import best_threshold, compute_metrics
from .tokenization import PadCollator
from .utils import make_generator, resolve_device, seed_worker, set_seed  # noqa: F401


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
def _feature_collate(batch):
    feats, labels = zip(*batch)
    return {"features": torch.stack(feats), "labels": torch.stack(labels)}


def make_loader(dataset, labels, cfg, tokenizer, train: bool, seed: int, features: bool = False):
    """DataLoader over token datasets or cached-feature datasets. Training loaders are seeded."""
    collate = _feature_collate if features else PadCollator(tokenizer.pad_token_id)
    kw = dict(collate_fn=collate, num_workers=cfg.num_workers, worker_init_fn=seed_worker)
    if not train:
        return DataLoader(dataset, batch_size=cfg.eval_batch_size, shuffle=False, **kw)
    gen = make_generator(seed)
    if cfg.use_weighted_sampler:
        return DataLoader(dataset, batch_size=cfg.batch_size, sampler=make_weighted_sampler(labels, gen), **kw)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, generator=gen, **kw)


# --------------------------------------------------------------------------- #
# One epoch / prediction
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, cfg) -> float:
    """One pass over the training data. Returns mean training loss."""
    M.set_train_mode(model)
    optimizer.zero_grad()
    trainable = [p for p in model.parameters() if p.requires_grad]
    total, n = 0.0, 0
    for step, batch in enumerate(loader, 1):
        logits = M.forward_logits(model, batch, device)
        y = batch["labels"].to(device)
        loss = loss_fn(logits, y)
        (loss / cfg.grad_accum_steps).backward()
        total += loss.item() * len(y)
        n += len(y)
        if step % cfg.grad_accum_steps == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return total / n


@torch.no_grad()
def predict_proba(model, loader, device, loss_fn=None):
    """Returns (P(positive) per example, labels or None, mean loss or nan)."""
    model.eval()
    probs, labels, total, n = [], [], 0.0, 0
    for batch in loader:
        logits = M.forward_logits(model, batch, device)
        probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
        if "labels" in batch:
            y = batch["labels"].to(device)
            labels.append(y.cpu())
            if loss_fn is not None:
                total += loss_fn(logits, y).item() * len(y)
                n += len(y)
    y_all = torch.cat(labels).numpy() if labels else None
    return torch.cat(probs).numpy(), y_all, (total / n if n else float("nan"))


# --------------------------------------------------------------------------- #
# Fit (shared by CV folds and the final model)
# --------------------------------------------------------------------------- #
def make_optimizer(model, cfg, updates_per_epoch: int):
    from transformers import get_linear_schedule_with_warmup

    groups = M.param_groups(model, cfg.weight_decay, cfg.learning_rate, cfg.head_learning_rate)
    optimizer = torch.optim.AdamW(groups)
    total = updates_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)
    return optimizer, scheduler


def fit(model, cfg, train_loader, loss_fn, device, val_loader=None, stop_after: int | None = None,
        keep_best_state: bool = False, log_prefix: str = ""):
    """Train with early stopping on val macro-F1 (if val_loader) or for exactly `stop_after` epochs.

    The LR schedule always spans cfg.epochs, so a final model stopped at epoch k sees the
    same learning-rate curve as the CV fold that stopped at epoch k.
    Returns (history list, best dict or None).
    """
    updates = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    optimizer, scheduler = make_optimizer(model, cfg, updates)
    n_epochs = stop_after or cfg.epochs
    history, best, bad = [], None, 0
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, cfg)
        row = {"epoch": epoch, "train_loss": train_loss}
        msg = f"{log_prefix}epoch {epoch:2d} | train loss {train_loss:.4f}"
        if val_loader is not None:
            probs, y, val_loss = predict_proba(model, val_loader, device, loss_fn)
            m = compute_metrics(y, (probs >= 0.5).astype(int))
            row.update(val_loss=val_loss, **{f"val_{k}": v for k, v in m.items()})
            msg += f" | val loss {val_loss:.4f} | val macro-F1 {m['macro_f1']:.3f} | neg recall {m['neg_recall']:.2f}"
            score = (round(m["macro_f1"], 6), -val_loss)
            if best is None or score > best["score"]:
                best = {"score": score, "epoch": epoch, "probs": probs, "metrics": m, "val_loss": val_loss}
                if keep_best_state:
                    best["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
        row["seconds"] = time.time() - t0
        history.append(row)
        print(f"{msg} | {row['seconds']:.0f}s", flush=True)
        if val_loader is not None and stop_after is None and bad >= cfg.early_stopping_patience:
            print(f"{log_prefix}early stop: no improvement for {bad} epochs (best epoch {best['epoch']})")
            break
    if best is not None and keep_best_state:
        model.load_state_dict(best["state"])
    return history, best


# --------------------------------------------------------------------------- #
# Frozen configuration: cached [CLS] features
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_cls_features(model, dataset, tokenizer, cfg, device) -> torch.Tensor:
    """[CLS] vectors (n, 768) from the backbone, in eval mode (deterministic)."""
    model.eval()
    loader = make_loader(dataset, None, cfg, tokenizer, train=False, seed=cfg.seed)
    feats = []
    for i, batch in enumerate(loader, 1):
        out = model.base_model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
        feats.append(out.last_hidden_state[:, 0].cpu())
        if i == 1 or i % 5 == 0 or i == len(loader):
            print(f"extracting [CLS] features: batch {i}/{len(loader)}", flush=True)
    return torch.cat(feats)


def cached_cls_features(cfg, dataset, tokenizer, device, cache_dir) -> torch.Tensor:
    """Extract once, then reuse from disk. Cache key covers model, tokenization and data."""
    key = _hash({"model": cfg.model_name, "trunc": cfg.truncation_strategy, "head": cfg.head_tokens,
                 "tail": cfg.tail_tokens, "max": cfg.max_length, "ids": list(dataset.ids or [])})
    path = Path(cache_dir) / f"cls_features_{key}.pt"
    if path.exists():
        print(f"loaded cached features: {path.name}")
        return torch.load(path)
    m = M.build_model(cfg).to(device)
    feats = extract_cls_features(m, dataset, tokenizer, cfg, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    del m
    return feats


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def _hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _fold_data(cfg, full_ds, features, idx, labels):
    if features is not None:
        return TensorDataset(features[idx], torch.as_tensor(labels[idx], dtype=torch.long))
    return Subset(full_ds, idx)


def cross_validate(experiment: str, df: pd.DataFrame, full_ds, tokenizer, device, cache_dir,
                   seeds=(42,), **overrides) -> dict:
    """Stratified k-fold CV of one configuration. Resumes from per-fold cache files.

    `full_ds` is a ReviewDataset over ALL of `df` (same row order).
    Returns {"history": DataFrame (per epoch), "folds": DataFrame (per fold best),
             "oof": DataFrame (out-of-fold P(positive) per review and seed), "cfg": Config}.
    """
    cfg = make_config(experiment, **overrides)
    labels = df["label"].to_numpy()
    folds = make_folds(df, cfg.n_folds, cfg.seed)  # same folds for every config and seed
    frozen = cfg.finetune_mode == "frozen"
    features = cached_cls_features(cfg, full_ds, tokenizer, device, cache_dir) if frozen else None
    run_key = _hash({"cfg": asdict(cfg), "ids": df["id"].tolist()})
    cache_dir = Path(cache_dir) / "cv"
    cache_dir.mkdir(parents=True, exist_ok=True)

    hist_rows, fold_rows, oof_rows = [], [], []
    for seed in seeds:
        for k, (tr_idx, va_idx) in enumerate(folds):
            path = cache_dir / f"{experiment}_{run_key}_seed{seed}_fold{k}.json"
            if path.exists():
                rec = json.loads(path.read_text())
                print(f"[{experiment} seed {seed} fold {k}] loaded from cache")
            else:
                prefix = f"[{experiment} seed {seed} fold {k + 1}/{len(folds)}] "
                set_seed(seed)
                model = M.build_model(replace(cfg, seed=seed)).to(device)
                cw = compute_class_weights(labels[tr_idx]) if cfg.use_class_weights else None
                loss_fn = M.class_weighted_loss(cw, device, cfg.label_smoothing)
                tr_ds = _fold_data(cfg, full_ds, features, tr_idx, labels)
                va_ds = _fold_data(cfg, full_ds, features, va_idx, labels)
                tr_dl = make_loader(tr_ds, labels[tr_idx], cfg, tokenizer, train=True, seed=seed, features=frozen)
                va_dl = make_loader(va_ds, labels[va_idx], cfg, tokenizer, train=False, seed=seed, features=frozen)
                history, best = fit(model, cfg, tr_dl, loss_fn, device, val_loader=va_dl, log_prefix=prefix)
                rec = {"history": history, "best_epoch": best["epoch"], "best_metrics": best["metrics"],
                       "best_val_loss": best["val_loss"], "val_idx": va_idx.tolist(), "probs": best["probs"].tolist()}
                path.write_text(json.dumps(rec))
                del model
            for h in rec["history"]:
                hist_rows.append({"experiment": experiment, "seed": seed, "fold": k, **h})
            fold_rows.append({"experiment": experiment, "seed": seed, "fold": k, "best_epoch": rec["best_epoch"],
                              "val_loss": rec["best_val_loss"], **rec["best_metrics"]})
            for i, p in zip(rec["val_idx"], rec["probs"]):
                oof_rows.append({"experiment": experiment, "seed": seed, "fold": k, "row": i,
                                 "id": df["id"].iloc[i], "label": int(labels[i]), "prob_pos": p})
    return {"history": pd.DataFrame(hist_rows), "folds": pd.DataFrame(fold_rows),
            "oof": pd.DataFrame(oof_rows), "cfg": cfg}


def summarize_cv(results: dict) -> dict:
    """Mean/std of fold scores, chosen epoch count and OOF-based threshold for one configuration."""
    f, oof = results["folds"], results["oof"]
    thr, thr_f1 = best_threshold(oof["label"], oof["prob_pos"])
    oof_at_05 = compute_metrics(oof["label"], (oof["prob_pos"] >= 0.5).astype(int))
    summary = {
        "macro_f1_mean": f["macro_f1"].mean(), "macro_f1_std": f["macro_f1"].std(ddof=1),
        "balanced_acc_mean": f["balanced_accuracy"].mean(), "neg_recall_mean": f["neg_recall"].mean(),
        "pos_recall_mean": f["pos_recall"].mean(), "accuracy_mean": f["accuracy"].mean(),
        "oof_macro_f1@0.5": oof_at_05["macro_f1"],
        "oof_threshold": thr, "oof_macro_f1@threshold": thr_f1,
        "mean_epoch_seconds": results["history"]["seconds"].mean(),
    }
    summary = {k: round(float(v), 4) for k, v in summary.items()}
    summary["best_epochs"] = [int(e) for e in f["best_epoch"]]
    summary["chosen_epochs"] = int(np.round(np.median(f["best_epoch"])))
    return summary


# --------------------------------------------------------------------------- #
# Final model
# --------------------------------------------------------------------------- #
def train_final(experiment: str, df: pd.DataFrame, full_ds, tokenizer, device, n_epochs: int,
                cache_dir, **overrides):
    """Train the chosen configuration on ALL training reviews for a fixed number of epochs."""
    cfg = make_config(experiment, **overrides)
    labels = df["label"].to_numpy()
    frozen = cfg.finetune_mode == "frozen"
    idx = np.arange(len(df))
    features = cached_cls_features(cfg, full_ds, tokenizer, device, cache_dir) if frozen else None
    set_seed(cfg.seed)
    model = M.build_model(cfg).to(device)
    cw = compute_class_weights(labels) if cfg.use_class_weights else None
    loss_fn = M.class_weighted_loss(cw, device, cfg.label_smoothing)
    ds = _fold_data(cfg, full_ds, features, idx, labels)
    dl = make_loader(ds, labels, cfg, tokenizer, train=True, seed=cfg.seed, features=frozen)
    history, _ = fit(model, cfg, dl, loss_fn, device, stop_after=n_epochs, log_prefix=f"[final {experiment}] ")
    model.eval()
    return model, cfg, pd.DataFrame(history)


def save_checkpoint(model, tokenizer, cfg, out_dir, extra_meta: dict | None = None) -> list[str]:
    """Everything needed to reload and predict, with no retraining:
    model weights + config (save_pretrained), tokenizer files, and training_meta.json
    (training config, decision threshold, CV summary, library versions)."""
    import transformers

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "experiment_config": asdict(cfg),
        "threshold": 0.5,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        **(extra_meta or {}),
    }
    (out / "training_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    return sorted(p.name for p in out.iterdir())


def main():
    raise SystemExit("Run the pipeline from stage1_notebook.ipynb (sections 4 and 6).")


if __name__ == "__main__":
    main()
