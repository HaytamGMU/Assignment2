"""Stage 2 -- DistilBERT tokenization.

Problem: DistilBERT reads at most 512 tokens, but the median review is ~950
WordPiece tokens and >90% of reviews are longer than 512.

Strategies (cfg.truncation_strategy):
  * "head"      -- keep the first 510 tokens (standard truncation)
  * "head_tail" -- keep the first `head_tokens` + last `tail_tokens` (default 128 + 382).
                   Reviews usually set up the film at the start and give the verdict at
                   the end, which plain truncation throws away. Head+tail truncation was the
                   best-performing truncation method for long movie reviews (IMDb) in
                   Sun et al., 2019, "How to Fine-Tune BERT for Text Classification?".
                   Chosen from that literature, NOT from public-test results.
  * chunks      -- `encode_chunks` splits a review into overlapping windows; a later
                   stage can average logits per review if we want to compare on the val split.

Every encoded review is [CLS] + body + [SEP], with body <= 510 tokens.
Padding is dynamic (per batch), which makes CPU training faster than padding everything to 512.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import make_weighted_sampler
from .utils import make_generator, seed_worker

N_SPECIAL = 2  # [CLS] and [SEP]


def add_special_tokens(body: list[int], tokenizer) -> list[int]:
    """[CLS] + body + [SEP] (explicit, so it works on transformers 4.x and 5.x)."""
    return [tokenizer.cls_token_id] + list(body) + [tokenizer.sep_token_id]


def get_tokenizer(model_name: str):
    """DistilBERT WordPiece tokenizer (fast). `model_name` may also be a local checkpoint dir."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


# --------------------------------------------------------------------------- #
# Truncation
# --------------------------------------------------------------------------- #
def truncate_ids(ids: list[int], strategy: str, max_length: int, head: int, tail: int) -> list[int]:
    """Cut a token-id list (no special tokens) down to max_length - 2 tokens."""
    budget = max_length - N_SPECIAL
    if len(ids) <= budget:
        return ids
    if strategy == "head":
        return ids[:budget]
    if strategy == "head_tail":
        if head + tail != budget:
            raise ValueError(f"head ({head}) + tail ({tail}) must equal {budget}")
        return ids[:head] + ids[-tail:]
    raise ValueError(f"unknown truncation strategy: {strategy!r}")


def tokenize_texts(texts, tokenizer, cfg) -> tuple[list[list[int]], np.ndarray]:
    """Tokenize all texts once and apply truncation.

    Returns (input_ids per review incl. special tokens, original body lengths in tokens).
    """
    enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)
    lengths = np.array([len(ids) for ids in enc["input_ids"]])
    out = []
    for ids in enc["input_ids"]:
        body = truncate_ids(ids, cfg.truncation_strategy, cfg.max_length, cfg.head_tokens, cfg.tail_tokens)
        out.append(add_special_tokens(body, tokenizer))
    return out, lengths


def encode_chunks(text: str, tokenizer, max_length: int, stride: int) -> list[list[int]]:
    """Split one review into overlapping windows of <= max_length tokens (with specials).

    `stride` = number of tokens shared by consecutive windows.
    """
    ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    budget = max_length - N_SPECIAL
    step = budget - stride
    if step <= 0:
        raise ValueError("stride must be smaller than max_length - 2")
    starts = range(0, max(len(ids) - stride, 1), step)
    return [add_special_tokens(ids[s : s + budget], tokenizer) for s in starts]


# --------------------------------------------------------------------------- #
# Dataset / batching
# --------------------------------------------------------------------------- #
class ReviewDataset(Dataset):
    """Pre-tokenized reviews. `labels` may be None for unlabeled (inference) data."""

    def __init__(self, texts, labels, tokenizer, cfg, ids=None):
        self.input_ids, self.orig_lengths = tokenize_texts(texts, tokenizer, cfg)
        self.labels = None if labels is None else [int(y) for y in labels]
        self.ids = None if ids is None else list(ids)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {"input_ids": self.input_ids[idx]}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item

    def truncation_stats(self, max_length: int = 512) -> dict:
        L = self.orig_lengths
        return {
            "median_tokens": int(np.median(L)),
            "p90_tokens": int(np.percentile(L, 90)),
            "max_tokens": int(L.max()),
            "share_truncated": round(float((L > max_length - N_SPECIAL).mean()), 3),
        }


class PadCollator:
    """Pad each batch to its own longest sequence and build the attention mask."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        width = max(len(b["input_ids"]) for b in batch)
        input_ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
        return out


def make_dataloaders(train_ds: ReviewDataset, val_ds: ReviewDataset, tokenizer, cfg):
    """Seeded DataLoaders. Training is shuffled (or weight-sampled), validation is not."""
    collate = PadCollator(tokenizer.pad_token_id)
    common = dict(collate_fn=collate, num_workers=cfg.num_workers, worker_init_fn=seed_worker)
    gen = make_generator(cfg.seed)
    if cfg.use_weighted_sampler:
        sampler = make_weighted_sampler(train_ds.labels, generator=gen)
        train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, **common)
    else:
        train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=gen, **common)
    val_dl = DataLoader(val_ds, batch_size=cfg.eval_batch_size, shuffle=False, **common)
    return train_dl, val_dl
