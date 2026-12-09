"""Central configuration for Assignment 2 (DistilBERT sentiment classifier).

All hyperparameters live here so the notebook and scripts share one source of truth.
Every choice is made using the *validation split from train.csv only*,
never public_test.csv (assignment rule).

Two transfer-learning configurations are compared (see EXPERIMENTS below):
  * "frozen"   -- DistilBERT backbone frozen, only the classification head trains
  * "finetune" -- the whole network (backbone + head) trains
Both share the same data split, seed, tokenization and head architecture.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
PUBLIC_TEST_CSV = DATA_DIR / "public_test.csv"
CHECKPOINT_DIR = ROOT / "model_checkpoint"
OUTPUT_DIR = ROOT / "outputs"
PUBLIC_PRED_CSV = ROOT / "public_test_predictions.csv"
SPLIT_IDS_CSV = DATA_DIR / "split_ids.csv"   # record of the train/val split

LABELS = {0: "negative", 1: "positive"}
FINETUNE_MODES = ("frozen", "full")


@dataclass
class Config:
    # --- Pretrained backbone (transfer learning, no LM pretraining) ---
    model_name: str = "distilbert-base-uncased"
    num_labels: int = 2
    finetune_mode: str = "full"      # "frozen" = head only, "full" = backbone + head

    # --- Classification head ---
    dropout: float = 0.1             # dropout inside the transformer blocks
    head_dropout: float = 0.2        # dropout before the final classifier layer
    label_smoothing: float = 0.0

    # --- Tokenization ---
    max_length: int = 512            # DistilBERT positional limit
    truncation_strategy: str = "head_tail"  # "head" or "head_tail" (see tokenization.py)
    head_tokens: int = 128           # used by head_tail
    tail_tokens: int = 382           # 128 + 382 + [CLS] + [SEP] = 512
    chunk_stride: int = 128          # overlap for encode_chunks (optional comparison)

    # --- Validation split (carved from train.csv) ---
    n_folds: int = 5                 # stratified k-fold CV on train.csv (48 val reviews per fold)
    val_fraction: float = 0.2        # only for the optional single holdout split
    seed: int = 42                   # fixed BEFORE any results are seen

    # --- Imbalance handling ---
    use_class_weights: bool = True   # weighted cross-entropy (60 neg vs 180 pos)
    use_weighted_sampler: bool = False  # alternative to class weights; never use both
    tune_threshold_on_val: bool = True

    # --- Training ---
    learning_rate: float = 2e-5
    head_learning_rate: float | None = None  # None -> same as learning_rate
    weight_decay: float = 0.01
    batch_size: int = 8
    eval_batch_size: int = 16
    num_workers: int = 0             # 0 is safest on Windows/Jupyter and fully reproducible
    grad_accum_steps: int = 2
    epochs: int = 6
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 2
    device: str = "auto"             # "cpu", "cuda", "mps", or "auto"

    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.finetune_mode not in FINETUNE_MODES:
            raise ValueError(f"finetune_mode must be one of {FINETUNE_MODES}")
        if self.use_class_weights and self.use_weighted_sampler:
            raise ValueError("use class weights OR a weighted sampler, not both")
        if self.truncation_strategy == "head_tail" and self.head_tokens + self.tail_tokens != self.max_length - 2:
            raise ValueError("head_tokens + tail_tokens must equal max_length - 2")


# Settings that differ between the two configurations. Everything else is shared.
#  * frozen:   only ~0.6M head parameters learn from random init -> a much larger
#              learning rate and more epochs are needed (standard for linear probing).
#  * finetune: 67M pretrained parameters move -> small LR (2e-5, the range recommended
#              for BERT-family models) and few epochs to avoid overfitting 192 reviews.
#              The randomly initialized head gets a higher LR (1e-4) so it can catch up.
EXPERIMENTS = {
    "frozen": dict(finetune_mode="frozen", learning_rate=1e-3, epochs=20, early_stopping_patience=4),
    "finetune": dict(finetune_mode="full", learning_rate=2e-5, head_learning_rate=1e-4,
                     epochs=6, early_stopping_patience=2),
}


def make_config(experiment: str, **overrides) -> Config:
    """Config for one of the EXPERIMENTS, with optional overrides."""
    if experiment not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {experiment!r}; choose from {list(EXPERIMENTS)}")
    return replace(Config(), **{**EXPERIMENTS[experiment], **overrides})
