# CYSE 499 – Assignment 2: Sentiment Classification with DistilBERT

Binary sentiment classification (0 = negative, 1 = positive) of movie reviews from the
Pang & Lee polarity corpus, using transfer learning from pretrained `distilbert-base-uncased`.

## Results (Stage 1)

| | Value |
|---|---|
| Selected model | DistilBERT with a **frozen backbone** and a trained classification head |
| 5-fold CV macro-F1 (train.csv) | frozen 0.780 ± 0.052, fine-tuned 0.711 ± 0.142 |
| **Public test accuracy** | **0.735** (294 / 400), macro-F1 0.734 |
| Decision threshold | 0.49 (chosen on out-of-fold training predictions) |

Design choices and discussion are in `stage1_notebook.ipynb`, sections S1–S6.

## Repository layout

```
stage1_notebook.ipynb        # full pipeline (sections 1-6) + write-up S1-S6
src/
  config.py                  # all hyperparameters and paths; the two experiment configs
  data.py                    # 1. loading, inspection, whitespace cleaning, stratified folds, class weights
  tokenization.py            # 2. DistilBERT tokenization, head+tail truncation, dynamic padding
  model.py                   # 3. DistilBERT + classification head, frozen/full modes, weighted loss
  train.py                   # 4. 5-fold CV, early stopping, final retrain; 6. checkpoint saving
  evaluate.py                # 5. metrics, threshold, confusion matrix, error analysis
  predict.py                 # inference from model_checkpoint/ (reused in Stage 2)
  utils.py                   # seeding (reproducibility) and device selection
data/train.csv               # 240 reviews (180 pos / 60 neg)
data/public_test.csv         # 400 reviews (200 / 200), evaluation only
data/split_ids.csv           # which CV fold each training review validates in
model_checkpoint/            # trained model, tokenizer, training_meta.json (threshold, config)
public_test_predictions.csv  # id,predicted_label
```

## Setup

The model weights (`model_checkpoint/model.safetensors`, 268 MB) are stored with **Git LFS**.
Install Git LFS before cloning, or the file will be a small text pointer instead of the model:

```bash
git lfs install
git clone https://github.com/HaytamGMU/Assignment2.git
cd Assignment2
git lfs pull            # only needed if the repo was cloned before installing Git LFS
```

Then create an environment (tested with Python 3.14, torch 2.15.0 CPU, transformers 5.27.0 on Windows):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

**Predictions only (no retraining)**, from the saved checkpoint:

```bash
python -m src.predict --input data/public_test.csv --output public_test_predictions.csv
```

For Stage 2, the same command with `--input hidden_test.csv` produces the hidden-test predictions.

**Full pipeline**: open `stage1_notebook.ipynb` and run all cells. It downloads `distilbert-base-uncased`
from Hugging Face on first run (internet needed once) and runs data inspection, 5-fold
cross-validation of both configurations, model selection, final training, public-test evaluation,
and checkpoint saving. On a laptop CPU the fine-tuning cross-validation takes about 2 hours; the
frozen configuration takes a few minutes. Completed CV folds are cached in `outputs/`, so an
interrupted run resumes where it stopped. Seed 42 is fixed throughout; re-running reproduced a
byte-identical checkpoint.

## Rules followed
- `public_test.csv` was never used for training, hyperparameter, seed, or model selection. Selection used
  stratified 5-fold cross-validation on `train.csv` only, with the rule fixed before results were seen.
- No data was manually labeled or modified (preprocessing is whitespace normalization only).
- After the Stage 1 deadline, `stage1_notebook.ipynb` and `model_checkpoint/` are not changed.
