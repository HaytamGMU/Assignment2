# CYSE 499 – Assignment 2: Sentiment Classification with DistilBERT

Binary sentiment classification (0 = negative, 1 = positive) of movie reviews from the
Pang & Lee polarity corpus, using transfer learning from pretrained `distilbert-base-uncased`.

> Status: data preparation, tokenization, model, training (5-fold CV) and checkpointing implemented; evaluation (section 5) in progress.

## Repository layout

```
stage1_notebook.ipynb        # main deliverable: pipeline + S1–S6 writeup
src/
  config.py                  # all hyperparameters and paths
  data.py                    # 1. dataset loading, cleaning, stratified train/val split
  tokenization.py            # 2. DistilBERT tokenization, long-review strategy
  model.py                   # 3. DistilBERT + binary classification head, weighted loss
  train.py                   # 4. 5-fold CV, early stopping, final retrain; 6. checkpoint saving
  utils.py                   # seeding (reproducibility) and device selection
  evaluate.py                # 5. metrics, threshold, confusion matrix
  predict.py                 # inference from model_checkpoint/ (reused in Stage 2)
data/train.csv               # 240 reviews (180 pos / 60 neg)
data/public_test.csv         # 400 reviews (200 / 200), evaluation only
model_checkpoint/            # saved model + tokenizer + metadata
public_test_predictions.csv  # id,predicted_label
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads `distilbert-base-uncased` (~255 MB) from Hugging Face.

## Run

```bash
jupyter notebook stage1_notebook.ipynb         # full pipeline: data -> CV -> final model -> checkpoint
python -m src.predict --input data/public_test.csv --output public_test_predictions.csv   # inference only
```

Training runs on a CPU (a GPU or Apple MPS is used automatically when available).
The fine-tuning cross-validation takes roughly 1–2 hours on a laptop CPU. Each finished fold is cached in
`outputs/cv/`, so an interrupted run resumes where it stopped.

## Rules I follow
- `public_test.csv` is never used for training, hyperparameter, seed, or model selection. Selection uses a stratified validation split of `train.csv` only.
- No data is manually labeled or modified.
- After the Stage 1 deadline, `stage1_notebook.ipynb` and `model_checkpoint/` are not changed.
