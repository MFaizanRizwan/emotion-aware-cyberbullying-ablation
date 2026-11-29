# 02 Data, preprocessing, environment, configuration, fairness

## 1. Datasets (public, Kaggle)

| Role | Kaggle dataset | Raw size | Classes |
|---|---|---|---|
| **Primary** (train / val / test) | `momo12341234/cyberbully-detection-dataset` | 99,990 posts | not_cyberbullying 50,000; ethnicity/race 17,000; gender/sexual 17,000; religion 15,990 |
| **External** (cross-dataset test) | `andrewmvd/cyberbullying-classification` (Twitter, 6 classes) | 47,692 posts (47,398 after cleaning) | not_cyberbullying, ethnicity, gender, religion, age, other_cyberbullying |

**Label mapping**, from the primary dataset's labels to ours:
- ethnicity/race → ethnicity
- gender/sexual → gender

**External 4-class view:** only the 4 shared classes, 31,764 posts. The class shares are not_cyberbullying 24.7 %,
ethnicity 25.1 %, gender 25.0 %, religion 25.2 %.

**External binary view:** age and other_cyberbullying count as bullying.

The primary data is about 50 % not_cyberbullying, while the external 4-class data is about 25 %. This difference in
class priors is what the calibration step corrects.

**Overlap:** 5,628 external posts (about 18 % of the 4-class view) also occur, after cleaning, in the primary
training data. We therefore always report external accuracy on **unseen** posts as well.

## 2. Preprocessing (identical to the base reproduction; nothing re-cleaned later)

Order of steps:
1. ftfy, HTML unescape, NFKC normalisation;
2. lowercase;
3. remove links;
4. mentions → `USER`;
5. hashtags → `HASHTAG_word`;
6. severity tokens (SWEAR, SWEARMILD, SWEARSEVERE, SLURRACIST) from a profanity lexicon, as in the paper;
7. whitespace normalisation.

**Other details:**
- **Meaningless rows** (no letters left apart from `USER`) are dropped.
- **Resampling:** `not_cyberbullying` is down-sampled at random (seed 42) to the bullying total, giving **99,980
  posts**. This is an exact match to the paper's count, as are the per-class counts.
- **Max sequence length:** 128 tokens.
- **Duplicates:** 210 rows have duplicated clean text and 0 conflicting labels. They are reported but not removed,
  as in the paper.

## 3. Splits

**Base reproduction (seed 42):** stratified split of train 69,986 / validation 9,998 / test 19,996. These are exactly
the paper's sizes: 20 % test, then 12.5 % of the remainder as validation.

**Multi-seed experiments (seeds 1–5):**
- The same split function is redrawn per seed.
- Every model, the baselines and the proposed one, uses **identical rows per seed**.
- The notebooks assert that the test indices are equal across runs.

**External split for post-processing:**
- The 31,764 4-class external posts are split **once**, stratified by class, into **ext-dev 15,882 / ext-test
  15,882** (random_state 2026).
- Calibration biases and gate thresholds are fitted on ext-dev only, and **all external numbers for the proposed
  pipeline are on ext-test**.

## 4. Features reused from the base implementation

| Feature | Model | Dim |
|---|---|---|
| Emotion | `SamLowe/roberta-base-go_emotions` (sigmoid, multi-label) | 28 |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment` → probabilities neg/neu/pos, polarity = pos − neg, confidence | 5 (the model uses polarity only) |
| Context | `roberta-base`; mean of the last 4 hidden layers; 0.5 × (masked mean-pool + [CLS]) | 768 |

## 5. Hardware and software

| Item | Value |
|---|---|
| Training platform | Kaggle Notebooks, 2 × NVIDIA Tesla T4 (16 GB each), DataParallel |
| Post-processing | Local CPU (Windows 11 laptop, no GPU); every script runs in < 2 min |
| Python / OS (Kaggle) | Python 3.13, Linux |
| Libraries (Kaggle) | PyTorch 2.11.0 (CUDA 13.0), transformers 5.20.2, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, captum 0.9.0, xgboost |
| Local libraries | numpy, pandas, scipy, scikit-learn, pyarrow, matplotlib |
| Kaggle CLI | 2.2.5 (push / status / output of the notebooks) |

## 6. Configuration

### 6.1 Transformer fine-tuning (identical for RoBERTa, BERT, DeBERTa-v3, RoBERTa+BiLSTM, HateRoBERTa)

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 2e-5, weight decay 0.01 (not on bias / LayerNorm) |
| Batch size | 32 |
| Schedule | 6 % linear warm-up, linear decay |
| Gradient clipping | 1.0 |
| Precision | fp16 with GradScaler; checkpoints stored in fp16 (DeBERTa-v3) are cast to fp32 first |
| Max length | 128 |
| Epochs | 1–5 for roberta-base and the baselines; 1–3 for HateRoBERTa. The best epoch is chosen by validation macro-F1. |

### 6.2 Base model heads

| Component | Settings |
|---|---|
| VAE | 768 → 512 → 256 → 64, mirrored decoder; BatchNorm, LeakyReLU 0.2, dropout 0.1; loss = summed squared error + KL (β = 1); Adam 1e-3, batch 256, 30 epochs; latent mean μ used as features; input standardisation chosen on validation |
| Residual DNN | BatchNorm + Dropout 0.3 → 512 SiLU (dropout 0.5) → 256 SiLU + skip from input (dropout 0.4) → 128 Mish + skip from block 1 (dropout 0.3) → softmax |
| DNN training | AdamW 3e-4, weight decay 1e-5, OneCycleLR, Mixup α = 0.4, label smoothing 0.1, batch 256, ≤ 100 epochs, early stopping on validation macro-F1 (patience 7) |

### 6.3 Classical baselines

| Baseline | Settings |
|---|---|
| TF-IDF + SVM | word 1–2-grams, 20,000 features, sublinear tf, min_df 2, fitted on training rows; LinearSVC (C = 1) |
| TF-IDF + BERT + XGBoost | the TF-IDF matrix plus a frozen `bert-base-uncased` mean-pooled 768-d embedding; XGBoost (hist, depth 6, lr 0.1, ≤ 1,000 trees, early stopping on validation log-loss after 30 rounds) |

### 6.4 Post-processing (CPU)

| Step | Settings |
|---|---|
| Calibration | 3 free class-bias offsets (not_cyberbullying fixed at 0), L-BFGS-B minimisation of ext-dev log-loss |
| Ensemble | equal-weight mean of class probabilities, no tuned weights |
| Sentiment gate | τ ∈ {0.50, 0.55, …, 0.95, never}, chosen by ext-dev accuracy, with ties going to "never" |

## 7. Fairness and reproducibility measures (state these in Sec. 1.7)

1. **Same rows.** Each seed uses identical train/val/test rows for all models, asserted in code.
2. **Same budget.** All transformers use the same fine-tuning routine. One exception is disclosed: HateRoBERTa used
   ≤ 3 epochs.
3. **Five seeds** for the base model, the proposed model and the main baselines. BERT, DeBERTa-v3 and
   RoBERTa+BiLSTM have one seed each (40–70 GPU-minutes per run); this is disclosed.
4. **No test labels in any choice.** Selection rules were written in the scripts' docstrings before the runs.
5. **Equal treatment.** Identical calibration for every model; raw results reported too.
6. **Fixed seeds** for splits, models and post-processing (2026 for the external split).
7. **Versions recorded.** Library versions and the GPU type are saved in each run's `results/environment.json`.
8. **Everything public.** All notebooks are generated from builder scripts in git. Kaggle outputs can be downloaded
   with `kaggle kernels output`.

## 8. How to reproduce (execution instructions for the code submission)

```bash
# 1. base paper reproduction (repository cyberbullying-research)
kaggle kernels push -p notebooks/reproduce_base --accelerator NvidiaTeslaT4        # about 4 h on T4 x2

# 2. ablation + baselines (this repository)
python kaggle/ablation/build_notebook.py
kaggle kernels push -p kaggle/ablation --accelerator NvidiaTeslaT4                 # about 7-9 h

# 3. hate-speech encoder
python kaggle/domain/build_notebook.py
kaggle kernels push -p kaggle/domain --accelerator NvidiaTeslaT4                   # about 2.5 h

# 4. download outputs
kaggle kernels output muhammadfaizanrizwan/reproduce-musembi2026 -p data/base_run
kaggle kernels output muhammadfaizanrizwan/emotion-aware-ablation -p data/ablation_run
kaggle kernels output muhammadfaizanrizwan/hate-encoder-cyberbullying -p data/domain_run

# 5. post-processing and figures (CPU, about 1 min each)
python scripts/external_calibration.py data/ablation_run/preds data/domain_run/preds
python scripts/sentiment_gate.py
python scripts/ensemble.py
python scripts/make_paper_figures.py
```

Dependencies are in [`requirements.txt`](../requirements.txt). The local scripts additionally need `pyarrow` and
`matplotlib`.

**Runtimes (measured):**
- Fine-tuning roberta-base: about 39.5 min per seed.
- Fine-tuning HateRoBERTa: about 23 min per seed (3 epochs).
- BERT 37 min, DeBERTa-v3 66 min, RoBERTa+BiLSTM 43 min (seed 1).
- 5-fold CV of the base model: about 33 min per fold.
