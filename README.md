# emotion-aware-cyberbullying-ablation

Multi-seed ablation, baseline comparison and explainability study of the emotion-aware hybrid
cyberbullying detector of Musembi et al. (2026), *Discover Artificial Intelligence* 6:842.

The whole methodology runs as one Kaggle GPU notebook:
[`kaggle/ablation/emotion_aware_ablation.ipynb`](kaggle/ablation/emotion_aware_ablation.ipynb)
(Kaggle id `muhammadfaizanrizwan/emotion-aware-ablation`).

## What it does
| Stage | Content |
|---|---|
| Input | Output of the base implementation `muhammadfaizanrizwan/reproduce-musembi2026` (cleaned data, paper-matching splits, emotion + sentiment features) |
| Splits | Seeds 1-5, stratified 80/20 with 12.5 % of the 80 % as validation (same function as the base implementation), redrawn per seed |
| Fine-tuned track (main) | `roberta-base` fine-tuned on each seed's training rows (Kaggle T4 x2), 768-d context vector extracted from it |
| Frozen track | public `roberta-base` without training |
| Ablation | V1 VAE64+Emo+Sent (base), V2 PCA64+Emo+Sent, V3 Raw768+Emo+Sent, V4 VAE only, V5 Emo+Sent only, V6 no sentiment, V7 no emotion; logistic regression on V1/V3. Base-paper residual DNN and training recipe unchanged |
| Baselines (base paper Table 5) | TF-IDF+SVM, TF-IDF+BERT+XGBoost, BERT, DeBERTa-v3, RoBERTa+BiLSTM, fine-tuned RoBERTa alone |
| Statistics | mean +/- SD, t-CI, paired t (Holm), TOST (+/- 0.5 macro-F1 points), McNemar, paired bootstrap |
| Explanations | Integrated Gradients over the 28 named emotions + polarity, rank stability (Spearman); leave-one-word-out occlusion |
| Error audit | 100 misclassified, unseen external posts for two human annotators; `scripts/audit_kappa.py` computes Cohen's kappa |

The proposed model is the variant with the best **validation** macro-F1 (mean over seeds); test and external labels are never used for any choice.

## Run on Kaggle
```bash
python kaggle/ablation/build_notebook.py                      # regenerate notebook + metadata from the builder
kaggle kernels push -p kaggle/ablation --accelerator NvidiaTeslaT4
kaggle kernels status muhammadfaizanrizwan/emotion-aware-ablation
kaggle kernels output muhammadfaizanrizwan/emotion-aware-ablation -p data/ablation_run
```
Edit `build_notebook.py`, not the `.ipynb`. Runtime about 7-9 h on T4 x2.

## Local environment (debug run and analysis only)
The repository path is too long for PyTorch's files on Windows, so the venv lives outside the repo:
```bash
python -m venv ~/.venvs/cb-ablation
~/.venvs/cb-ablation/Scripts/python -m pip install -r requirements.txt
```
A quick code-path test on 1,200 posts (CPU, numbers meaningless) needs the base run's output in `data/base_run/`
(`kaggle kernels output muhammadfaizanrizwan/reproduce-musembi2026 -p data/base_run`):
```bash
CB_ROOT=. ~/.venvs/cb-ablation/Scripts/python kaggle/ablation/debug_run.py
```
