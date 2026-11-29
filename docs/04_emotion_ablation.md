# 04 Emotion-aware component ablation (5 seeds)

**Implementation:** [`kaggle/ablation/build_notebook.py`](../kaggle/ablation/build_notebook.py) → Kaggle
`muhammadfaizanrizwan/emotion-aware-ablation`, T4 × 2, about 8 h.
**Raw results:** `data/ablation_run/results/`; copies of the key tables are in [`tables/`](tables/).

## 1. Design

**Two encoder tracks:**
- **frozen:** public `roberta-base` without training, as in a literal reading of the paper;
- **ft:** `roberta-base` fine-tuned on each seed's training rows (the base implementation).

**Seven feature variants**, each fed to the paper's residual DNN with the training recipe unchanged:

| ID | Features | Dim | Question it answers |
|---|---|---|---|
| V1 | VAE64 + Emo28 + Sent1 | 93 | the base model |
| V2 | PCA64 + Emo28 + Sent1 | 93 | does linear PCA match the VAE? |
| V3 | Raw768 + Emo28 + Sent1 | 797 | is compression needed at all? |
| V4 | VAE64 only | 64 | context alone |
| V5 | Emo28 + Sent1 only | 29 | affective features without context |
| V6 | VAE64 + Emo28 | 92 | contribution of sentiment (V1 − V6) |
| V7 | VAE64 + Sent1 | 65 | contribution of emotion (V1 − V7) |

There are also multinomial logistic-regression references, LR_V1 and LR_V3, on the same features.

**Statistics:**
- mean ± SD and t-based 95 % confidence intervals over 5 seeds;
- paired t-test against V1, with Holm correction per metric;
- TOST equivalence test with a margin of ±0.005 macro-F1;
- McNemar's test per seed on identical test rows;
- paired bootstrap confidence interval on seed 1.

**Explainability:**
- Integrated Gradients (IG) over the DNN inputs, aggregated by feature type (context, emotion, sentiment) and per
  named emotion;
- rank stability of the emotion attributions across seeds (Spearman);
- leave-one-word-out occlusion on the full text pipeline.

**Error audit:** 100 misclassified external posts that are unseen in training (25 per true class) were exported for
two human annotators: `tables/error_audit_sheet.csv`, with `scripts/audit_kappa.py` for Cohen's κ.

## 2. Results: internal test macro-F1 and external macro-F1 (full external set, mean over 5 seeds)

| Variant | Frozen: test F1 | Frozen: ext F1 | Fine-tuned: test F1 | Fine-tuned: ext F1 |
|---|---|---|---|---|
| V1 (base) | 0.9122 | 0.7545 | 0.9751 | 0.8386 |
| V2 PCA | 0.9206 | 0.7584 | 0.9749 | 0.8404 |
| V3 raw 768 | **0.9604** | **0.8170** | 0.9755 | 0.8413 |
| V4 VAE only | 0.9100 | 0.7476 | 0.9749 | 0.8378 |
| V5 emotion + sentiment only | 0.4731 | 0.3510 | 0.4731 | 0.3510 |
| V6 no sentiment | 0.9118 | 0.7531 | 0.9752 | 0.8379 |
| V7 no emotion | 0.9101 | 0.7533 | 0.9751 | 0.8382 |
| LR_V1 | 0.8859 | 0.7520 | 0.9747 | 0.8381 |
| LR_V3 | 0.9440 | 0.7959 | 0.9741 | 0.8378 |
| RoBERTa FT classifier alone | – | – | 0.9752 | 0.8376 |

V5 does not use the encoder, which is why it is identical in both tracks (and in the hate-encoder run).

**Paired tests against V1:**

| Track | Comparison | Δ test macro-F1 | Holm p | TOST p (equivalence) | Interpretation |
|---|---|---|---|---|---|
| frozen | V3 − V1 | +0.0482 | < 0.001 | – | the VAE bottleneck **hurts** a frozen encoder |
| frozen | V2 − V1 | +0.0084 | 0.003 | – | PCA beats the VAE |
| frozen | V6 − V1 (sentiment) | −0.0004 | 0.51 | 0.0002 | equivalent: sentiment adds nothing |
| frozen | V7 − V1 (emotion) | −0.0021 | 0.44 | 0.035 | equivalent: emotion adds nothing |
| frozen | V3 − V1, external macro-F1 | +0.0624 | < 0.001 | – | same effect externally |
| ft | V2, V3, V4, V6, V7 − V1 | −0.0003 … +0.0004 | ≥ 0.89 | ≤ 0.0002 | all **equivalent** within ±0.005 |
| ft | RoBERTa FT alone − V1 | +0.0001 | 0.89 | < 0.0001 | the hybrid head adds nothing to the fine-tuned classifier |
| ft | V5 − V1 | −0.502 | < 0.001 | – | emotion and sentiment alone are weak |

McNemar's test finds no significant per-seed difference for V2, V3, V4, V6 or V7 against V1 in the fine-tuned track
(0 of 5 seeds significant).

**Validation-based selection in the ft track** (mean validation macro-F1): V6 0.97513, V7 0.97504, V1 0.97502,
V4 0.97500, V3 0.97496, V2 0.97478. V6 was the first proposed model. It **ties** with V1 and all transformer
baselines, so it fails the "must beat" requirement, which led to the change described in
[05](05_proposed_solution.md).

## 3. Explainability results

**Integrated Gradients share by feature type** (fraction of total |attribution|):

| Track | Variant | Context | Emotion | Sentiment |
|---|---|---|---|---|
| frozen | V1 | 0.924 | 0.049 | 0.028 |
| ft | V1 | 0.944 | 0.049 | 0.007 |
| ft | V3 | 0.986 | 0.013 | 0.001 |

The model relies on the context vector for more than 94 % of its decisions. Emotions get about 5 %, and sentiment
less than 1 % once the encoder is fine-tuned.

**Emotion rank stability across seeds** (mean Spearman ρ between the per-seed emotion rankings):

| Variant (ft) | not_cb | ethnicity | gender | religion |
|---|---|---|---|---|
| V1 | 0.16 | 0.10 | 0.01 | 0.14 |
| V5 (emotion only) | 0.57 | 0.56 | 0.68 | 0.41 |

In the full model, the emotion rankings are **not stable** across seeds: ρ ≈ 0 to 0.16. Any per-class "emotion
profile" claimed from a single run, as the base paper does, is therefore unreliable. The rankings are stable only
when emotions are the sole input (V5).

**Top attributions in ft V1:** sentiment polarity ranks first for not_cyberbullying and ethnicity, but with large SD
across seeds. Per-emotion attributions are tiny (|mean| < 0.005). The full lists are in
`data/ablation_run/results/emotion_rankings.csv`, and the word-level occlusion examples in `occlusion.csv`.

## 4. Error audit

The 100 audited external errors split into 25 per true class. **62 of the 100 were predicted
`not_cyberbullying`**; the rest were predicted religion 23, gender 9, ethnicity 6. This confirms that missed bullying
dominates the external error.

The annotator columns (`annotator_A_bucket`, `annotator_B_bucket`) are **empty**. Two group members must label each post
independently, before Cohen's κ can be reported with `python scripts/audit_kappa.py`. Do not report a κ value until
then. The buckets are:

| Code | Bucket |
|---|---|
| a | sarcasm or joke |
| b | missing context |
| c | non-abusive profanity |
| d | label-space mismatch (the post fits another class, `age`/`other`, or the gold label looks wrong) |
| e | platform noise (spam, fragments, non-English, encoding) |

This audit is optional for the paper. If there is no time, drop it and do not mention κ.

## 5. What the ablation means for the paper

1. With a fine-tuned encoder, the paper's emotion, sentiment and VAE components contribute **no measurable gain**.
   This is shown by equivalence tests, not just by non-significance.
2. With a frozen encoder, the VAE compression is **harmful** (−4.8 pts), and emotion and sentiment still add nothing.
3. Performance is set by the **encoder**. External generalisation (about 0.84) is the open problem, so improvement
   effort should go to the encoder and the domain shift, not to more hand-crafted affective features.
4. Emotion explanations from a single run are not stable across seeds.
