# 03 Base-paper reproduction, gap analysis, and baselines

## 1. Base-paper reproduction (single split, seed 42)

**Implementation:** Kaggle notebook `muhammadfaizanrizwan/reproduce-musembi2026`, written from scratch from the paper.
Where the paper is silent, the choices made are listed in the base run's `results/assumptions.md`. The main ones:
- 128 max tokens;
- context vector = 0.5 × (mean-pool + CLS) over the last 4 layers;
- RoBERTa fine-tuned on training rows with lr 2e-5, best epoch of 1–5 on validation;
- VAE input standardisation chosen on validation;
- only the sentiment polarity enters the 93-d vector.

| Metric | Ours | Reported in paper |
|---|---|---|
| Internal test accuracy | **0.9786** [0.9765, 0.9805] | 0.9949 [0.9932, 0.9961] |
| Internal test macro-F1 | **0.9767** [0.9743, 0.9787] | 0.9941 [0.9928, 0.9953] |
| 5-fold CV accuracy | 0.9764 ± 0.0018 | 0.9946 ± 0.0003 |
| 5-fold CV macro-F1 | 0.9744 ± 0.0019 | 0.9939 ± 0.0003 |
| Macro-F1 without the emotion features | 0.9762 | 0.965 |
| External 4-class accuracy | 0.8451 | 0.9591 |
| External 4-class macro-F1 | 0.8434 | 0.9412 |
| External accuracy on posts unseen in training | 0.8132 (posts seen in training: 0.9934) | – |

The confidence intervals are 95 % bootstrap intervals (1,000 resamples). The CV fine-tunes RoBERTa again inside every
fold.

**External per-class results (base model, seed 42):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| not_cyberbullying | 0.674 | 0.879 | 0.763 |
| ethnicity | 0.961 | 0.883 | 0.920 |
| gender | 0.917 | **0.627** | 0.745 |
| religion | 0.904 | 0.991 | 0.945 |

Of the 7,953 gender posts, 2,552 are predicted not_cyberbullying. **Gender bullying is the main failure mode**, and it
is exactly what the proposed solution later improves.

Figures: `figures/base_confusion_main.png`, `figures/base_confusion_external.png`, `figures/base_finetune_curve.png`,
`figures/base_vae_loss.png`, `figures/base_dnn_training.png`.

### 1.1 Extensions inside the base reproduction (not in the paper)

- **Unsupervised prior correction:** temperature scaling plus EM re-estimation of the external class priors, using no
  labels (Saerens et al., 2002). External accuracy goes from 0.8451 to 0.8448, so **no gain**. EM estimated a
  not_cyberbullying prior of 0.31 against a true 0.247, so without labels the shift was only partly recovered. This
  motivated the *supervised* ext-dev calibration used in the proposal.
- **Domain adaptation with external labels** on a locked split. External posts were de-duplicated and those also in
  the primary data removed, leaving 21,639 posts, split into pool 10,819 / val 2,164 / locked test 8,656. RoBERTa was
  fine-tuned further on N labelled pool posts mixed with primary posts.

  | Setting | Locked-test external acc | Primary test acc |
  |---|---|---|
  | Paper method, no adaptation | 0.7912 | 0.9786 |
  | + prior correction | 0.7951 | 0.9786 |
  | Adapted, 500 labels | 0.8276 | 0.9759 |
  | Adapted, 2,000 labels | 0.8767 | 0.9752 |
  | Adapted, 10,819 labels | 0.9147 | 0.9751 |

  These numbers come from a **different external split** (overlap removed), so they cannot be compared directly with
  the 0.87 of the proposal. They show that target-domain labels help a lot. Re-running full fine-tuning per baseline
  under this protocol was beyond the time budget; list it as future work.

## 2. Gap analysis: why we do not reach 0.9941

Source: repository `cyberbullying-research`, `results/investigate_gap/findings.md` (Kaggle run `cb-gap-investigation`).

| Configuration | Test acc | Test macro-F1 | External acc |
|---|---|---|---|
| E1a Frozen RoBERTa, paper pipeline | 0.9287 | 0.9164 | 0.7559 |
| E2 Fine-tuned RoBERTa classifier alone | 0.9785 | 0.9765 | 0.8404 |
| E2a Fine-tuned RoBERTa → paper's VAE + DNN | 0.9788 | 0.9771 | 0.8421 |
| E2c As E2a without the emotion features | 0.9787 | 0.9769 | 0.8432 |
| **E3 Leakage diagnostic:** RoBERTa fine-tuned on all rows **including test** (not a valid result) | **0.9940** | **0.9930** | 0.8443 |
| Reported in paper | 0.9949 | 0.9941 | 0.9591 |

**Interpretation, with the wording kept cautious:**
- Fine-tuning RoBERTa closes about 76 % of the gap.
- The remaining ~1.6 points are reproduced almost exactly when the test rows leak into fine-tuning. This is
  *consistent with* leakage in the paper, not proof of it.
- No configuration reproduces 0.9591 external accuracy, and leakage does not raise it either.
- E3 must only ever be described as a diagnostic.

## 3. Baselines (the base paper's Table 5, re-implemented)

All baselines use the same 5 seed splits; the transformers use the same fine-tuning routine as the base model. Their
settings are in [02 §6.3](02_data_and_setup.md).

| Baseline | Seeds | Test acc | Test macro-F1 | External acc (full set) | External macro-F1 | Ext. acc, unseen posts | Params | ms / 1,000 posts |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVM | 5 | 0.9623 ± 0.0013 | 0.9598 ± 0.0016 | 0.8377 | 0.8348 | 0.8050 | 80 k | 0.5 |
| TF-IDF + BERT + XGBoost | 5 | 0.9690 ± 0.0009 | 0.9670 ± 0.0010 | 0.8432 | 0.8415 | 0.8100 | – | 40.4 |
| BERT (fine-tuned) | 1 | 0.9781 | 0.9760 | 0.8327 | 0.8283 | 0.7974 | 109.5 M | 495.6 |
| DeBERTa-v3 (fine-tuned) | 1 | 0.9767 | 0.9748 | 0.8248 | 0.8205 | 0.7887 | 184.4 M | 995.5 |
| RoBERTa + BiLSTM | 1 | 0.9773 | 0.9751 | 0.8173 | 0.8124 | 0.7806 | 126.8 M | 548.4 |
| RoBERTa (fine-tuned) | 5 | 0.9774 ± 0.0005 | 0.9752 ± 0.0006 | 0.8406 | 0.8376 | 0.8075 | 124.6 M | 538.0 |
| **Base model V1** (our implementation) | 5 | 0.9773 ± 0.0006 | 0.9751 ± 0.0006 | 0.8412 | 0.8386 | 0.8087 | 1.4 M head (+124.6 M encoder) | 7.8 (head only) |

**Notes:**
- External numbers in this table are on the **full** external 4-class set, without calibration.
- The tables of the proposed solution use the **ext-test half**. Compare like with like; [06](06_results_tables.md)
  has both.
- For the hybrid models (V1–V7), parameters and inference time are measured from the cached 768-d vector, so they
  **exclude** the encoder. Compare those columns only within a group.
- For the SVM, LinearSVC scores were turned into probabilities with a softmax, used only for ROC-AUC and calibration.
- The 5-seed base model (V1, 0.9751 macro-F1) is slightly below the seed-42 run (0.9767). That is split variation,
  and the 5-seed number is the one to use in comparisons.

**Baseline facts worth discussing:**
- All fine-tuned transformers sit at 0.975–0.976 macro-F1 internally. They are statistically indistinguishable, which
  points to a ceiling set by label noise and ambiguous posts.
- The classical TF-IDF models are 1–1.5 pts lower internally but **as good or better externally**. XGBoost reaches
  0.8432 against 0.8406 for RoBERTa FT, with very low seed variance (SD 0.0004). Lexical models transfer surprisingly
  well.
- Among single-seed transformers, external accuracy ranges from 0.817 (BiLSTM) to 0.833 (BERT). Bigger models
  (DeBERTa) do not transfer better.
