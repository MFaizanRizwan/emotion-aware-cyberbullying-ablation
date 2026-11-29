# 05 Proposed solution: hate-speech encoder ensemble with external calibration

**One-line definition:**
1. Fine-tune a hate-speech-pretrained RoBERTa and train the paper's hybrid head V3 on it.
2. Average its class probabilities with those of a fine-tuned general `roberta-base` classifier.
3. Correct the averaged log-probabilities with a class-bias vector fitted on a labelled external dev split.

## 1. Motivation (from our own evidence)

| Evidence | Source | Consequence for the design |
|---|---|---|
| Every hybrid head ties with the fine-tuned encoder (0.975); emotion and sentiment add < 0.0005 | [04](04_emotion_ablation.md) | Improve the **encoder**, not the affective features |
| External accuracy is about 0.84; gender recall 0.63; most errors are missed bullying predicted not_cyberbullying | [03](03_base_paper_and_baselines.md), [04](04_emotion_ablation.md) | Need a representation that recognises group-targeted abuse in other styles |
| Primary data is 50 % not_cyberbullying, external 24.7 %. Models over-predict not_cyberbullying externally (31 % predicted). Unsupervised EM prior correction failed | [03 §1.1](03_base_paper_and_baselines.md) | Correct the class prior with a small, **supervised** step on held-out external dev data |
| Different encoders fail on different seeds and posts | per-seed results, §5 | Average two encoders to reduce variance |

## 2. Framework (draw this as Fig. 1 of the methodology)

```
                    ┌──────────────────────────────────────────────┐
 post text ──clean──┤ shared preprocessing (as base paper)         │
                    └───────────────┬──────────────────────────────┘
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          ▼                                                   ▼
┌───────────────────────────────┐              ┌───────────────────────────────┐
│ Branch A: HateRoBERTa         │              │ Branch B: RoBERTa-base        │
│ (roberta-hate-speech-         │              │ fine-tuned classifier         │
│  dynabench-r4-target)         │              │                               │
│ fine-tuned, 4-class           │              │                               │
│   │ 768-d context vector      │              │                               │
│   ▼                           │              │                               │
│ V3 head: [Raw768 ‖ Emo28 ‖    │              │                               │
│  Sent1] → residual DNN        │              │                               │
│   → p_A (4 probs)             │              │  → p_B (4 probs)              │
└───────────────┬───────────────┘              └───────────────┬───────────────┘
                └───────────────► p = ½ (p_A + p_B) ◄──────────┘
                                         │
                                         ▼
                      z = log p + b      (b fitted on ext-dev)
                                         │
                                         ▼
                              ŷ = argmax_k z_k
```

## 3. Components

### 3.1 Branch A: hate-speech-pretrained encoder with the V3 head

| Property | Value |
|---|---|
| Checkpoint | `facebook/roberta-hate-speech-dynabench-r4-target` (Hugging Face) [Vidgen et al., ACL 2021] |
| Architecture | RoBERTa-base: 12 layers, hidden size 768, about 125 M parameters, same BPE vocabulary as `roberta-base` (50,265 tokens) |
| Prior training (by its authors) | Dynabench hate-speech data, rounds 1–4: adversarial, human-and-model-in-the-loop posts about hate aimed at groups (race/ethnicity, religion, gender, etc.); labels hate / nothate |
| Why it fits | Same task family (group-targeted abuse), but different data, so **none of our posts are in its training data**. Adversarial data reduces reliance on keywords. Drop-in replacement for `roberta-base`. |
| Our fine-tuning | Its 2-class head is replaced by a new 4-class head; AdamW 2e-5, batch 32, fp16, ≤ 3 epochs, best epoch on validation macro-F1 |
| Head | All hybrid heads (V1–V7) and the LR references were trained on its context vectors. **V3 (Raw768 + Emo28 + Sent1 → residual DNN) had the best mean validation macro-F1 (0.97273)** and was selected by that rule alone |

Validation ranking (mean validation macro-F1): V3 0.97273, V4 0.97254, V2 0.97244, V6 0.97219, V1 0.97216,
classifier alone 0.97209, LR_V1 0.97197, V7 0.97196, LR_V3 0.96957, V5 0.4702.

### 3.2 Branch B: fine-tuned `roberta-base`

The baseline "RoBERTa (fine-tuned)" from the ablation run, unchanged and for the same seed. It brings a general
representation whose errors differ from Branch A's.

### 3.3 Ensemble

$$p(x) = \tfrac{1}{2}\,\big(p_A(x) + p_B(x)\big)$$

The weights are fixed at ½ and not tuned. That rules out any test-set tuning, and it was declared before the run.

### 3.4 External class-bias calibration

The external 4-class posts are split once, stratified, into ext-dev D and ext-test T (50/50). Given the ensemble
probabilities on D:

$$b^{*} = \arg\min_{b \in \mathbb{R}^{4},\, b_{0}=0}\; -\frac{1}{|D|} \sum_{i \in D} \log \operatorname{softmax}\big(\log p(x_i) + b\big)_{y_i}$$

$$\hat{y}(x) = \arg\max_{k}\; \big(\log p_k(x) + b^{*}_k\big)$$

Here b₀ is the offset of not_cyberbullying, fixed at 0 for identifiability. The bias is fitted with L-BFGS-B, then
frozen and applied to T.

This is equivalent to a **prior-shift correction**. Under label shift, p_target(y|x) ∝ p_source(y|x) · π_t(y) / π_s(y),
so b estimates log(π_t / π_s) plus any systematic miscalibration. Only 3 parameters are learned.

### 3.5 Pseudocode (Algorithm 1)

```
Input: primary data P (train/val/test per seed s), external labelled set E, seed s
1  split E once, stratified → E_dev, E_test                      (random_state 2026)
2  A  ← fine-tune HateRoBERTa on P_train(s); best epoch on P_val(s)
3  h  ← train residual DNN on [ctx_A(x) ‖ emo(x) ‖ sent(x)], early stop on P_val(s)   (V3)
4  B  ← fine-tune roberta-base on P_train(s); best epoch on P_val(s)
5  for every post x:  p(x) ← ½ (h(A(x)) + softmax(B(x)))
6  b* ← argmin_b  NLL( softmax(log p(E_dev) + b), y(E_dev) ),  b_not_cb = 0
7  return  ŷ(x) = argmax(log p(x) + b*)          → evaluate on P_test(s) and E_test
```

## 4. Main results (ext-test half, 5 seeds, mean ± SD)

| Model | External acc | External macro-F1 | Ext. acc, unseen posts | Internal test acc | Internal test macro-F1 |
|---|---|---|---|---|---|
| **Proposed: ensemble + calibration** | **0.8711 ± 0.0075** | **0.8701** | **0.8460** | 0.9748 | 0.9729 |
| HateRoBERTa V3 + calibration | 0.8668 ± 0.0072 | 0.8658 | 0.8415 | 0.9740 | 0.9719 |
| RoBERTa FT + calibration | 0.8579 ± 0.0078 | 0.8560 | 0.8293 | 0.9728 | 0.9711 |
| TF-IDF+BERT+XGBoost + calibration | 0.8541 ± 0.0025 | 0.8531 | 0.8342 | 0.9457 | 0.9409 |
| Base V1 + calibration | 0.8522 ± 0.0092 | 0.8503 | 0.8224 | 0.9760 | 0.9740 |
| TF-IDF+SVM + calibration | 0.8454 ± 0.0028 | 0.8447 | 0.8190 | 0.9525 | 0.9485 |
| HateRoBERTa V3, raw | 0.8533 ± 0.0164 | 0.8511 | 0.8245 | 0.9750 | 0.9729 |
| TF-IDF+BERT+XGBoost, raw | 0.8465 ± 0.0008 | 0.8448 | 0.8141 | 0.9690 | 0.9670 |
| Proposed ensemble, raw (no calibration) | 0.8446 ± 0.0088 | 0.8419 | 0.8126 | 0.9781 | 0.9761 |
| Base V1, raw | 0.8441 ± 0.0102 | 0.8416 | 0.8124 | 0.9773 | 0.9751 |
| RoBERTa FT, raw | 0.8438 ± 0.0070 | 0.8409 | 0.8115 | 0.9774 | 0.9752 |
| TF-IDF+SVM, raw | 0.8411 ± 0.0019 | 0.8384 | 0.8092 | 0.9623 | 0.9598 |

Single-seed baselines, calibrated, ext-test: DeBERTa-v3 0.8457, BERT 0.8427, RoBERTa+BiLSTM 0.8318. On seed 1 the proposed
pipeline scores 0.8717, which is +2.6 to +4.0 points above them. With a single seed there is no significance test.

**Paired tests on external test accuracy** (5 seeds, paired t-test; "seeds won" counts the seeds where the proposed
pipeline is higher):

| Proposed vs. | Δ | Seeds won | p |
|---|---|---|---|
| RoBERTa FT + calibration (strongest equally treated baseline) | **+1.32 pts** | 5/5 | **0.002** |
| TF-IDF+BERT+XGBoost + calibration | +1.70 pts | 5/5 | 0.010 |
| Base V1 + calibration | +1.89 pts | 5/5 | 0.005 |
| TF-IDF+SVM + calibration | +2.57 pts | 5/5 | 0.002 |
| RoBERTa FT, raw | +2.74 pts | 5/5 | < 0.001 |
| Base V1, raw (base paper as published) | +2.70 pts | 5/5 | 0.001 |
| TF-IDF+BERT+XGBoost, raw | +2.46 pts | 5/5 | 0.002 |
| HateRoBERTa V3 + calibration (component alone) | +0.43 pts | 3/5 | 0.25 (n.s.) |

**Internal test accuracy, proposed vs. reference:**
- vs. RoBERTa FT + calibration: +0.20 pts (p = 0.10);
- vs. RoBERTa FT raw: −0.26 pts (p = 0.08, n.s.);
- vs. XGBoost (calibrated or raw): better, +0.6 to +2.9 pts.

**Holm correction:** the p-values in the table are uncorrected. Holm correction was applied across the 8
baseline comparisons (4 baselines × raw and calibrated):

| Reference | Holm-corrected p |
|---|---|
| RoBERTa FT raw | 0.0006 |
| SVM raw | 0.006 |
| Base V1 raw | 0.007 |
| XGBoost raw | 0.009 |
| SVM + calibration | 0.009 |
| RoBERTa FT + calibration | 0.009 |
| Base V1 + calibration | 0.010 |
| XGBoost + calibration | 0.010 |

**All 8 stay significant at α = 0.05.**

## 5. Why it works: analysis

**Per-class results on ext-test** (5 seeds pooled):

| Class | RoBERTa FT raw: P / R / F1 | RoBERTa FT + calibration: F1 | Proposed: P / R / F1 |
|---|---|---|---|
| not_cyberbullying | 0.701 / 0.860 / 0.773 | 0.781 | 0.773 / 0.829 / **0.800** |
| ethnicity | 0.958 / 0.895 / 0.926 | 0.931 | 0.946 / 0.902 / 0.923 |
| gender | 0.923 / **0.627** / 0.747 | 0.778 | 0.877 / **0.768** / **0.819** |
| religion | 0.854 / 0.992 / 0.918 | 0.933 | 0.897 / 0.985 / **0.939** |

- **Gender recall rises from 0.627 to 0.768.** Gender posts predicted not_cyberbullying fall from 28 % to 17 %
  (`figures/fig_confusion_external.png`). That is the base model's main failure mode.
- **not_cyberbullying precision rises from 0.70 to 0.77.** The model stops dumping bullying posts into the
  not_cyberbullying class.

**Control ensembles** (built and calibrated in exactly the same way):

| Control | External acc (calibrated) | Conclusion |
|---|---|---|
| RoBERTa FT + Base V1 (two general encoders) | 0.8516 | ensembling alone does not help |
| RoBERTa FT + TF-IDF+BERT+XGBoost | 0.8563 | adding a different model family does not help |
| HateRoBERTa classifier alone + RoBERTa FT | 0.8796 (internal 0.9708) | the hate-speech encoder is the active ingredient. **Not** the pre-declared proposal, so it is reported as an additional finding only. |

**Variance:** the ensemble's SD across seeds is 0.0075, against 0.0164 for raw HateRoBERTa V3. HateRoBERTa alone lost
to RoBERTa FT on seeds 1 and 5; the ensemble wins on all 5.

**Gain decomposition (external test accuracy):**

| Step | Change | Notes |
|---|---|---|
| Calibration, for any model | +0.4 to +1.9 pts | RoBERTa FT 0.8438 → 0.8579 (+1.41); Base V1 +0.81; XGBoost +0.76; SVM +0.43 |
| Hate encoder on top of calibration | +0.89 pts | HateRoBERTa V3 calibrated vs. RoBERTa FT calibrated |
| Ensemble on top of that | +0.43 pts | and lower variance across seeds |

The parts are complementary: without calibration the ensemble is level with the baselines (0.8446).

## 6. Efficiency

| Model | Parameters | Inference, ms per 1,000 posts (T4 × 2) | Fine-tuning time per seed |
|---|---|---|---|
| RoBERTa FT | 124.6 M | 538 | about 39.5 min (5 epochs max) |
| HateRoBERTa V3 | 124.6 M + 0.84 M head | 437 (encoder) + 14 (head) | about 23 min (3 epochs) + head < 1 min |
| **Proposed ensemble** | about 250.1 M | about 989 (sum of both branches; not timed as one pipeline) | about 63 min |
| Calibration | 3 parameters | negligible | < 1 s on CPU |
| DeBERTa-v3 (for scale) | 184.4 M | 996 | about 66 min |

The proposal costs about the same at inference as a single DeBERTa-v3, and about twice a single RoBERTa.

## 7. Selection and fairness statement (put this in the paper)

1. **Proposed head chosen in advance.** V3 was chosen by mean validation macro-F1, a rule written in the notebook
   before the run. HateRoBERTa V7 and V2 scored slightly higher externally (raw 0.8526 and 0.8530 on the full external
   set) but were **not** chosen.
2. **Ensemble declared before results.** The ensemble members and equal weights were declared in
   `scripts/ensemble.py` before results were seen, together with three control ensembles.
3. **Calibration uses ext-dev labels only.** The same procedure is applied to every model, and uncalibrated results
   are reported alongside.
4. **Nothing hidden.** No result was dropped. The failed ideas are in [07](07_limitations_future_work.md).
