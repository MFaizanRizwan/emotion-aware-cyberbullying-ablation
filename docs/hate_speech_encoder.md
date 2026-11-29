# Proposed improvement: hate-speech encoder ensemble with external calibration

**Proposed pipeline:**

1. Fine-tune a **hate-speech-pretrained RoBERTa** (`facebook/roberta-hate-speech-dynabench-r4-target`). Use the hybrid
   head V3, which was chosen on validation.
2. **Average its class probabilities** with those of the fine-tuned `roberta-base`, with equal weights.
3. Apply a **class-bias calibration** fitted on a labelled external development split.

On the held-out external test half, the pipeline improves external accuracy by **+1.32 points** over the strongest
baseline under the same calibration (RoBERTa fine-tuned), on all 5 seeds (p = 0.002). The gain over the baselines as
published is **+2.74 points**. Internal test accuracy stays within 0.3 points.

---

## 1. Why change the encoder?

The base paper [1] builds a hybrid detector. A RoBERTa-base context vector (768-d) is compressed by a VAE (768 → 64),
joined with emotion and sentiment features, and classified by a residual DNN. Our ablation of seven variants (V1–V7,
5 seeds) showed that the hand-crafted features are not where the problem is:

| Observation from the ablation (5 seeds) | Value |
|---|---|
| Test macro-F1: base V1 / best variant V6 / RoBERTa fine-tuned alone | 0.9751 / 0.9752 / 0.9752 |
| External 4-class macro-F1, V1 | 0.8386 |
| Predicted vs. true share of `not_cyberbullying` on the external set | ≈ 0.31 vs. 0.247 |

1. **Once the encoder is fine-tuned, every hybrid head ties with it.** Emotion, sentiment and VAE features add no
   measurable information, so the encoder sets the ceiling.
2. **The weak point is the external dataset.** Internal test scores are around 0.975, but external macro-F1 is about
   0.84.
3. **The external errors are mostly missed bullying.** Ethnicity, gender and religion posts are labelled
   `not_cyberbullying`, and the share of that class in the external data also differs from the primary data.

The remedy therefore has three parts:
- an encoder that already knows group-targeted abuse;
- a second, differently trained encoder whose errors partly cancel the first one's;
- a correction for the class-proportion shift between datasets.

## 2. Components

### 2.1 Hate-speech-pretrained encoder

| Property | Value |
|---|---|
| Model | `facebook/roberta-hate-speech-dynabench-r4-target` [2], [3] |
| Architecture | RoBERTa-base [4] (12 layers, hidden size 768, ≈125 M parameters), same tokeniser as `roberta-base` |
| Prior training | Dynabench hate-speech rounds 1–4: adversarial, human-and-model-in-the-loop data on hate aimed at groups, including race/ethnicity, religion and gender [2] |
| Our fine-tuning | New 4-class head; AdamW 2e-5, batch 32, fp16, ≤ 3 epochs, best epoch by validation macro-F1; identical splits to the base reproduction |
| Head | All hybrid heads (V1–V7, LR references) were trained on its vectors. **V3 was chosen by the best mean validation macro-F1**, and test or external labels were never used for this choice. |

None of our primary or external posts are in the encoder's training data, so no test data leaks in.

### 2.2 Ensemble

The final class probabilities are the **equal-weight mean** of HateRoBERTa V3 and the fine-tuned `roberta-base`
classifier, for the same seed. No weights are tuned.

### 2.3 External calibration

- The 31,764 external 4-class posts are split once, stratified by class, into ext-dev and ext-test (50/50,
  random_state 2026).
- A class-bias vector *b* is fitted on **ext-dev only**, by minimising the log-loss of softmax(log *p* + *b*), with
  *b*<sub>not_cb</sub> = 0. This corrects the class-prior shift.
- **Only ext-test is reported.** The same calibration is applied to every model in the comparisons.

## 3. Results (5 seeds, external test half)

| Model | External acc | External macro-F1 | Ext. acc, posts unseen in training | Internal test acc |
|---|---|---|---|---|
| **Proposed: HateRoBERTa V3 + RoBERTa FT ensemble + calibration** | **0.8711 ± 0.0075** | **0.8701** | **0.8460** | 0.9748 |
| HateRoBERTa V3 + calibration | 0.8668 | 0.8658 | 0.8415 | 0.9740 |
| RoBERTa FT + calibration | 0.8579 | 0.8560 | 0.8293 | 0.9728 |
| TF-IDF+BERT+XGBoost + calibration | 0.8541 | 0.8531 | 0.8342 | 0.9457 |
| Base V1 + calibration | 0.8522 | 0.8503 | 0.8224 | 0.9760 |
| HateRoBERTa V3, raw | 0.8533 | 0.8511 | 0.8245 | 0.9750 |
| Base V1, raw (base paper method, our reproduction) | 0.8441 | 0.8416 | 0.8124 | 0.9773 |
| RoBERTa FT, raw | 0.8438 | 0.8409 | 0.8115 | 0.9774 |
| TF-IDF+SVM, raw | 0.8411 | 0.8384 | 0.8092 | 0.9623 |

Paired comparisons of external accuracy (5 seeds, paired t-test) are below. "Seeds won" counts the seeds where the
proposed pipeline scores higher.

| Proposed pipeline vs. | Difference | Seeds won | p |
|---|---|---|---|
| RoBERTa FT + calibration (strongest baseline, same treatment) | +1.32 pts | 5/5 | 0.002 |
| TF-IDF+BERT+XGBoost + calibration | +1.70 pts | 5/5 | 0.010 |
| Base V1 + calibration | +1.89 pts | 5/5 | 0.005 |
| RoBERTa FT, raw | +2.74 pts | 5/5 | < 0.001 |
| Base V1, raw | +2.70 pts | 5/5 | 0.001 |
| HateRoBERTa V3 + calibration (no ensemble) | +0.43 pts | 3/5 | 0.25 |

**Where the gain comes from (controls).** Each control ensemble was built in exactly the same way as the proposed one:

| Control | External acc | What it shows |
|---|---|---|
| RoBERTa FT + Base V1 (two `roberta-base` models), calibrated | 0.8516 | Ensembling alone gives no gain. The improvement needs the hate-speech encoder. |
| RoBERTa FT + XGBoost, calibrated | 0.8563 | Adding a different model family does not help either. |
| HateRoBERTa classifier alone + RoBERTa FT, calibrated | 0.8796 (internal 0.9708) | Reported as an additional finding. It was not the pre-declared configuration, so it is not used as the proposed model. |

## 4. Tested ideas that did not help (reported for completeness)

- **Hybrid heads on a fine-tuned encoder.** V1–V7 tie with the fine-tuned classifier on internal test, as the
  ablation showed.
- **Sentiment gate.** Posts predicted `not_cyberbullying` with negative-sentiment probability ≥ τ were relabelled,
  with τ fitted on ext-dev. No threshold improved ext-dev accuracy for any model. Among missed bullying posts, strongly
  negative posts are only 31–33 % bullying, compared with 27 % overall, so sentiment does not separate the errors
  ([`scripts/sentiment_gate.py`](../scripts/sentiment_gate.py)).

## 5. Limitations

- **The pipeline uses external labels.** Calibration uses labelled ext-dev data, about 15.9 k posts. Without
  calibration, the ensemble is level with the baselines (0.8446 vs. 0.8438 for RoBERTa FT, raw).
- **Small in-domain cost.** Internal test accuracy is 0.9748, against 0.9774 for raw RoBERTa FT (−0.26 pts).
- **Nearly twice the inference cost** of a single model, because two encoders are run.
- **Fewer fine-tuning epochs for the hate encoder** (≤ 3, against 5 for `roberta-base`).
- **No claim against the paper's own figure.** The base paper reports 0.9941 test macro-F1 [1]. Our faithful
  reproduction reaches about 0.975, and every comparison here is against our reproduction under identical conditions.
- **Single-seed baselines.** BERT, DeBERTa-v3 and RoBERTa-BiLSTM have one seed each. They score below the proposed
  pipeline (calibrated external accuracy 0.8427 / 0.8457 / 0.8318) but are not tested for significance.

## 6. Reproduction

| Step | File | Hardware |
|---|---|---|
| Ablation, including the roberta-base fine-tuning and the baselines | [`kaggle/ablation/build_notebook.py`](../kaggle/ablation/build_notebook.py) | Kaggle T4 ×2 |
| Hate-speech encoder run | [`kaggle/domain/build_notebook.py`](../kaggle/domain/build_notebook.py) | Kaggle T4 ×2, ≈ 2.5 h |
| Calibration of every model | [`scripts/external_calibration.py`](../scripts/external_calibration.py) | CPU, < 1 min |
| Ensemble and controls | [`scripts/ensemble.py`](../scripts/ensemble.py) | CPU, ≈ 1 min |
| Sentiment gate (negative result) | [`scripts/sentiment_gate.py`](../scripts/sentiment_gate.py) | CPU, < 1 min |

## References

[1] N. K. Musembi, C. Gakii, and D. M. Mugo, "Hybrid model for detection of cyberbullying on social media through emotional and sentiment analysis," *Discover Artificial Intelligence*, vol. 6, Art. no. 842, 2026.

[2] B. Vidgen, T. Thrush, Z. Waseem, and D. Kiela, "Learning from the worst: Dynamically generated datasets to improve online hate detection," in *Proc. 59th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2021, pp. 1667–1682.

[3] Facebook AI, "roberta-hate-speech-dynabench-r4-target," Hugging Face Model Hub. [Online]. Available: https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target

[4] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv preprint arXiv:1907.11692*, 2019.
