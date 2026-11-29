# Research notes for the paper and presentation

These notes hold everything the paper writer needs from the implementation:
- what was built;
- every experiment that was run, including the ones that failed;
- all numbers, settings, figures and tables.

They are **notes, not paper text**. The assignment requires the paper to contain no AI-generated content and to have
an overall similarity below 15 %. Write the paper's sentences yourself from these facts, and do not paste paragraphs
from here into Overleaf.

## Files

| File | Use it for paper section |
|---|---|
| [01_research_story.md](01_research_story.md) | Introduction, problem statement, gap, objectives, contributions; the order in which experiments were tried |
| [02_data_and_setup.md](02_data_and_setup.md) | Dataset, preprocessing, splits, hardware and software, configuration, fairness and reproducibility (Sec. 1.6–1.7) |
| [03_base_paper_and_baselines.md](03_base_paper_and_baselines.md) | Base-paper reproduction, gap analysis, baseline implementations (Sec. 1.7, 1.8) |
| [04_emotion_ablation.md](04_emotion_ablation.md) | Component-wise ablation, explainability, error audit (Sec. 1.8 ablation; Sec. 1.9) |
| [05_proposed_solution.md](05_proposed_solution.md) | Proposed method: components, framework, formulas, pseudocode, main results (Sec. 1.6, 1.8) |
| [06_results_tables.md](06_results_tables.md) | Every results table, the statistics, efficiency, metric justification and figure captions (Sec. 1.8) |
| [07_limitations_future_work.md](07_limitations_future_work.md) | Ideas that failed, limitations, future work (Sec. 1.9–1.10) |
| [08_paper_and_slides_checklist.md](08_paper_and_slides_checklist.md) | Requirement-by-requirement checklist, what is still missing, a 15-minute slide plan |
| [figures/](figures/) | Ready-to-use 300-dpi PNG figures |
| [tables/](tables/) | CSV files behind every table |

## The result in one paragraph (for orientation only)

The base paper reports 0.9941 test macro-F1. Our honest reproduction reaches 0.975, and part of that gap is
consistent with test leakage in the paper. A 5-seed ablation then showed that the paper's emotion, sentiment and VAE
components add nothing once RoBERTa is fine-tuned. The real weakness is cross-dataset (external) generalisation:
accuracy is about 0.84, with many gender-bullying posts missed.

The proposed solution has three parts:
- a hate-speech-pretrained RoBERTa encoder;
- an equal-weight ensemble with the fine-tuned RoBERTa;
- a class-bias calibration fitted on a labelled external dev split.

It raises external test accuracy to **0.8711**. That is +2.74 points over the published-style baselines, and
+1.32 points over the strongest baseline given the same calibration, on all 5 seeds (p = 0.002). Internal test
accuracy is 0.9748. The gain comes mainly from gender recall, which rises from 0.63 to 0.77.

## Where the code and raw results live

| What | Where |
|---|---|
| Base-paper reproduction (Kaggle notebook `muhammadfaizanrizwan/reproduce-musembi2026`) | separate repository `cyberbullying-research` (`notebooks/reproduce_base`, `RUNLOG.md`, `results/investigate_gap/findings.md`) |
| Ablation and baselines notebook | [`kaggle/ablation/build_notebook.py`](../kaggle/ablation/build_notebook.py) → Kaggle `muhammadfaizanrizwan/emotion-aware-ablation` |
| Hate-speech encoder notebook | [`kaggle/domain/build_notebook.py`](../kaggle/domain/build_notebook.py) → Kaggle `muhammadfaizanrizwan/hate-encoder-cyberbullying` |
| Post-processing (CPU) | [`scripts/external_calibration.py`](../scripts/external_calibration.py), [`scripts/ensemble.py`](../scripts/ensemble.py), [`scripts/sentiment_gate.py`](../scripts/sentiment_gate.py), [`scripts/reassess_not_cb.py`](../scripts/reassess_not_cb.py), [`scripts/make_paper_figures.py`](../scripts/make_paper_figures.py) |
| Downloaded Kaggle outputs (not in git, about 1.3 GB) | `data/base_run`, `data/ablation_run`, `data/domain_run` |
