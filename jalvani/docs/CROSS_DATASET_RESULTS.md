# Cross-dataset evaluation

The 150-row Indic internal test and the 396-row GWSD transfer benchmark are distinct comparisons. Models in the transfer table were fitted on Indic data. They were frozen before scoring GWSD. The earlier GWSD pool contains Hindi and Bengali translations of source sentences with different annotation and collection histories.

One of 199 source groups was excluded from GWSD by exact or same-language character n-gram screening against the Indic archive. The retained set has 198 rows in each language. A 0.90 cosine threshold was used. Lexical matching cannot certify the absence of paraphrases or a shared original article.

## Indic fine-tuning

| Family | Earlier validation Macro-F1 | New best standalone trial | Action |
|---|---:|---:|---|
| IndicBERT v2 weighted | 72.56% | 71.96% | Kept earlier checkpoint |
| MuRIL weighted | 71.52% | 68.47% | Kept earlier checkpoint |
| XLM-R weighted | 65.27% | 63.70% | Kept earlier checkpoint |

IndicBERT checkpoint averaging passed the grouped validation check and is available as a selectable comparison. Macro-F1 rose from 72.56% to 73.48% on validation. Its internal test score is 73.51%, compared with 75.75% for the earlier single checkpoint.

Qwen LoRA was adapted with 700 human-labeled training rows, a longer 224-token comment window and teacher distributions on those training rows. Validation Macro-F1 rose from 55.62% to 58.76%. Internal test Macro-F1 rose from 53.37% to 54.78%.

## Frozen Indic models on the GWSD benchmark

| Model | Macro-F1 | Accuracy | Hindi Macro-F1 | Bengali Macro-F1 |
|---|---:|---:|---:|---:|
| XLM-R weighted | 55.97% | 58.59% | 56.56% | 55.35% |
| Validation-tuned transformer ensemble | 54.58% | 59.09% | 56.24% | 52.78% |
| MuRIL weighted | 54.49% | 58.08% | 55.79% | 52.92% |
| Equal-weight transformer ensemble | 53.11% | 57.58% | 53.96% | 52.17% |
| mBERT | 51.94% | 55.81% | 54.67% | 49.20% |
| IndicBERT v2 checkpoint average | 51.45% | 57.58% | 56.78% | 45.53% |
| Character SVM | 50.74% | 54.04% | 52.20% | 48.98% |
| IndicBERT v2 weighted | 50.18% | 56.82% | 54.87% | 44.78% |
| Qwen2.5-0.5B Instruct · LoRA | 44.99% | 47.22% | 44.98% | 45.00% |

The highest transfer score is 55.97% Macro-F1. The test was not used to select a production checkpoint. The Indic validation-tuned ensemble remains the local default.

Machine-readable results are in research/indic-generalization-tuning.json, research/indic-transfer.json and research/indic-checkpoint-pools.json.

## Fresh retraining on GWSD

The examiner workflow started IndicBERT v2 and MuRIL from their public base checkpoints. The 3,238 GWSD training rows were used for fitting. The 410 validation rows selected the equal-weight IndicBERT v2 + MuRIL pair at 60.16% Macro-F1. Neither fitting nor selection used the 396 screened test rows.

| Comparison on the same 396 rows | Macro-F1 | Accuracy |
|---|---:|---:|
| Best frozen Indic model by transfer Macro-F1, XLM-R | 55.97% | 58.59% |
| Frozen default Indic ensemble | 54.58% | 59.09% |
| Freshly trained on GWSD, validation-selected ensemble | **61.76%** | **64.65%** |

The freshly trained ensemble reached 62.32% Macro-F1 and 65.66% accuracy in Hindi, and 61.20% Macro-F1 and 63.64% accuracy in Bengali. The GWSD experiment shows the effect of supervised adaptation on this dataset. The results do not establish performance on the professor's unseen dataset. The complete selection and test report is in research/examiner-gwsd-retrain.json. See [examiner workflow](EXAMINER_WORKFLOW.md).
