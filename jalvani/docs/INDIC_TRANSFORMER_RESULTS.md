# Indic transformer results

Ten completed GPU trials fine-tuned IndicBERT v2, MuRIL and XLM-R. Trials changed learning rate, training mix, sequence length, schedule, frozen layers and regularization. Family winners and ensemble weights were selected on 150 validation rows. Final evaluation used the supplied 150-row internal test after selection.

| Model | Validation Macro-F1 | Validation accuracy | Internal test Macro-F1 | Internal test accuracy | Hindi test Macro-F1 | Bengali test Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| IndicBERT v2 weighted | 72.56% | 72.67% | 75.75% | 75.33% | 76.31% | 75.26% |
| MuRIL weighted | 71.52% | 71.33% | 74.39% | 74.67% | 75.90% | 72.83% |
| XLM-R weighted | 65.27% | 65.33% | 65.58% | 65.33% | 66.94% | 64.12% |
| Equal-weight transformer ensemble | 68.63% | 68.67% | 74.07% | 74.00% | 75.81% | 72.38% |
| Validation-tuned transformer ensemble | 75.14% | 74.67% | 76.62% | 76.67% | 76.19% | 77.04% |

## Selected configuration

The validation leader is Validation-tuned transformer ensemble. The grid varied ensemble weights and up to two class-score adjustments. The selected settings are recorded in research/indic-transformers.json. The small validation and test splits make these point estimates sensitive to individual examples.

## Training runs

| Model | Training mix | Learning rate | Planned epochs | Best validation Macro-F1 |
|---|---|---:|---:|---:|
| MuRIL weighted | Indic-verified-balanced.json | 4e-05 | 4 | 71.52% |
| IndicBERT v2 weighted | Indic-verified-balanced.json | 4e-05 | 4 | 72.56% |
| XLM-R weighted | Indic-verified-balanced.json | 4e-05 | 4 | 65.27% |
| MuRIL weighted | Indic-verified-human.json | 3e-05 | 5 | 50.75% |
| IndicBERT v2 weighted | Indic-verified-human.json | 3e-05 | 5 | 68.24% |
| XLM-R weighted | Indic-verified-human.json | 3e-05 | 5 | 56.20% |
| IndicBERT v2 weighted | Indic-verified-adapt.json | 1.5e-05 | 3 | 70.83% |
| MuRIL weighted | Indic-verified-adapt.json | 1.5e-05 | 3 | 69.30% |
| IndicBERT v2 weighted | Indic-verified-full.json | 1.2e-05 | 3 | 71.12% |
| MuRIL weighted | Indic-verified-full.json | 1.2e-05 | 3 | 65.27% |

The internal test contains 75 Hindi and 75 Bengali rows. Official professor evaluation has not been run. The experimental ensemble was tuned on the full validation split. Validation values reflect that search.

## Standalone multilingual BERT

mBERT uses the cased multilingual BERT base checkpoint. Two fine-tuning runs compared the 1,400-row balanced mix and the full 2,700-row training split. The balanced run reached 52.95% validation Macro-F1. Epoch 1 from the full-training run led validation at 55.47% and was frozen for the internal test.

| Split | Language | Macro-F1 | Accuracy |
|---|---|---:|---:|
| Validation | Overall | 55.47% | 56.00% |
| Internal test | Overall | 56.84% | 58.00% |
| Internal test | Hindi | 57.76% | 58.67% |
| Internal test | Bengali | 55.90% | 57.33% |

The selected checkpoint is 79d99a50a8294da18497111d906c399e. It is selectable as mBERT in the dashboard or via --indic-model mbert on the CLI. The existing ensemble comparison is preserved. Run python scripts/train_indic_mbert.py from the project root to repeat the two runs. [Base checkpoint](https://huggingface.co/google-bert/bert-base-multilingual-cased)

## mBERT fine-tuning follow-up

Three new trials compared a balanced-data warm start, train-only knowledge distillation, and adaptation using 700 human-labelled training rows. The distillation run used 2,700 training examples, 192 tokens, a learning rate of 1.7e-5, 2× weight on human labels and a 65% teacher loss at temperature 1.6. The selected checkpoint was epoch 1 of this run. Teacher distributions came from the IndicBERT v2 and MuRIL checkpoints on training examples only. Inference uses the standalone mBERT checkpoint.

| Configuration | Validation Macro-F1 | Internal test Macro-F1 | Internal test accuracy |
|---|---:|---:|---:|
| Previous mBERT | 55.47% | 56.84% | 58.00% |
| Tuned mBERT | 57.72% | 63.31% | 64.00% |

On the same internal benchmark, tuned mBERT reached 64.52% Macro-F1 and 65.33% accuracy for Hindi, and 62.12% Macro-F1 and 62.67% accuracy for Bengali. The test was excluded from model selection. As it is a reused 150-row benchmark, these results need confirmation on new evaluation data. A grouped out-of-fold validation check rejected class-score adjustment because it reduced both metrics. The new checkpoint is 1c9c56aceec44a8c955725884be6daee. The JSON reports are research/mbert-retuning.json and research/mbert-calibration.json.

## Multiple-transformer ensemble and 79% target

Two fresh mDeBERTa NLI trials and one XLM-R NLI trial added paired claim–comment encoders. The XLM-R NLI run also used a consistency penalty on 700 Hindi–Bengali training pairs derived from 697 semantic groups. Candidate selection compared 22 fixed and regularized blends. Learned blends were fitted in source-grouped validation folds. The supplied test was excluded from candidate ranking.

The strongest new blend by selection Macro-F1 used two IndicBERT v2 checkpoints with weights 2 and 0.5, MuRIL with weight 1, and mDeBERTa NLI with weight 1. The earlier blend's class-score adjustments were retained. The new XLM-R NLI checkpoint remained available as a standalone comparison.

| Configuration | Indic validation Macro-F1 | Indic internal test Macro-F1 | Indic internal test accuracy | GWSD transfer Macro-F1 |
|---|---:|---:|---:|---:|
| Validation-tuned default | 75.14% | 76.62% | 76.67% | 54.58% |
| Earlier mDeBERTa blend | 73.67% | 77.48% | 77.33% | 55.30% |
| Four-checkpoint blend | 74.14% | **79.45%** | **79.33%** | 56.13% |

The four-checkpoint blend reached 81.46% Bengali Macro-F1 and 77.56% Hindi Macro-F1 on the Indic internal test. It is selectable as Cross-validated transformer ensemble in the dashboard and as grouped-ensemble in the CLI. The validation leader remains the default. On the screened 396-row GWSD transfer benchmark, mDeBERTa NLI alone had the strongest frozen-model Macro-F1 at 59.29%. The Indic internal test has been used in previous comparisons, and the professor's unseen score is unavailable.

Machine-readable comparison details are in research/indic-multiple-transformers.json. [mDeBERTa NLI base](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) · [XLM-R NLI base](https://huggingface.co/symanto/xlm-roberta-base-snli-mnli-anli-xnli)

## Hindi and Neutral fine-tuning

Fine-tuned IndicBERT v2 and MuRIL on the existing 1,400-row balanced training mix, and mDeBERTa NLI on 700 human-labeled rows. The loss gave Hindi rows a 1.18 multiplier and Neutral rows a 1.35 multiplier. Fourteen human-labeled Neutral training rows that the teacher models predicted as Favour received an additional 1.45 multiplier. Validation and test data were preserved. No new labels were generated.

The validation sweep compared 20 blends. Its best candidate added the focused MuRIL checkpoint to the existing IndicBERT v2 + MuRIL ensemble with weight 0.35. The candidate scored 74.35% validation Macro-F1 and 72.32% in the grouped blend-selection check. Its Neutral recall was 72.41% on validation, compared with 74.14% for the default.

| Indic internal test | Macro-F1 | Accuracy |
|---|---:|---:|
| Focused ensemble, overall | 76.74% | 76.67% |
| Focused ensemble, Hindi | 76.25% | 76.00% |
| Focused ensemble, Bengali | 77.26% | 77.33% |

The focused ensemble is available as Hindi and Neutral fine-tuned ensemble and passed CSV export verification. Its validation score fell below the 75.14% default. The earlier four-checkpoint ensemble still has the highest measured Indic internal-test Macro-F1 at 79.45%. Training and validation selection artifacts are in research/indic-focus-data.json and research/indic-focus-results.json.

On the same screened 396-row GWSD transfer benchmark, the focused blend achieved 55.03% Macro-F1 and 59.34% accuracy, compared with 54.58% Macro-F1 and 59.09% accuracy for the default.
