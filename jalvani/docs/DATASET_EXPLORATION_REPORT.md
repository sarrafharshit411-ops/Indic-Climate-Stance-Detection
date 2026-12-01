# Jalvani AI | Dataset exploration and evaluation
1 December 2026 · Hindi and Bengali climate stance detection
## Research question
Does a comment support, oppose, or express no position on the claim “Climate change and global warming is a serious concern”? The labels are Favour, Against and None. A complaint about today’s weather alone expresses no stance on this claim. Macro-F1 gives each class equal weight.
## Corpus and sampling
The verified Indic archive contains 3,000 comments representing 1,500 bilingual pairs. Each language contributes 500 comments per stance. The two languages often express the same underlying example, so 3,000 rows do not represent 3,000 independent opinions.
| Partition | Rows | Against | Favour | None | Human-labelled | Synthetic |
|---|---:|---:|---:|---:|---:|---:|
| Full | 3000 | 1000 | 1000 | 1000 | 1000 | 2000 |
| train | 2700 | 912 | 908 | 880 | 700 | 2000 |
| validation | 150 | 42 | 50 | 58 | 150 | 0 |
| test | 150 | 46 | 42 | 62 | 150 | 0 |

The supplied split is 90/5/5 by row count. Synthetic examples account for 74.1% of training. Validation and internal test each contain 75 comments per language. Overall corpus balance does not imply that every split or source is balanced.
## Language, source and text length
Lengths count whitespace-separated tokens and Unicode code points. The 95th percentile uses the nearest rank.
| Language | Source | Rows | Against / Favour / None | Median tokens | 95th percentile tokens | Longest comment (characters) |
|---|---|---:|---|---:|---:|---:|
| Bengali | AI-generated synthetic | 1000 | 362 / 347 / 291 | 16 | 21 | 177 |
| Bengali | Human-labelled | 500 | 138 / 153 / 209 | 15.5 | 31 | 320 |
| Hindi | AI-generated synthetic | 1000 | 362 / 347 / 291 | 20 | 26 | 158 |
| Hindi | Human-labelled | 500 | 138 / 153 / 209 | 21 | 41 | 301 |

## Integrity and leakage checks
Fields in the master CSV: text, label, language, original_id, source, label_id, script_type, semantic_group_id, review_status. The literal stance None is retained as a class.
Across the master file, 0 cells were blank. The master and pooled splits match as multisets of complete rows.
- original_id: train–validation, train–test and validation–test intersections were 0, 0, 0.
- semantic_group_id: train–validation, train–test and validation–test intersections were 0, 0, 0.
- text: train–validation, train–test and validation–test intersections were 0, 0, 0.

The supplier reports zero bilingual label mismatches. Its quality log records 51 pairs relabelled to None, two duplicate synthetic pairs replaced, 51 synthetic pairs replaced for rebalancing, and one uncertain year restored. These are supplier-reported edits. Exact overlap checks cannot rule out paraphrases or verify translation fidelity.
## Training and evaluation history
The project compared four linear configurations on the full training split, a 1,400-row equal human/synthetic subset and a 700-row human-only subset. It then evaluated multilingual encoders, natural-language-inference checkpoints, validation-tuned blends, checkpoint averaging and fine-tuning focused on Hindi and neutral examples. Qwen used a LoRA adapter; a later 700-human-row run with teacher signals and a longer context raised internal-test macro-F1 from 53.37% to 54.78%.
The table uses the saved dashboard results. Validation selected the default. Internal test measures the supplied holdout; transfer measures frozen Indic models on 396 screened GWSD rows. All values below are macro-F1 percentages.
| Model | Validation | Internal test | Hindi test | Bengali test | GWSD transfer |
|---|---:|---:|---:|---:|---:|
| Character SVM | 64.44 | 63.39 | 62.64 | 64.23 | 50.74 |
| MuRIL weighted | 71.52 | 74.39 | 75.90 | 72.83 | 54.49 |
| IndicBERT v2 weighted | 72.56 | 75.75 | 76.31 | 75.26 | 50.18 |
| XLM-R weighted | 65.27 | 65.58 | 66.94 | 64.12 | 55.97 |
| mBERT | 57.72 | 63.31 | 64.52 | 62.12 | 51.94 |
| mDeBERTa NLI | 67.52 | 76.42 | 75.13 | 77.71 | 59.29 |
| XLM-R NLI | 62.07 | 68.75 | 73.35 | 64.20 | 55.13 |
| Equal-weight transformer ensemble | 68.63 | 74.07 | 75.81 | 72.38 | 53.11 |
| Validation-tuned transformer ensemble | 75.14 | 76.62 | 76.19 | 77.04 | 54.58 |
| IndicBERT v2 checkpoint average | 73.48 | 73.51 | 76.31 | 70.76 | 51.45 |
| Earlier mDeBERTa blend | 73.67 | 77.48 | 77.61 | 77.49 | 55.30 |
| Cross-validated transformer ensemble | 74.14 | 79.45 | 77.56 | 81.46 | 56.13 |
| Hindi and Neutral fine-tuned ensemble | 74.35 | 76.74 | 76.25 | 77.26 | 55.03 |
| Qwen2.5-0.5B Instruct · LoRA | 58.76 | 54.78 | 58.50 | 51.02 | 44.99 |

The validation-selected ensemble reached 76.62% on internal test and 54.58% on GWSD, a 22.04 percentage-point drop. The cross-validated ensemble exceeded the 79% target only in the internal-test comparison. Its validation score was 74.14%. Selecting it from the test ranking would compromise that test as an independent estimate.
## Earlier GWSD data and transfer
The separate GWSD audit counted 2,300 distinct source GUIDs but only 2,047 normalized English sentences and 2,041 distinct translations per language. It flagged cross-split exact repetitions and 67 English rows with potential encoding issues. Hindi and Bengali split files aligned with the combined records by ID, text and label.
Transfer screening excluded one of 199 source groups against the Indic archive, leaving 198 bilingual pairs. mDeBERTa NLI led the current frozen comparison at 59.29%. A separate supervised GWSD retraining experiment used 3,238 training rows and 410 validation rows and scored 61.76% on the 396 screened rows. The examiner’s unseen score remains unknown.
## Prediction and submission checks
A separate hand-authored check used four examples per class per language, with expected labels assigned before prediction. The default model scored 91.53% Hindi (11/12 correct) and 100% Bengali (12/12). It missed the Hindi speaker who changed from skepticism to concern. Live and batch predictions agreed on all 24. CSV export preserved IDs, Unicode and ordering from Id,text to Id,label. The small authored set tests behavior and cannot estimate population performance.
## Evidence
- [Original verified Indic archive](../data/raw/original/Indic_Climate_Stance_Dataset_Final_Verified.zip), including the master, splits, review logs and supplier verification report.
- [Earlier GWSD audit](DATASET_AUDIT.md) and [transfer and retraining protocol](CROSS_DATASET_RESULTS.md).
- [Local model results](http://127.0.0.1:8517/api/results) and [manual prediction audit](../experiments/results/bilingual_manual_check/audit.csv).
