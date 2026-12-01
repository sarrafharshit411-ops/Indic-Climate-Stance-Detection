# Project status

Initial inventory contained the original README, nine project directories and two dataset archives. There were no pre-existing checkpoints, experiment records or application files. Both archives are preserved. The multilingual archive supplies aligned translations. The other archive provides English splits in CSV and TSV.

Windows 11 Home Single Language, Ryzen 7 7840HS, 15.3 GiB system RAM, RTX 4060 Laptop GPU with 8,188 MiB VRAM, NVIDIA driver 617.14 and approximately 313 GiB free disk at inspection. Python 3.12.5 and PyTorch 2.11.0+cu128 reported CUDA available. The driver reports CUDA compatibility up to 13.4.

Streamlit provides the local interface. Shared Python modules and a FastAPI service expose training and prediction. Run records use atomic JSON replacement and models load from disk on demand. Four multilingual CPU baselines have recorded results. Neural checkpoint download, training and verification are tracked separately. Dataset lifecycle controls, full automated UI coverage and durable recovery of interrupted workers need further work.

Final implementation adds SQLite prediction history, confirmed deletion and renaming for unreferenced imports, six evaluated checkpoints, and a tested browser demonstration. Initial missing components and earlier planning notes above describe the inspection stage. XLM-R and Qwen completed GPU training and held-out evaluation. IndicBERT access was denied by its publisher. The final QA report lists remaining limitations.

## Dataset upload check — 1 December 2026

A recursive inspection of data/raw/original/, including hidden entries, found 0 files and 0 subdirectories. The directory is accessible. The new upload is pending verification. The uploaded-file inventory is empty (0 bytes total).


## Dataset location and inventory (1 December 2026)

The confirmed dataset directory is `datasets/`. This supersedes the earlier upload location. All seven files were read successfully. JSON syntax and ZIP member integrity were checked.

| File | Format | Bytes | Contents |
|---|---|---:|---|
| GWSD-audited-v1.json | JSON | 1,939,378 | Top-level keys: schema, data |
| GWSD-conflict-filtered-v1.json | JSON | 1,937,135 | Top-level keys: schema, data |
| GWSD-overlap-filtered.json | JSON | 1,946,682 | Top-level keys: schema, data |
| GWSD-semeval-research-v1.json | JSON | 2,020,953 | Top-level keys: schema, data |
| GWSD-stance-contrast-v1.json | JSON | 1,958,775 | Top-level keys: schema, data |
| GWSD_All_Languages_80_10_10_Splits.zip | ZIP | 856,886 | 9 .csv files, 1 .json files |
| GWSD_train_validation_test_split.zip | ZIP | 391,552 | 3 .csv files, 1 .json files, 3 .tsv files |

## Current workspace layout

The Desktop project root is `jalvani/`. Use `data/raw/original/` for original dataset uploads. It contains verified byte-for-byte copies of the two source ZIP archives. The existing `datasets/` folder contains the same archives and five JSON dataset versions. The two paths hold independent copies of the archives. Future uploads belong in `data/raw/original/`.


## Original dataset inventory — 1 December 2026

Recursive read-only inspection of `data/raw/original/` confirmed access to all 2 files (1,248,438 bytes). ZIP member integrity checks passed.

| Relative path | Format | Bytes | Contents |
|---|---|---:|---|
| GWSD_All_Languages_80_10_10_Splits.zip | ZIP | 856,886 | Bengali/train.csv, Bengali/validation.csv, Bengali/test.csv, Hindi/train.csv, Hindi/validation.csv, Hindi/test.csv, Multilingual/train.csv, Multilingual/validation.csv, Multilingual/test.csv, split_manifest.json |
| GWSD_train_validation_test_split.zip | ZIP | 391,552 | train.tsv, validation.tsv, test.tsv, train.csv, validation.csv, test.csv, split_summary.json |

## Master project implementation checkpoint · 1 December 2026

Status is READY WITH LIMITATIONS for local demonstration. The source audit, experiment ledger, data provenance, architecture figure and team writing guide are saved in the workspace. Earlier GPU checkpoints and experiment records were reused. Three new CPU baselines were trained for a deployment comparison. Word TF-IDF plus linear SVM won that comparison at 0.5511 validation macro-F1. The local research ensemble remains selected on the audited dataset at 0.6781 validation macro-F1 and 0.6435 historical test macro-F1.

Verified endpoints include the Streamlit research dashboard at http://127.0.0.1:8517, the research API and Swagger at http://127.0.0.1:8518/docs, and the React inference app at http://127.0.0.1:7860. The strict evaluation CSV path is available through the research dashboard, CLI and both APIs. The React app passed interactive mobile and desktop browser checks. Python CSV tests and TypeScript checks passed.

The local Git repository was initialized. Public deployment is pending a linked repository and authenticated Render workspace. The Docker image definition was prepared and remains unbuilt on this machine. The final evaluation file, authoritative spelling confirmation and group ID remain pending. Hindi and Bengali performance is below the requested threshold. A new source-disjoint evaluation is needed for a genuinely independent final result. See docs/FINAL_QA_REPORT.md for verification and remaining scope.

## Indic Climate Stance update · 1 December 2026

A byte-identical copy of the new dataset ZIP is in data/raw/original/. It contains 2,700 training, 150 validation and 150 internal-test rows. Cross-split intersections are zero for source IDs, semantic group IDs and normalized exact texts. Twelve CPU runs compared four configurations across three supplied training mixes. The all-training character SVM led validation with 64.44% macro-F1. Its internal-test macro-F1 was 63.39% overall, 62.64% Hindi and 64.23% Bengali. The original evaluation rows were preserved.

The dashboard now uses four task-focused views and the Indic checkpoint. The CSV workflow is wired to this checkpoint in the dashboard and CLI. The labeled archive contains no professor input.csv. The assignment’s example labels and the archive’s labels are available as distinct presets. Exact evaluator spelling and official evaluation remain pending. See docs/INDIC_DATASET_AND_SUBMISSION.md.

## Indic transformer sweep and React interface

The main dashboard on port 8517 now uses the React build and shows training progress, validation scores and measured internal-test scores. Six from-base trials cover MuRIL, IndicBERT v2 and XLM-R with balanced and human-only data. A follow-up changes learning rates and training mixes starting from the best two balanced checkpoints. Each contender is selected by validation Macro-F1. The supplied test is reserved for final scoring of the family winners and ensembles, and no final professor CSV has been generated. The GPU sweep logs are in logs/indic-tuning.log and logs/indic-refine.log.

The transformer sweep is complete. All ten runs saved inference-ready checkpoints. The validation-tuned ensemble led validation with 75.14% macro-F1 and reached 76.62% macro-F1 at 76.67% accuracy on the supplied internal test. Hindi reached 76.19% macro-F1 and 76.00% accuracy. Bengali reached 77.04% macro-F1 and 77.33% accuracy. IndicBERT v2 was the strongest single model at 75.75% macro-F1 and 75.33% accuracy on the internal test. MuRIL and XLM-R remained below both overall targets. The ensemble is the dashboard and CLI validation default. See docs/INDIC_TRANSFORMER_RESULTS.md for the complete table. The professor's external evaluation is pending actual input.csv and authoritative submission details.

## Indic LLM comparison

Added Qwen2.5-0.5B-Instruct with a LoRA adapter fitted on the 1,400-row Indic training mix. Base validation macro-F1 was 18.68%. The selected epoch 2 reached 55.62% validation macro-F1 and 53.37% internal test macro-F1 at 54.67% accuracy. The adapter is a selectable LLM comparison in JALVANI AI and the CLI. The validation-tuned ensemble remains the default. Measured metrics and training history are in research/indic-llm.json.

## Standalone mBERT comparison

mBERT is available in the dashboard and CSV pipeline after two fine-tuning runs. The full-training checkpoint led validation with 55.47% Macro-F1 and reached 56.84% Macro-F1 at 58.00% accuracy on the archive's internal test. The validation-tuned IndicBERT v2 and MuRIL ensemble remains the default. Results are in docs/INDIC_TRANSFORMER_RESULTS.md.

## mBERT fine-tuning follow-up

The standalone mBERT comparison now serves the validation-selected distillation checkpoint. Validation Macro-F1 is 57.72%. On the same internal test, Macro-F1 increased from 56.84% to 63.31% and accuracy from 58.00% to 64.00%. Grouped validation rejected additional class-score adjustment. The ensemble remains the validation leader and default. See docs/INDIC_TRANSFORMER_RESULTS.md.

## Generalization and examiner workflow

New standalone XLM-R, IndicBERT v2 and MuRIL trials did not beat the earlier validation winners. IndicBERT checkpoint averaging and longer Qwen LoRA refinement were added for comparison. The current Indic ensemble remains the default at 76.62% internal-test Macro-F1. The model comparison now includes a 396-row screened GWSD test. The best frozen Indic model scored 55.97% Macro-F1 there. Fresh training on GWSD with the examiner workflow increased it to 61.76% and 64.65% accuracy on the same rows. See docs/CROSS_DATASET_RESULTS.md and docs/EXAMINER_WORKFLOW.md.

## Multiple-transformer target

The four-checkpoint IndicBERT v2, MuRIL and mDeBERTa blend reached 79.45% Macro-F1 and 79.33% accuracy on the 150-row Indic internal test. It remains an explicit comparison because its validation Macro-F1 was 74.14%, below the default's 75.14%. It achieved 56.13% Macro-F1 on the screened GWSD benchmark. The dashboard displays a greater-than-79% Macro-F1 target and its CSV workflow was verified with the new ensemble. See docs/INDIC_TRANSFORMER_RESULTS.md.

## Hindi and Neutral fine-tuning

Three targeted fine-tuning runs and a 20-blend validation comparison are complete. The focused blend reached 74.35% validation Macro-F1 and 76.74% Indic internal-test Macro-F1. It is a selectable comparison. The 75.14% validation leader remains the default. The prior 79.45% Indic internal-test result is retained. See docs/INDIC_TRANSFORMER_RESULTS.md.

## Desktop organization

The active Desktop folder is now jalvani. Legacy tools and backups were relocated to archive/, and historical experiment documents were moved to docs/legacy/. The launcher and local checkpoint paths were migrated to the new root. See README.md for the current layout.
