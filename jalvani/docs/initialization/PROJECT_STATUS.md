# Initialization status · 1 December 2026

The existing Desktop project was reused. This record covers the new dataset intake.

## Completed
- Prepared the directory layout below and the provenance template.
- Inspected the local hardware and Python environment. See [hardware report](../HARDWARE_REPORT.md).

## Dataset upload
Awaiting manual placement of original files in `data/raw/original/`.

## Development phases and pending tasks
1. Workspace preparation — complete.
2. Dataset intake — await upload, then confirm filenames on request.
3. Dataset review — confirm provenance, claim, labels, language coverage and evaluation metric.
4. Modeling and evaluation — future work following dataset review.
5. Application development and deployment — future scope.

## Initialization directories
Paths are relative to the project root.

```text
data/raw/original
data/raw/external
data/processed
data/augmented
data/evaluation
models/traditional
models/transformers
models/llm
models/checkpoints
models/production
experiments/logs
experiments/results
experiments/configs
notebooks
src/data
src/preprocessing
src/training
src/evaluation
src/inference
src/models
src/utils
backend
frontend
scripts
docs/initialization
tests
deployment
```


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

The Desktop project root is `GWSD_AI_Project/`. Use `data/raw/original/` for original dataset uploads. It contains verified byte-for-byte copies of the two source ZIP archives. The existing `datasets/` folder contains the same archives and five JSON dataset versions. The two paths hold independent copies of the archives. Future uploads belong in `data/raw/original/`.
