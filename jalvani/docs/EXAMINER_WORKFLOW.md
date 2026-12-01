# Examiner training and evaluation

Use the provided training script to fit new checkpoints on examiner-supplied labeled data and select a model by validation Macro-F1.

## Data contract

- Labeled train, validation and test files are UTF-8 CSVs with text and label columns.
- Supported labels include Favour, Against and None, and AGREES, DISAGREES and NEUTRAL.
- Include a language column for Romanized or code-mixed rows. When it is absent, the script infers the native script.
- Include semantic_group_id, source_group_id or guid when translated or related rows share a source. Use the same ID on both languages.
- A separate validation CSV is optional. With a single labeled file, the script creates a deterministic grouped validation fold. Explicit splits that share source IDs, normalized exact text or detectable same-language lexical near matches are rejected. Lexical checks cannot recover every translated or paraphrased duplicate.

## Train

From the project directory with Python and the ML dependencies available:

```powershell
python scripts/examiner.py train --train train.csv --validation validation.csv --workspace examiner_run
```

Omit --validation to build a grouped split from the training CSV. The workspace must be new for each run. By default, the script starts IndicBERT v2, MuRIL and XLM-R from their base checkpoints, fine-tunes using the supplied labeled training data and compares individual models and equal-weight combinations. It selects by validation Macro-F1. Worst-language Macro-F1 and validation accuracy break ties. Use --models indicbert muril to limit the compute budget or include mbert for comparison. CUDA is used when available. A compatible CUDA-enabled PyTorch installation is needed for GPU training. Public pretrained checkpoints must be cached or accessible.

## Score a separate labeled test

```powershell
python scripts/examiner.py score --workspace examiner_run --test test.csv --output test_metrics.json
```

Scores include overall and per-language Macro-F1, accuracy, Weighted-F1 and confusion matrices. The script checks for detectable overlap with train and validation before inference. Choose the test only after training and model selection are frozen.

## Generate an evaluation submission

```powershell
python scripts/examiner.py predict --workspace examiner_run --input input.csv --output output_GROUPID.csv
```

Input headers must be Id,text. Output has exactly Id,label with one prediction per row and preserved IDs and order. The default label format follows the previous assignment example. Add --label-format "Indic archive" for Favour, Against and None if required. Existing output files are protected. The professor's private dataset and score are unavailable here.

Use --models indicbert muril xlmr mdeberta to also consider the paired-claim mDeBERTa recipe. This optional candidate is trained on the supplied labeled training rows in the same isolated workspace and is ranked by the examiner dataset's own validation Macro-F1.
