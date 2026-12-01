# GWSD AI final QA · 22 November 2026

**READY FOR DEMONSTRATION WITH LIMITATIONS**

The local Streamlit service returned HTTP health OK on port 8517. All six saved classifiers reloaded and produced predictions on English, Hindi and Bengali input. Model availability describes operational readiness. Predictive performance varies substantially.

## Hardware and storage

Windows 11 Home Single Language, AMD Ryzen 7 7840HS, 15.3 GiB RAM, RTX 4060 Laptop GPU with 8,188 MiB VRAM. Driver 617.14, Python 3.12.5, PyTorch 2.11.0+cu128 and CUDA available. Observed GPU utilization reached 99% during neural workloads. The frontend shares Python logic with the FastAPI backend. Experiments persist as JSON, predictions as SQLite rows, trained models as joblib, Transformers checkpoints or adapter weights.

## Evaluation

Every scored model below was implemented, trained, saved, reloaded and evaluated on the same 597 held-out language views from 199 source IDs. All trained models used all three languages. Macro-F1 is the primary metric. Each run JSON includes per-class scores, support, confusion matrix, validation results and separate test results.

| Model | Test macro-F1 | Test accuracy | Checkpoint and inference |
|---|---:|---:|---|
| Word SVM | .550 | .580 | Verified |
| Word + character SVM | .542 | .575 | Verified |
| Balanced word + character SVM | .538 | .566 | Verified |
| Logistic regression | .486 | .571 | Verified |
| Qwen2.5-0.5B-Instruct LoRA | .420 | .487 | Verified |
| XLM-R | .193 | .407 | Verified, predicted AGREE for every test example |
| IndicBERT | — | — | Trainer implemented. Publisher denied unauthenticated access. Failed run retained. |

## Regression results

Three executable suites passed, zero suites failed in the final run.

- verify.py exercised all 11 pages, text prediction through the UI and independent reload plus English, Hindi and Bengali inference for all six checkpoints.
- api_qa.py exercised health, dataset import, preview, validation and label checks, invalid inputs, training, registry, experiment details via evaluation lookup, held-out metrics and two-checkpoint prediction. Its fixture and runs used isolated temporary storage.
- browser_qa.py drove headless Edge through file selection, column mapping, validation, save, rename, confirmed deletion, background training, export, live analysis, multi-model page submission and all navigation destinations. The dashboard fit a 390-pixel viewport. Initial browser selectors and a text-field commit were corrected before the passing rerun.

Button audit covered seven distinct application actions: file browse/upload, validate and save, rename, delete import, start training, export run and analyze. All seven workflows passed. Analyze is shared by two pages. Rename, delete and analyze have context-dependent enablement. No permanently disabled or removed action buttons. OS-native file dialog interaction was represented by browser file selection. The UI tests did not exhaust every parameter combination or audit every browser-provided toolbar control.

## Research integrity and limitations

Both source ZIP archives remain intact. A validation guard rejected cross-split text overlap and preserved the failed run. The separate filtered derivative removed all three language views of each affected source before fitting. Normalized text and source IDs are disjoint across splits in this derivative. This check cannot rule out semantic paraphrases or near-duplicates. Synthetic QA metrics stay in temporary storage. The live SQLite history may include actual predictions made during QA.

Word SVM offers the strongest observed performance here. The XLM-R checkpoint collapsed to one class and should be described as a failed predictive baseline despite successful execution. IndicBERT requires separately granted repository access. Qwen reload relies on its pretrained base in the local Hugging Face cache. This build offers LoRA, with QLoRA and safe job cancellation unavailable. A killed worker can leave stale status. Live script-based language detection is limited for mixed-language or romanized input. The final suite did not benchmark concurrent GPU inference, evaluate translation quality, test every hyperparameter, or establish unseen-source performance beyond the supplied filtered holdout.
