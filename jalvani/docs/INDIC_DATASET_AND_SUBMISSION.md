# Indic Climate Stance dataset and submission

The new dashboard at http://127.0.0.1:8517 uses the Hindi and Bengali dataset from Indic_Climate_Stance_Dataset_Final_Verified.zip. A byte-identical copy is in data/raw/original/. The archive is the labeled development dataset and supplies no professor input.csv.

| Supplied split | Rows | Human-labelled | Synthetic |
|---|---:|---:|---:|
| Train | 2,700 | 700 | 2,000 |
| Validation | 150 | 150 | 0 |
| Internal test | 150 | 150 | 0 |

Checks found zero cross-split overlaps by original ID, semantic group ID and normalized exact text. These checks do not establish the absence of paraphrases with differing group IDs. Both held-out sets contain 75 rows per language. The archive maps Against to 0, Favour to 1 and None to 2.

The model study compared 12 combinations of four linear model configurations and three supplied training mixes. The character TF-IDF SVM trained on all 2,700 training rows led on validation macro-F1 at 64.44%. On the internal test it reached 63.39% overall, 62.64% Hindi and 64.23% Bengali. Both languages remain below the 70% macro-F1 target. See models/production/indic-stance.json for the full experiment record. Reproduce with python scripts/train_indic.py.

## Professor’s CSV workflow

In Evaluation CSV, enter the assigned group ID and upload a UTF-8 CSV with exactly Id,text. The validator accepts quoted fields and preserves ID spelling, Unicode, leading zeros and row order. It stops on duplicate IDs, blank fields or malformed input. Download output_<group_id>.csv with exactly Id,label and one real prediction per input row.

The default output uses AGREES, DISAGREES and NEUTRAL from the previous assignment example. The Indic archive option uses Favour, Against and None. Confirm the exact required spelling from the supplied professor input, sample submission or rubric before final export. A bilingual smoke test is separate from the professor's unseen evaluation.

From the project root run python predict.py --input input.csv --output output_GROUPID.csv. Add --label-format "Indic archive" if instructed to use the archive labels. The CLI defaults to the Indic model. For older checkpoints, pass their ID as --model-id. The older research dashboard is runnable using python -m streamlit run app_research.py --server.port 8519. The separate React CPU demo and original research API still serve their earlier checkpoints.


## React dashboard and transformer tuning

Run python -m uvicorn deployment.indic_app:app --host 127.0.0.1 --port 8517 or use the Windows launcher. From frontend/web, run npm run check and npm exec vite -- build --config indic.vite.config.mts to rebuild. The build is served with its API on the same origin. The dashboard refreshes every five seconds and displays validation and internal test metrics, language filters, confusion matrices, and saved training trials. The browser can export with the validation leader or any available checkpoint. The Streamlit version remains available via python -m streamlit run app.py --server.port 8519.

IndicBERT v2, MuRIL and XLM-R are compared in [Indic transformer results](INDIC_TRANSFORMER_RESULTS.md). The validation-tuned ensemble is the default in the React dashboard and the CLI. Use --indic-model character-svm or a listed Indic checkpoint ID for a different run. The prior deployment app on port 7860 is separate.

## Qwen LLM experiment

JALVANI AI fine-tunes a compact Qwen2.5-0.5B-Instruct adapter on the supplied 1,400-row training subset with equal human-labelled and synthetic proportions. The model scores three allowed response tokens for the climate stance claim. The shared API and CSV exporter map them to the chosen output labels. The comparison records the prompted base model's validation metric, the tuned adapter's per-epoch scores and the frozen checkpoint's internal-test results. Validation and test files are held out from adapter fitting.

From the project root, run python scripts/train_indic_llm.py to reproduce training with the cached Qwen base model and PEFT. Choose Qwen2.5-0.5B Instruct · LoRA in the dashboard for live prediction and CSV export, or pass --indic-model qwen-lora to the existing CLI. The Qwen adapter uses the local CUDA GPU when available. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

### Measured Qwen results

| Run | Split | Macro-F1 | Accuracy |
|---|---|---:|---:|
| Qwen prompted base | Validation | 18.68% | 38.67% |
| Qwen LoRA, epoch 2 | Validation | 55.62% | 57.33% |
| Qwen LoRA, epoch 2 | Internal test | 53.37% | 54.67% |
| Qwen LoRA, Hindi | Internal test | 53.19% | 54.67% |
| Qwen LoRA, Bengali | Internal test | 53.54% | 54.67% |

Four epochs ran in 234 seconds. Epoch 2 led on validation and its adapter reproduced the recorded validation score after reload. The saved adapter weights are 8,676,008 bytes and require the cached base checkpoint. The text limit was 128 Qwen tokens before the instruction template. It truncated 46 of the 150 internal-test comments. The existing validation-tuned ensemble leads model selection. The Qwen scores use the supplied internal test.
