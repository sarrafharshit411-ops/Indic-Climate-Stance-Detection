# Platform architecture

The desktop launcher opens Streamlit on loopback port 8517. Streamlit and the optional FastAPI service on port 8518 call the same Python model registry, inference, data-quality and job functions. Each server has its own resident-model memory. Run GPU jobs sequentially on the RTX 4060.

## Data

The original ZIP archives and the older exact-overlap-filtered JSON remain available. The versioned research dataset removes lower-priority source families that meet the near-duplicate threshold. Similarity is same-language TF-IDF cosine on character 3–5-grams at 0.92. For a cross-split match, retain test, then validation, then training. All translations of excluded source IDs are removed together. This version retains the earlier holdout exactly. The audit records the dataset SHA-256, flagged pairs and excluded IDs. Lexical similarity cannot detect every semantic paraphrase. Script presence is only a translation quality heuristic.

Upload CSV, TSV or JSON through Dataset Management. Choose a label mapping and preserve a supplied split, or explicitly request stratification. Dataset Details provides filters, cleaning and reviewed augmentation. Derivatives receive new filenames. A reviewed paraphrase or translation must reference a training source, keep its stance and pass a split-overlap check. Original texts, meaningful punctuation and negation stay intact.

## Training and selection

The classical lab fits vectorizers on training rows only. It compares word and combined word/character features, regularization, smoothing and imbalance settings. The primary transformer families are XLM-R and MuRIL. They use variable-length padding, gradient accumulation, a warmup schedule, mixed precision on CUDA, validation-based saving, and early stopping. Available sampling methods include standard shuffle, weighted replacement, class oversampling and interleaved balanced batches. Class weighting and focal loss are configurable. Input word embeddings remain frozen to reduce VRAM. The optional paired-claim trial initializes the same XLM-R architecture from Symanto's multilingual NLI checkpoint. It supplies the claim as the second sequence and explicitly remaps the initial output head. This checkpoint is licensed CC BY-NC-SA 3.0. See the publisher license in the local Hugging Face snapshot.

Searches have a family list, trial budget, time budget, validation target and no-improvement stop. Trial records persist under experiments and search logs under logs. Later searches can adjust minority weights according to the leading validation checkpoint's DISAGREE precision and recall. Manual GPU training is backgrounded. Stop requests are observed at safe batch boundaries or between trials; an in-flight classical estimator fit must finish. Windows advisory locks protect new primary GPU training workers. The API and Streamlit provide separate entry points for single predictions, comparisons, model loading and memory release.

## Registry and inference

The authoritative registry reads completed run records, verifies artifact existence, groups comparable records by architecture and dataset, and ranks eligible all-language runs on the audited version by validation macro-F1. The best-model JSON points to the winning artifact and preserves configuration and dataset identity. Default live inference uses the leading eligible model and supports manual selection. Historical experiments, including IndicBERT v2 and mBERT, remain auditable. The LLM Lab exposes Qwen2.5-0.5B-Instruct and the local adapter. JSON generation uses schema checking, retry, and label fallback. Generated reasons and perturbation-based classifier explanations are different outputs.

Registry operations load one resident model per inference runtime, unload it, verify pretrained downloads or delete a confirmed local training artifact. Deletion protects the current winner and keeps experiment provenance. Qwen and transformer memory requirements depend on precision, sequence length and batch size. Artifact size is disk usage; the Settings page shows live RAM and VRAM separately.

## Reporting

Validation results include class and language metrics, normalized model comparisons, confusion matrices and observed errors. Token deletion measures the change in the predicted class probability and is restricted to the first 24 whitespace-separated positions. Linear coefficient contributions apply only to supported classifiers. Source-group bootstrap intervals account for the correlation among translated versions. Test metrics are computed for the validation-selected winner. For a new research claim, use a fresh external source-grouped holdout because earlier project phases already reported this test set.

SQLite stores prediction summaries without raw input text. Runs, dataset audits, manifests and research reports are JSON. Inputs and outputs are local files. The application is intended for a trusted single-user desktop; the services have no internet-facing authentication or multi-tenant isolation.


The paired-claim comparison used revision d3e3fd247745cb7f47d411b824f14acb9431efc1. Its saved run records retain the initial head remapping and hypothesis. [Symanto XLM-R NLI checkpoint and license](https://huggingface.co/symanto/xlm-roberta-base-snli-mnli-anli-xnli/tree/d3e3fd247745cb7f47d411b824f14acb9431efc1)
