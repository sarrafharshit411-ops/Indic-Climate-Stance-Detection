# GWSD platform audit

The local application uses Streamlit, FastAPI, SQLite prediction history, JSON experiment records and local checkpoint directories. The four-family catalog hides the trained Qwen adapter and all classical baselines. Model Comparison ranks test metrics even though live prediction selects by validation. Five classical estimator families, a near-duplicate audit, validation error browser, language-specific comparisons and a persisted best-model reference are missing.

The earlier corpus has 4,875 training, 615 validation and 597 test observations across aligned English, Hindi and Bengali translations. Its exact-text and source-ID safeguards do not detect near duplicates. The earlier holdout has already been reported in previous experiments. New selection must use training and validation exclusively.

The host has an AMD Ryzen 7 7840HS, 15.3 GiB RAM, an RTX 4060 Laptop GPU with 8 GiB VRAM, and about 311 GiB free disk. Retain the working frontend, cold-load individual GPU models, run GPU trials sequentially, retain original archives/checkpoints, and use the existing tested prediction adapters.
