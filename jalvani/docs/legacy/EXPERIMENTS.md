# Experiment protocol

The multilingual archive contains 2,300 source rows and three aligned language views. Its manifest reports stratified splitting with seed 42 and alphabetical resolution of tied worker votes. Compare all baselines on GWSD-overlap-filtered.json. The derivative removes every source ID associated with a normalized text occurring across supplied split boundaries, including all translations of those IDs. No rows change splits. This excludes 271 sources and may change representativeness.

Train-only TF-IDF fitting prevents vocabulary and document-frequency leakage. The four baseline configurations were fixed before inspecting test results. Validation and test metrics are separately identified in each JSON record. For future tuning use validation exclusively and reserve a fresh holdout if selecting configurations after inspecting these test results. Translations share content and are correlated observations.

backend/prepare.py reproduces the derivative and creates four new run records. Run from the project root. Model files are local joblib artifacts. Load only trusted project-generated files.

## Multilingual sentence embeddings · 23 November 2026

Run 797aadc2a42243c296197579f32d7ecd fits an SVM on frozen multilingual MiniLM sentence embeddings. Train, validation and test are the same filtered splits as the original baselines. Sixteen SVM configurations varied kernel, regularization and class balancing. Validation macro-F1 selected the balanced RBF kernel with C=1. The checkpoint then scored 0.5852 test macro-F1 and 0.6047 accuracy, versus 0.5495 and 0.5796 for Word SVM. DISAGREE remains the weakest class (F1 0.4977). The existing test set had already been used for reporting earlier experiments, so replication on fresh source texts is needed to establish generalization.

Select Multilingual MiniLM + SVM in Training Center to reproduce the search. The experiment record stores all candidate validation scores and the Hugging Face encoder revision. Keep the cached encoder alongside the joblib classifier when moving the project to another machine.
