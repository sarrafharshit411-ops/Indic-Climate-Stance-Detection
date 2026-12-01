# Portable GWSD model

The portable checkpoint is a word unigram and bigram TF-IDF pipeline with class-balanced LinearSVC. It supports English, Hindi and Bengali. Reproduce with python scripts/train_portable.py from the project root. The exact split protection and three validation comparisons are recorded in the script and portable.json.

The selected model reached 55.11% overall validation macro-F1 on 690 translated rows. Its compressed checkpoint is 1,288,281 bytes. The local research ensemble has separate data and evaluation results. The SVM outputs class labels and exposes no calibrated probabilities.

The checkpoint is intended for demonstration. Use only the trusted artifact supplied with this workspace. Original archives, evaluation files and research checkpoints are excluded from the Docker image.
