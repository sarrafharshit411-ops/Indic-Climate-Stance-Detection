# Model guide

The four CPU baselines use word unigrams and bigrams. Two SVM variants also include character 3–5-grams and the balanced variant weights classes inversely by training frequency. Logistic regression supplies class probabilities. SVM margins are not calibrated probabilities.

Training Center launches a separate Python process. All-language training pools the language views of training sources. Open Experiment History for configuration, validation and test metrics, confusion matrices and errors. Confusion matrix rows are true classes and columns are predictions in AGREE, DISAGREE, NEUTRAL order.

The experimental neural trainer supports XLM-R, IndicBERT and Qwen2.5-0.5B-Instruct. Its defaults are one epoch, batch two, length 128 and AdamW. Run python backend/neural.py --help for options. The first run downloads model weights. CUDA is selected when available. Qwen trains rank-eight LoRA adapters on attention query and value projections with response-only loss. Its inference code scores each allowed label completion by mean token loss. QLoRA is unavailable. Treat neural runs as experimental until checkpoint reload, inference and evaluation succeed.

The Qwen checkpoint carries the Apache 2.0 license and fits on the inspected GPU with unquantized LoRA and batch size two. The classifier selects the lowest mean completion loss among the three allowed stance labels. The pretrained base stays in the Hugging Face cache, and the project stores its tokenizer and adapter. [Publisher model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

The original neural runs used constant learning rates, AdamW with weight decay 0.01 and one update per batch. XLM-R froze the embedding layer. Qwen used bfloat16 adapters and a frozen base. CLI options also expose warmup, gradient accumulation and gradient checkpointing in subsequent runs.

## Notebook replacement training

The four locally trained families are weighted XLM-R, weighted MuRIL, weighted IndicBERT v2 and a three-seed mBERT ensemble. Each uses the existing filtered GWSD train, validation and test splits. The saved classifiers use AGREE, DISAGREE and NEUTRAL in that order. The local runs fine-tune the transformer layers while freezing input word embeddings to fit the laptop GPU. Training uses 8 examples per batch, two gradient accumulation steps, AdamW and a linear learning-rate schedule with 10% warmup.

XLM-R and IndicBERT v2 train for four epochs, MuRIL for five, and mBERT for five per seed. Validation macro-F1 selects one checkpoint per seed. The ensemble averages probabilities across seeds 42, 123 and 2026 before choosing the label. These are local adaptations of the notebooks. Refer to the experiment JSON for local results.

Run `python train_replacements.py` to train all four, or use `--model "MuRIL weighted"` for one family. The activation command `python activate_replacements.py` checks every family on English, Hindi and Bengali and then writes the active catalog. Historical checkpoints and metrics remain accessible through Experiment History. Use `python verify_replacement_dashboard.py` for the post-activation regression check.
