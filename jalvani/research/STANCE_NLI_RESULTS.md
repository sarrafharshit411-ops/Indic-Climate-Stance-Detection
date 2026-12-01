# Fine-tuning study for 0.70 macro-F1

The target was 0.70 pooled macro-F1 and 0.70 macro-F1 in each language. Accuracy was a separate deployment criterion. The 615 validation observations and 597 existing holdout observations were preserved.

We fine-tuned mDeBERTa v3 initialized on multilingual natural-language inference. Each sentence was paired with the climate claim. The existing entailment, contradiction and neutral logits were mapped to GWSD stance labels before training. We compared class-balanced cross-entropy, label smoothing with a different seed and schedule, and a supervised data-transfer run using the SemEval climate training subset.

The downloaded NLI weights default to float16. Initial AdamW runs produced non-finite losses. The successful rerun explicitly loaded trainable parameters in float32 and used eager attention. Failed attempts remain in experiment history.

SemEval contributed 395 human-annotated English rows (212 agree, 15 disagree, 168 neutral). The official SemEval test split was excluded from training. Exact and near-duplicate checks were run against the GWSD splits. The data are used internally for research.

## Validation comparison

| Method | Macro-F1 | Accuracy | English F1 | Hindi F1 | Bengali F1 | DISAGREE F1 |
|---|---:|---:|---:|---:|---:|---:|
| Current tuned ensemble | 0.6740 | 0.6878 | 0.7303 | 0.6295 | 0.6614 | 0.6250 |
| mDeBERTa NLI + SemEval standalone | 0.6346 | 0.6553 | 0.7416 | 0.5560 | 0.5941 | 0.5632 |
| mDeBERTa NLI + SemEval as fourth member | 0.6710 | 0.6829 | 0.7148 | 0.6223 | 0.6745 | 0.6283 |
| mDeBERTa NLI + SemEval in place of XLM-R | 0.6602 | 0.6780 | 0.7187 | 0.5995 | 0.6578 | 0.5978 |
| mDeBERTa NLI + SemEval added only for English | 0.6692 | 0.6829 | 0.7148 | 0.6295 | 0.6614 | 0.6186 |
| mDeBERTa NLI + SemEval added only for Bengali | 0.6781 | 0.6894 | 0.7303 | 0.6295 | 0.6745 | 0.6387 |
| mDeBERTa NLI + SemEval added for English and Bengali | 0.6732 | 0.6846 | 0.7148 | 0.6295 | 0.6745 | 0.6321 |
| mDeBERTa class-balanced NLI standalone | 0.6489 | 0.6602 | 0.7336 | 0.5708 | 0.6340 | 0.6082 |
| mDeBERTa class-balanced NLI as fourth member | 0.6705 | 0.6797 | 0.7342 | 0.6054 | 0.6704 | 0.6364 |
| mDeBERTa class-balanced NLI in place of XLM-R | 0.6716 | 0.6829 | 0.7418 | 0.6040 | 0.6639 | 0.6316 |
| mDeBERTa class-balanced NLI added only for English | 0.6761 | 0.6878 | 0.7342 | 0.6295 | 0.6614 | 0.6327 |
| mDeBERTa class-balanced NLI added only for Bengali | 0.6766 | 0.6862 | 0.7303 | 0.6295 | 0.6704 | 0.6425 |
| mDeBERTa class-balanced NLI added for English and Bengali | 0.6785 | 0.6862 | 0.7342 | 0.6295 | 0.6704 | 0.6497 |
| mDeBERTa smoothed NLI standalone | 0.6356 | 0.6569 | 0.7146 | 0.5542 | 0.6380 | 0.5528 |
| mDeBERTa smoothed NLI as fourth member | 0.6703 | 0.6829 | 0.7246 | 0.6161 | 0.6704 | 0.6256 |
| mDeBERTa smoothed NLI in place of XLM-R | 0.6641 | 0.6797 | 0.7286 | 0.6010 | 0.6607 | 0.6082 |
| mDeBERTa smoothed NLI added only for English | 0.6723 | 0.6862 | 0.7246 | 0.6295 | 0.6614 | 0.6218 |
| mDeBERTa smoothed NLI added only for Bengali | 0.6768 | 0.6878 | 0.7303 | 0.6295 | 0.6704 | 0.6387 |
| mDeBERTa smoothed NLI added for English and Bengali | 0.6751 | 0.6862 | 0.7246 | 0.6295 | 0.6704 | 0.6354 |
| Average of mDeBERTa runs | 0.6476 | 0.6667 | 0.7443 | 0.5622 | 0.6307 | 0.5792 |
| Current ensemble + averaged mDeBERTa | 0.6750 | 0.6862 | 0.7325 | 0.6166 | 0.6745 | 0.6354 |

Published validation-selected upgrade.

Validation choice was mDeBERTa NLI + SemEval added only for Bengali.

## Locked test comparison

| Metric | Previous live | Selected trial |
|---|---:|---:|
| Macro-F1 | 0.6387 | 0.6435 |
| Accuracy | 0.6633 | 0.6683 |
| English macro-F1 | 0.7118 | 0.7118 |
| Hindi macro-F1 | 0.6186 | 0.6186 |
| Bengali macro-F1 | 0.5854 | 0.5987 |
| AGREE F1 | 0.6695 | 0.6752 |
| DISAGREE F1 | 0.5419 | 0.5482 |
| NEUTRAL F1 | 0.7045 | 0.7070 |

Target on locked test: unmet.

The audited test set has been evaluated in earlier phases. Independently confirming this target requires a new source-disjoint evaluation.

[mDeBERTa checkpoint](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) · [SemEval-2016 stance task](https://aclanthology.org/S16-1003/)

The SemEval transfer run was interrupted during its fourth epoch. The epoch-two checkpoint was reloaded and reproduced its recorded 0.634640 validation macro-F1 before entering the comparison. Its final checkpoint therefore represents training through epoch two of the planned schedule.
