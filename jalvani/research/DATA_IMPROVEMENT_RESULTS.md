# Training-data ablation

Both data-focused IndicBERT variants used the original training recipe and seed. The data variants remove training source families involved in exact normalized text conflicts. The second variant additionally includes authored multilingual stance contrasts. The new examples are synthetic and have no independent human annotation.

The clean split removed 4 source families. The augmented split added 72 training examples. Validation retained 615 rows and test retained 597 rows, verified against the audited dataset. Both derivatives passed normalized-text, source-ID and near-duplicate split checks.

## Validation results

| Standalone IndicBERT | Macro-F1 | DISAGREE F1 | Bengali macro-F1 |
|---|---:|---:|---:|
| Original IndicBERT | 0.6569 | 0.5900 | 0.6509 |
| Clean only | 0.6398 | 0.5759 | 0.6228 |
| Clean + authored contrasts | 0.6471 | 0.5534 | 0.6192 |
| Unfrozen embeddings | 0.6339 | 0.5588 | 0.6177 |

The unfrozen experiment used the original audited training data, batch size 4, accumulation 4, and learning rate 1e-5. Those changes mean its score does not isolate the effect of unfreezing embeddings.

| Fixed ensemble | Macro-F1 | DISAGREE F1 | Bengali macro-F1 |
|---|---:|---:|---:|
| Current tuned ensemble | 0.6740 | 0.6250 | 0.6614 |
| Clean only replacement | 0.6333 | 0.5699 | 0.5906 |
| Clean only fourth member | 0.6578 | 0.6073 | 0.6305 |
| Clean + authored contrasts replacement | 0.6631 | 0.6091 | 0.6418 |
| Clean + authored contrasts fourth member | 0.6614 | 0.5930 | 0.6420 |
| Unfrozen embeddings replacement | 0.6473 | 0.5888 | 0.6199 |
| Unfrozen embeddings fourth member | 0.6540 | 0.5829 | 0.6252 |

Current tuned ensemble led validation. No new test evaluation.

The development set and test set have been used in prior GWSD project phases. An independent evaluation requires new source-disjoint data. The per-configuration bootstrap intervals in the JSON do not account for selecting the largest observed validation score.
