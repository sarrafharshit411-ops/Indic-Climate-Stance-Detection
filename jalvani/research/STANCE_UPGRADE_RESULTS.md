# GWSD ensemble improvement study

The search used the audited dataset and the original ensemble as the reference. Each learned decision rule was fitted on four validation folds and evaluated on the fifth. Each translation family stayed in a single fold. Base models had already used this validation corpus for checkpoint selection, so these figures are exploratory.

Decision-rule candidates evaluated: 2700. The 615 validation rows represent 205 source families.

| Method | Validation macro-F1 | DISAGREE F1 | Bengali macro-F1 |
|---|---:|---:|---:|
| Current ensemble | 0.6680 | 0.6316 | 0.6504 |
| Class offsets only | 0.6740 | 0.6250 | 0.6614 |
| Blend and offsets | 0.6559 | 0.6169 | 0.6483 |
| Blend, offsets and specialist | 0.6575 | 0.6108 | 0.6567 |
| Blend with conflict-filtered specialist | 0.6575 | 0.6108 | 0.6567 |
| Calibrated original blend | 0.6634 | 0.6211 | 0.6492 |
| Bengali expert routing | 0.6292 | 0.5685 | 0.5361 |
| Indic claim-conditioned | 0.6290 | 0.5670 | 0.6130 |
| Indic focal weighted sampling | 0.6198 | 0.5584 | 0.5813 |
| Indic translation consistency | 0.6381 | 0.5503 | 0.6130 |
| Aligned translations (research only) | 0.6692 | 0.6310 | 0.6531 |

**Decision:** Published validation-selected upgrade.

The selected method was Class offsets only. The exploratory paired source-bootstrap interval for its validation macro-F1 change is -0.0017 to +0.0139. This interval does not account for all model selection.

The selected configuration was locked before the existing holdout was opened. The earlier project has reported this holdout. These paired results describe performance on the same benchmark.

| Holdout metric | Existing ensemble | Validation-selected upgrade |
|---|---:|---:|
| Macro-F1 | 0.6383 | 0.6387 |
| Accuracy | 0.6633 | 0.6633 |
| AGREE F1 | 0.6737 | 0.6695 |
| DISAGREE F1 | 0.5400 | 0.5419 |
| NEUTRAL F1 | 0.7013 | 0.7045 |
| English macro-F1 | 0.7018 | 0.7118 |
| Hindi macro-F1 | 0.6272 | 0.6186 |
| Bengali macro-F1 | 0.5864 | 0.5854 |

## Data quality

4 training source IDs were involved in conflicting normalized texts. One test fit a binary specialist with those entire source families excluded. The original corpus and test set were preserved.
The annotation CSV lists 120 training sources ranked by text-label conflicts and source-grouped cross-fitted model diagnostics. The scores are review signals. No new human annotation or external holdout was available.
