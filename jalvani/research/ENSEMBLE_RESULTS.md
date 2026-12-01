# Ensemble and emotion-routing study

The audited validation set contains 615 rows in 205 source groups. Three translations of each source stay together in every router fold. The base checkpoints were selected on this validation set, so the router figures are exploratory even though router fitting is out of fold. We used the held-out 597-row set only after selecting the equal-weight triple. This test set was reported in earlier project phases.

| Method | Validation macro-F1 |
|---|---:|
| XLM-R weighted | 0.6285 |
| MuRIL weighted | 0.6143 |
| IndicBERT v2 weighted | 0.6569 |
| Language routing | 0.6340 |
| Equal pair | 0.6344 |
| 60/40 pair | 0.6357 |
| Pair stack (grouped OOF) | 0.6330 |
| Equal triple | 0.6680 |
| Triple stack (grouped OOF) | 0.6558 |
| Disagreement stack without emotion (grouped OOF) | 0.6571 |
| Disagreement stack with emotion (grouped OOF) | 0.6558 |

The best configuration averages the three model probability vectors in canonical stance order. The emotion ablation used 11 sigmoid features from tabularisai/multilingual-emotion-classification, on rows where the stance experts disagreed. CLIP was excluded because the audited data has no image input.

| Breakdown | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| English | 0.7189 | 0.7018 |
| Hindi | 0.6334 | 0.6272 |
| Bengali | 0.6504 | 0.5864 |
| Overall | 0.6680 | 0.6383 |

Test accuracy 0.6633. Per-class test F1 is AGREE 0.6737, DISAGREE 0.5400, NEUTRAL 0.7013.

Run ID 13fc503e6d1245e9a95fe6dd3bc9e193. Research details are in ensemble-study.json.
