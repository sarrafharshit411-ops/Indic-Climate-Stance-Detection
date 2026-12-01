# GWSD AI research results

Dataset: GWSD-audited-v1.json. Ranked by validation macro-F1.

| Model | Macro-F1 | Accuracy | Weighted F1 | Macro precision | Macro recall | English F1 | Hindi F1 | Bengali F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XLM-R weighted | 0.6285 | 0.6341 | 0.6345 | 0.6269 | 0.6317 | 0.6953 | 0.6064 | 0.5864 |
| MuRIL weighted | 0.6143 | 0.6309 | 0.6290 | 0.6355 | 0.6023 | 0.6734 | 0.5724 | 0.5942 |
| Logistic Regression | 0.5566 | 0.5756 | 0.5748 | 0.5587 | 0.5563 | 0.6152 | 0.4973 | 0.5569 |
| Complement NB | 0.5429 | 0.5659 | 0.5636 | 0.5470 | 0.5454 | 0.5862 | 0.4976 | 0.5398 |
| Linear SVM | 0.5399 | 0.5707 | 0.5620 | 0.5727 | 0.5339 | 0.5801 | 0.4967 | 0.5369 |
| Extra Trees | 0.5144 | 0.5545 | 0.5451 | 0.5768 | 0.5020 | 0.5388 | 0.4714 | 0.5345 |
| Multinomial NB | 0.5092 | 0.5561 | 0.5421 | 0.5820 | 0.5005 | 0.5583 | 0.4803 | 0.4887 |
| Qwen LoRA | 0.2970 | 0.4114 | 0.3542 | 0.3444 | 0.3410 | 0.2276 | 0.3427 | 0.2854 |

Selected XLM-R weighted on validation. Its held-out macro-F1 is 0.6126.

The test corpus was evaluated in earlier project phases. Translations share source IDs. Script checks flag obvious language issues and cannot verify translation quality. Validation search introduces selection uncertainty.

## Selected checkpoint

Run b06551bfdc2646ed8e325ba3c2fde442. Dataset SHA-256 8b17209ead0976fc4ee6e31d6828b36b6c6e759ccd75df5b49836a6b9f68eb97.

| Class | Validation F1 | Test F1 | Test precision | Test recall | Test support |
|---|---:|---:|---:|---:|---:|
| AGREE | 0.6342 | 0.6798 | 0.6540 | 0.7078 | 243 |
| DISAGREE | 0.6036 | 0.5541 | 0.5079 | 0.6095 | 105 |
| NEUTRAL | 0.6478 | 0.6039 | 0.6635 | 0.5542 | 249 |

## Language results

| Language | Best family on validation | Best validation F1 | Selected model, test F1 |
|---|---|---:|---:|
| English | XLM-R weighted | 0.6953 | 0.6948 |
| Hindi | XLM-R weighted | 0.6064 | 0.5740 |
| Bengali | MuRIL weighted | 0.5942 | 0.5696 |

## Resources

| Family | Run wall time (s) | Artifact MiB | Validation inference ms/row |
|---|---:|---:|---:|
| XLM-R weighted | 166.4 | 1077.0 | 16.93 |
| MuRIL weighted | 143.0 | 912.3 | 4.67 |
| Logistic Regression | 3.7 | 1.9 | 0.27 |
| Complement NB | 2.5 | 3.2 | 0.26 |
| Linear SVM | 1.1 | 1.6 | 0.04 |
| Extra Trees | 7.6 | 12.2 | 0.41 |
| Multinomial NB | 2.6 | 2.7 | 0.28 |
| Qwen LoRA | 630.9 | 13.0 | 41.39 |

Wall time includes checkpointing and evaluation. Batched inference timings depend on loading behavior. Adapter sizes exclude base weights. Per-class precision/recall, confusion matrices, per-language reports, source-cluster bootstrap intervals and trial configurations are in results.json.