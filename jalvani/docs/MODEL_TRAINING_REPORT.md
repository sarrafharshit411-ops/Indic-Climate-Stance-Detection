# Jalvani AI model and fine-tuning report

## Model selection and use

The dashboard and CSV exporter default to the validation-tuned IndicBERT v2 and MuRIL ensemble. Each model predicts Against, Favour or None for the claim that climate change and global warming are a serious concern. Submission labels are DISAGREES, AGREES and NEUTRAL. The Indic study used 2,700 training, 150 validation and 150 internal-test rows. The frozen GWSD transfer benchmark contains 396 screened rows.

| Dashboard model | Validation macro-F1 | Internal macro-F1 | Hindi internal | Bengali internal | GWSD transfer |
|---|---:|---:|---:|---:|---:|
| Character SVM | 64.44% | 63.39% | 62.64% | 64.23% | 50.74% |
| MuRIL weighted | 71.52% | 74.39% | 75.90% | 72.83% | 54.49% |
| IndicBERT v2 weighted | 72.56% | 75.75% | 76.31% | 75.26% | 50.18% |
| XLM-R weighted | 65.27% | 65.58% | 66.94% | 64.12% | 55.97% |
| mBERT | 57.72% | 63.31% | 64.52% | 62.12% | 51.94% |
| mDeBERTa NLI | 67.52% | 76.42% | 75.13% | 77.71% | 59.29% |
| XLM-R NLI | 62.07% | 68.75% | 73.35% | 64.20% | 55.13% |
| Equal-weight transformer ensemble | 68.63% | 74.07% | 75.81% | 72.38% | 53.11% |
| Validation-tuned transformer ensemble | 75.14% | 76.62% | 76.19% | 77.04% | 54.58% |
| IndicBERT v2 checkpoint average | 73.48% | 73.51% | 76.31% | 70.76% | 51.45% |
| Earlier mDeBERTa blend | 73.67% | 77.48% | 77.61% | 77.49% | 55.30% |
| Cross-validated transformer ensemble | 74.14% | 79.45% | 77.56% | 81.46% | 56.13% |
| Hindi and Neutral fine-tuned ensemble | 74.35% | 76.74% | 76.25% | 77.26% | 55.03% |
| Qwen2.5-0.5B Instruct · LoRA | 58.76% | 54.78% | 58.50% | 51.02% | 44.99% |

## Classical models

Class-balanced support vector machines and logistic regression used TF-IDF features. Word features included single words and word pairs. Character features spanned two to five characters. Training compared human-only, balanced human/synthetic and full-data mixes.

| Model | Mix | Rows | Validation macro-F1 |
|---|---|---:|---:|
| Word SVM | Human only | 700 | 58.12% |
| Character SVM | Human only | 700 | 59.35% |
| Word + character SVM | Human only | 700 | 60.97% |
| Word + character logistic | Human only | 700 | 59.51% |
| Word SVM | 50% synthetic | 1400 | 63.89% |
| Character SVM | 50% synthetic | 1400 | 61.94% |
| Word + character SVM | 50% synthetic | 1400 | 62.13% |
| Word + character logistic | 50% synthetic | 1400 | 63.02% |
| Word SVM | Train | 2700 | 59.60% |
| Character SVM | Train | 2700 | 64.44% |
| Word + character SVM | Train | 2700 | 63.12% |
| Word + character logistic | Train | 2700 | 63.23% |

## Base checkpoints and trial settings

A local model path identifies a warm start from a saved checkpoint. Epochs below are planned. The effective batch includes gradient accumulation. See the detailed histories below for selection decisions.

| Model | Run | Base checkpoint or parent | Dataset | Learning rate | Epochs | Token limit | Batch | Effective batch |
|---|---|---|---|---:|---:|---:|---:|---:|
| MuRIL weighted | d9493bd43e1349c0bae44bbf4237bc12 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\0a5874902c14401f907c0dce39ecfed3\42 | Indic-verified-focus-balanced.json  | 6E-06 | 3 | 160 | 8 | 16 |
| MuRIL weighted | 9ce430148406497ba7fc1d582a2a4890 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\0a5874902c14401f907c0dce39ecfed3\42 | Indic-verified-balanced.json  | 1.1E-05 | 3 | 192 | 6 | 18 |
| MuRIL weighted | bc7e7085389e4424933d144609b20f8a | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\0a5874902c14401f907c0dce39ecfed3\42 | Indic-verified-full.json  | 1.2E-05 | 3 | 128 | 8 | 16 |
| MuRIL weighted | f1cfe72ac02c4169a38959118dde2019 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\0a5874902c14401f907c0dce39ecfed3\42 | Indic-verified-adapt.json  | 1.5E-05 | 3 | 128 | 8 | 16 |
| MuRIL weighted | 39bd7a0a83f3445c8f216ba6a3dbdb11 | google/muril-base-cased | Indic-verified-human.json  | 3E-05 | 5 | 128 | 8 | 16 |
| MuRIL weighted | 0a5874902c14401f907c0dce39ecfed3 | google/muril-base-cased | Indic-verified-balanced.json  | 4E-05 | 4 | 112 | 8 | 16 |
| IndicBERT v2 weighted | c5bbd0ab1b0c4b6cace0c65c81bda282 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\ed6f5ebbbb604aec8736c94f825b3104\42 | Indic-verified-focus-balanced.json  | 5E-06 | 3 | 160 | 8 | 16 |
| IndicBERT v2 weighted | 1b7237fc07724ff484bb547a9059f377 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\ed6f5ebbbb604aec8736c94f825b3104\42 | Indic-verified-balanced.json  | 8E-06 | 3 | 192 | 6 | 18 |
| IndicBERT v2 weighted | 5bc135c12cc74454a47029c19edb6008 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\ed6f5ebbbb604aec8736c94f825b3104\42 | Indic-verified-full.json  | 1.2E-05 | 3 | 128 | 8 | 16 |
| IndicBERT v2 weighted | c022baf738024d7b89bacd925d6d6bd9 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\ed6f5ebbbb604aec8736c94f825b3104\42 | Indic-verified-adapt.json  | 1.5E-05 | 3 | 128 | 8 | 16 |
| IndicBERT v2 weighted | eed1666853c4406f8ff97900c550c08e | ai4bharat/IndicBERTv2-MLM-only | Indic-verified-human.json  | 3E-05 | 5 | 128 | 8 | 16 |
| IndicBERT v2 weighted | ed6f5ebbbb604aec8736c94f825b3104 | ai4bharat/IndicBERTv2-MLM-only | Indic-verified-balanced.json  | 4E-05 | 4 | 112 | 8 | 16 |
| XLM-R weighted | 8d9903e5678f4dceb481e2a3ba6d8b80 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\5cce2f624339454394a4c9b5f41fdded\42 | Indic-verified-full.json  | 1.5E-05 | 4 | 192 | 6 | 18 |
| XLM-R weighted | 533971e3f30142d8aaf8d00a01f0f6d6 | FacebookAI/xlm-roberta-base | Indic-verified-human.json  | 3E-05 | 5 | 128 | 8 | 16 |
| XLM-R weighted | 5cce2f624339454394a4c9b5f41fdded | FacebookAI/xlm-roberta-base | Indic-verified-balanced.json  | 4E-05 | 4 | 112 | 8 | 16 |
| mBERT | 212f447008c0499b89389b9118bd80f9 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\1c9c56aceec44a8c955725884be6daee\42 | Indic-verified-human.json  | 9E-06 | 3 | 224 | 6 | 18 |
| mBERT | 1c9c56aceec44a8c955725884be6daee | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\79d99a50a8294da18497111d906c399e\42 | Indic-verified-full.json  | 1.7E-05 | 4 | 192 | 6 | 18 |
| mBERT | 978690d2368c4179b00ce15d3944d5a8 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\79d99a50a8294da18497111d906c399e\42 | Indic-verified-balanced.json  | 2.2E-05 | 4 | 192 | 6 | 18 |
| mBERT | 79d99a50a8294da18497111d906c399e | google-bert/bert-base-multilingual-cased | Indic-verified-full.json  | 3E-05 | 3 | 128 | 8 | 16 |
| mBERT | 5727eca8a1004330b87f08b96e0a5081 | google-bert/bert-base-multilingual-cased | Indic-verified-balanced.json  | 4E-05 | 4 | 112 | 8 | 16 |
| mDeBERTa NLI | 29d3c6fa356242d1882d1808d2866bd5 | C:\Users\OMEN\OneDrive\Desktop\jalvani\models\005c84d7df7f4b87bc439249d0ca5ac0\123 | Indic-verified-focus-human.json  | 7E-06 | 3 | 160 | 8 | 16 |
| mDeBERTa NLI | 005c84d7df7f4b87bc439249d0ca5ac0 | MoritzLaurer/mDeBERTa-v3-base-mnli-xnli | Indic-verified-human.json  | 1.2E-05 | 4 | 160 | 6 | 18 |
| mDeBERTa NLI | 70097bcf160047abbdd411b23df0c797 | MoritzLaurer/mDeBERTa-v3-base-mnli-xnli | Indic-verified-balanced.json  | 1.6E-05 | 4 | 160 | 6 | 18 |
| XLM-R NLI | 5a54462e86424e29a1effd827d288a5f | symanto/xlm-roberta-base-snli-mnli-anli-xnli | Indic-verified-balanced.json  | 1.5E-05 | 4 | 160 | 8 | 16 |
| Qwen2.5-0.5B Instruct · LoRA | 9e9b7e210aea416ca8093163588dbe15 | Qwen/Qwen2.5-0.5B-Instruct | Indic-verified-human.json Human only | 4E-05 | 3 | 224 | 6 | 18 |
| Qwen2.5-0.5B Instruct · LoRA | c4b3166ebadb4674bbd39749be695273 | Qwen/Qwen2.5-0.5B-Instruct | Indic-verified-balanced.json 50% synthetic | 0.00015 | 4 | 128 | 8 | 16 |

## How the deployed configurations work

The balanced IndicBERT v2, MuRIL and XLM-R winners used a 112-token limit, learning rate 0.00004, cosine scheduling, 8% warm-up, label smoothing 0.04, weight decay 0.02 and six frozen lower layers. The equal-weight ensemble combines all three. Validation tuning selected relative weights 2, 1 and 0 respectively, so the default uses only IndicBERT and MuRIL. It multiplies class scores by approximately 1.000, 1.221 and 0.819 in archive label order.

mBERT started from cased multilingual BERT. It learned from training labels and teacher predictions from IndicBERT and MuRIL. The tuned mBERT runs independently at inference. The two NLI models encode the claim and comment together. XLM-R NLI also trained for consistency between Hindi and Bengali versions.

Qwen2.5-0.5B-Instruct is the generative language model. A LoRA adapter learned to score three permitted response tokens. The initial balanced-data adapter scored 55.62% on validation. Its human-only refinement used 700 rows, rank 16, a 224-token window, learning rate 0.00004, 45% teacher loss and temperature 1.6. Epoch 2 was selected, reaching 58.76% validation and 54.78% internal-test macro-F1.

The IndicBERT checkpoint average combines two IndicBERT runs. The earlier mDeBERTa blend used IndicBERT, MuRIL and mDeBERTa NLI with relative weights 2, 1 and 0.5. The four-checkpoint ensemble used IndicBERT, MuRIL, a second IndicBERT and mDeBERTa NLI with weights 2, 1, 0.5 and 1. Its 79.45% internal score came from a repeatedly used holdout. The Hindi/Neutral ensemble instead added focused MuRIL with weight 0.35.

## Recorded studies and historical models

The linked studies provide the historical run inventory and evaluation protocols. Earlier GWSD research includes English and uses different validation and test populations.

- [All earlier research models, CPU baselines, individual runs and metrics](EXPERIMENT_RESULTS.md).
- [Encoder trials, mBERT distillation, grouped ensemble selection and Hindi/Neutral loss weighting](INDIC_TRANSFORMER_RESULTS.md).
- [Qwen training, prompted baseline and adapter selection](INDIC_DATASET_AND_SUBMISSION.md).
- [Cross-dataset testing and supervised examiner-style retraining](CROSS_DATASET_RESULTS.md).
- [Exact ensemble configurations and checkpoint IDs](../research/indic-transformers.json).
- [Dataset exploration and evaluation protocol](DATASET_EXPLORATION_REPORT.md).
