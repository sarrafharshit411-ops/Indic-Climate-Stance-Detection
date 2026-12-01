# Experiment results

## Selected research checkpoint

Run `fa80e00c45744ec8a3b158580fa14978` uses the audited dataset fingerprint `8b17209ead0976fc4ee6e31d6828b36b6c6e759ccd75df5b49836a6b9f68eb97`. The archived selection is mDeBERTa NLI + SemEval added only for Bengali.

| Split | Language | Accuracy | Macro-F1 | Micro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| Validation | Overall | 0.6894 | 0.6781 | 0.6894 | 0.6878 |
| Validation | Bengali | 0.6878 | 0.6745 | 0.6878 | 0.6846 |
| Validation | English | 0.7366 | 0.7303 | 0.7366 | 0.7359 |
| Validation | Hindi | 0.6439 | 0.6295 | 0.6439 | 0.6425 |
| Historical test | Overall | 0.6683 | 0.6435 | 0.6683 | 0.6661 |
| Historical test | Bengali | 0.6281 | 0.5987 | 0.6281 | 0.6240 |
| Historical test | English | 0.7286 | 0.7118 | 0.7286 | 0.7273 |
| Historical test | Hindi | 0.6482 | 0.6186 | 0.6482 | 0.6468 |

Micro-F1 equals accuracy for exhaustive single-label classification. The historical test was inspected in previous project phases. A fresh independent test is needed to verify generalization.

## CPU deployment study

Three new balanced classifiers were fitted on 1,174 training sources in three languages. All used seed 42. Selection used 690 validation rows. Training data excludes held-out GUIDs and normalized exact matches from both archives. Lexical near matches remain a limitation of this protocol. The original and audited validation populations differ.

| Model | Validation macro-F1 | Fit seconds | Validation prediction and reporting seconds |
|---|---:|---:|---:|
| word-logistic | 0.5493 | 1.516 | 0.041 |
| word-svm | 0.5511 | 0.352 | 0.034 |
| word-char-svm | 0.5504 | 1.899 | 0.165 |

## Research model comparisons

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



## Experiment ledger

| Run | Model | Dataset | Status | Duration (s) | Validation macro-F1 | Test macro-F1 |
|---|---|---|---|---:|---:|---:|
| 09752f3eb4914084aab39a3e8bd1c2ce | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 145.91655921936035 | 0.6290474408265568 | — |
| 0fc163ddf384447d844d3b9fdd6334d8 | mDeBERTa NLI | GWSD-audited-v1.json | FAILED | — | — | — |
| 0fdb2c7332f440cd9039f0ce27c80b66 | MuRIL weighted | GWSD-audited-v1.json | READY | 142.9765908718109 | 0.6143066203181246 | — |
| 1043fb26b2e347dbb6c7bfb8be5a4dee | XLM-R weighted | GWSD-audited-v1.json | READY | 155.17806124687195 | 0.6019711683890687 | — |
| 13fc503e6d1245e9a95fe6dd3bc9e193 | XLM-R + MuRIL + IndicBERT v2 | GWSD-audited-v1.json | READY | 15.591078758239746 | 0.6679622739413587 | 0.6383443193726126 |
| 28a00a5fff544804b1452927b1c1bb3a | MuRIL weighted | GWSD-audited-v1.json | READY | 140.1163558959961 | 0.6051033488316656 | — |
| 2bed6637a4fd403eb8d9303e8b7c8d23 | IndicBERT v2 weighted | GWSD-conflict-filtered-v1.json | READY | 306.70902490615845 | 0.6398081697708627 | — |
| 308d041e21c34b2b9c018389d22cf224 | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 61.41364097595215 | 0.5360613517226481 | — |
| 34e66fa1781242a2a5f12ff5007e9c46 | MuRIL weighted | GWSD-overlap-filtered.json | READY | 294.28480768203735 | 0.6244784934559631 | 0.6197393889503484 |
| 3535745807f940b288a693bd29ff1745 | mDeBERTa NLI | GWSD-audited-v1.json | READY | 620.0547618865967 | 0.6355601673574156 | — |
| 41c3cec23b514835a06adf6cc83f0320 | mBERT ensemble | GWSD-overlap-filtered.json | READY | 371.84516501426697 | 0.5856550285289918 | 0.60508342483133 |
| 454cb32efce745f1b182fefd437620e7 | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 145.99100947380066 | 0.6569102002837994 | — |
| 47c0a14341a544adbc02f205afb7eba4 | Complement NB | GWSD-audited-v1.json | READY | 0.7838668823242188 | 0.5085063154725115 | — |
| 4ad8166cded94552a88dd9a9d65573ea | Multinomial NB | GWSD-audited-v1.json | READY | 1.061272144317627 | 0.35540133321157885 | — |
| 50d2036c78f14253b907af7e358fd4dd | IndicBERT | GWSD-overlap-filtered.json | FAILED | 1.7679378986358643 | — | — |
| 5768b8e0ab324b71b552c83ba9efbf91 | mDeBERTa NLI | GWSD-audited-v1.json | FAILED | 3.8417248725891113 | — | — |
| 592a2038f9764e1983e41da819928fb2 | mBERT ensemble | GWSD-overlap-filtered.json | FAILED | 884.993331193924 | — | — |
| 59718697ba804493b32984fdfd95af1b | Linear SVM | GWSD-audited-v1.json | READY | 0.7875196933746338 | 0.5383786718923783 | — |
| 59f2d4c243554b94913c233ee4cf1015 | XLM-R weighted | GWSD-overlap-filtered.json | READY | 259.37638330459595 | 0.6202073060088075 | 0.6293004636731709 |
| 5a81baa883d9445ca41c5b7184eb86a3 | Qwen LoRA | GWSD-overlap-filtered.json | READY | 526.8769676685333 | 0.46721518646984483 | 0.42021390388008845 |
| 797aadc2a42243c296197579f32d7ecd | Multilingual MiniLM + SVM | GWSD-overlap-filtered.json | READY | 167.54367065429688 | 0.5978027463640059 | 0.5852293522391724 |
| 799fd60ed7a04ced9a91a11864e3cf7e | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 172.49548530578613 | 0.6381240214573548 | — |
| 7d0372143e6f403d979241bf9d0107c8 | Logistic regression | GWSD multilingual archive | FAILED | 0.08566451072692871 | — | — |
| 7dd9979f1c5e462aa8a1528e62d146cb | mDeBERTa NLI | GWSD-audited-v1.json | READY | 425.07355260849 | 0.6489475588342561 | — |
| 7ec3c92a83274ef69c67f6cfb7cc3e3d | XLM-R | GWSD-overlap-filtered.json | READY | 138.7446746826172 | 0.19212962962962962 | 0.19285714285714287 |
| 8b0ccfdb9e994f6c97f45ad98d71e7fe | Complement NB | GWSD-audited-v1.json | READY | 2.4908621311187744 | 0.5429325236792905 | — |
| 8b1d6cfe6c594a3fb7c6fef81a30a5f5 | Logistic Regression | GWSD-audited-v1.json | READY | 3.7453489303588867 | 0.5566332611959498 | — |
| 8eb7cbe78484435db98dd711f82c38d5 | IndicBERT v2 weighted | GWSD-overlap-filtered.json | READY | 252.3315613269806 | 0.6449024415159873 | 0.6431299102940894 |
| 94809ea196524b43a056a26eb7d7fa71 | IndicBERT v2 weighted | GWSD-stance-contrast-v1.json | READY | 239.15206050872803 | 0.6471079799673861 | — |
| 949d08f24f5b47b4a236d60d0f4e780c | mDeBERTa NLI | GWSD-audited-v1.json | FAILED | 9.459230422973633 | — | — |
| 9866be2f0f254b189c385b6e70c898f1 | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 243.41570377349854 | 0.6198396471621054 | — |
| 9f8d35e05be94e0b8f75747c19540565 | Word + character SVM | GWSD-overlap-filtered.json | READY | 6.4892895221710205 | 0.5360346255996654 | 0.5416131748206415 |
| 9f9aaec9021749a0b25dd6b1896949f4 | Linear SVM | GWSD-audited-v1.json | READY | 1.099733829498291 | 0.5399481952235865 | — |
| a40915135c104168bf3d0b6786815387 | Word SVM | GWSD-overlap-filtered.json | READY | 1.130053997039795 | 0.543289079636798 | 0.5495206262712206 |
| aa3a4c9649864a15bd5b0ee1058fcd33 | MuRIL weighted | GWSD-audited-v1.json | READY | 141.95014548301697 | 0.6092080890701675 | — |
| ae96f229c73c46a79303df4a9245a96a | Extra Trees | GWSD-audited-v1.json | READY | 1.5974102020263672 | 0.5036273596111324 | — |
| b06551bfdc2646ed8e325ba3c2fde442 | XLM-R weighted | GWSD-audited-v1.json | READY | 166.3577377796173 | 0.6285393760306723 | — |
| b1e3c540ffd242efbbbee34f10ac7597 | Extra Trees | GWSD-audited-v1.json | READY | 5.900918006896973 | 0.46040884909515106 | — |
| b266b7d0868644f3a182be2cc3f3a162 | Logistic Regression | GWSD-audited-v1.json | READY | 0.9588282108306885 | 0.5243487615323049 | — |
| b8174fb882264a708e26977919c52947 | GWSD tuned stance ensemble | GWSD-audited-v1.json | READY | 10.1477632522583 | 0.6739811946230679 | 0.6386546040042727 |
| c7f10c6c926449e4bea9b5c0c4af7238 | XLM-R weighted | GWSD-audited-v1.json | READY | 155.19689321517944 | 0.6063993022358645 | — |
| cbab5b00fc9840c3875ab9ca27ac29d6 | Multinomial NB | GWSD-audited-v1.json | READY | 2.5921881198883057 | 0.509227915094154 | — |
| d5c4693928e24e7ebe6bbfa11145a34c | Multinomial NB | GWSD-audited-v1.json | READY | 0.7548098564147949 | 0.4976999515042993 | — |
| dab44a70dbc34753919fe1a31c020861 | Extra Trees | GWSD-audited-v1.json | READY | 7.629836082458496 | 0.5143796505202698 | — |
| ea8222270e0c4362b2aff5460da28208 | Complement NB | GWSD-audited-v1.json | READY | 1.0315024852752686 | 0.45925992979970864 | — |
| ebc124c284f24f5da4bd75a2c9fd11f8 | mDeBERTa NLI | GWSD-semeval-research-v1.json | READY | 44805.740854263306 | 0.6346400807149156 | — |
| eecc915000dc40848a614c5b4051c8c6 | Balanced word + character SVM | GWSD-overlap-filtered.json | READY | 6.319814443588257 | 0.5387562556483482 | 0.5384202884947531 |
| f2c74b72994b4001bdb750b8dba75f68 | Linear SVM | GWSD-audited-v1.json | READY | 3.5070207118988037 | 0.5278049998597583 | — |
| f44be30a3bef420d99c7080c87daa502 | Qwen LoRA | GWSD-audited-v1.json | READY | 630.9071319103241 | 0.29698245425861863 | — |
| f741bc24f1bc4648823e21c90a1bda24 | XLM-R weighted | GWSD-audited-v1.json | READY | 148.01396107673645 | 0.6092511478915098 | — |
| fa80e00c45744ec8a3b158580fa14978 | GWSD tuned stance ensemble | GWSD-audited-v1.json | READY | 25.671505212783813 | 0.6781189963658356 | 0.6434771181299926 |
| fdc7372c031643d9956018cb77fbc7b8 | Logistic regression | GWSD-overlap-filtered.json | READY | 2.8098950386047363 | 0.4936098162897901 | 0.48618307426597585 |
| fec6c181a2d24a658446681611873628 | IndicBERT v2 weighted | GWSD-audited-v1.json | READY | 627.6057567596436 | 0.6339300551688619 | — |
| ff343fa0ea084cd3b136abec403ea592 | Logistic Regression | GWSD-audited-v1.json | READY | 1.9074738025665283 | 0.5044351939191939 | — |

Run JSON files in experiments/ contain the recorded configurations and detailed metrics. Blank measurements were unavailable. Detailed ensemble comparisons and per-class results are in research/stance-nli-results.json.