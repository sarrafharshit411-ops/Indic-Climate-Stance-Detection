# GWSD dataset documentation

The supplied multilingual archive contains 2,300 aligned English source records, each with one Hindi and one Bengali rendering. GUID identifies the source. Multilingual train, validation and test contain 1,840, 230 and 230 source records. The three language columns share one stance label. Counts by source are 939 agrees, 430 disagrees and 931 neutral.

The target claim is “Climate change and global warming is a serious concern.” Agreement supports this claim, disagreement rejects or minimizes it, and neutral indicates no clear stance. The manifest documents majority voting over eight workers and alphabetical tie breaking. The English annotation archive uses a different split and label resolution. The archives agree on all 2,300 IDs but differ on 83 labels. 164 English test IDs occur in multilingual training.

The research dataset uses the historical filtered project versions. The audited version contains 4,857 training rows, 615 validation rows and 597 test rows across three languages. The portable baselines use the original multilingual validation split and exclude training sources matching either archive’s validation or test IDs or normalized text. Compare models within each protocol.

The supplied files do not establish the translation provider, human review coverage, original collection license or a verified original download URL. Refer to the local provenance record and machine-readable audit for known transformations. Exact and lexical near-match checks cannot certify semantic translation fidelity.

## Published upstream reference

Luo, Card and Jurafsky released the English GWSD corpus and described crowdsourced stance judgments on sentences from global-warming media coverage. The authors' repository provides GWSD.tsv and documents the eight worker columns. The supplied archives are local derivatives with their own splitting and label rules. Their relationship to the upstream release has been identified from dataset name and schema. The translation producer and transformation history remain unverified. [Paper](https://aclanthology.org/2020.findings-emnlp.296/) · [Upstream dataset repository](https://github.com/yiweiluo/GWStance)
