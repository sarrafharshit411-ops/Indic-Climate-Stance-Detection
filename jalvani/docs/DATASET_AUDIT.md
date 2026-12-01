# Original multilingual dataset audit

All 2300 source rows have distinct GUIDs. Hindi and Bengali files match the combined files by ID, source text, translation and label in every split.

| Field | Unique normalized texts | Cross-split exact pairs | Other near-match pairs | Encoding flags |
|---|---:|---:|---:|---:|
| sentence | 2047 | 2042 | 2 | 67 |
| text_hindi | 2041 | 2050 | 1 | 0 |
| text_bengali | 2041 | 2048 | 5 | 0 |

Normalization uses case folding and whitespace. Near matches use character 3–5 gram TF-IDF cosine similarity of at least 0.90. Flags identify candidate pairs for review. Semantic equivalence and translation fidelity require human review. Encoding flags count rows with C1 controls or replacement characters.

The machine-readable report contains pairs, length percentiles, split and class counts, missing fields, alignment checks and historical cleaning evidence. The original archives remain intact.
