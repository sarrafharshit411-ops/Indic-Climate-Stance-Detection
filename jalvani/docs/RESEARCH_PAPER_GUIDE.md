# Team writing guide

The team writes the paper independently. Reserve half a page for motivation and the claim, one page for related work and the research gap, one for data and leakage controls, one for model methods, one and a half for results and error analysis, and one for limitations and references.

- Which errors on Hindi and Bengali remain after multilingual fine-tuning? Explain how the comparison isolates language from source content.
- Include one architecture figure, a split and class distribution table, and a per-language comparison with macro-F1 and micro-F1.
- Trace each reported value to an experiment ID, dataset fingerprint and split. Use the held-out table in research/STANCE_NLI_RESULTS.md for the published upgrade.
- Disclose source-aligned translations, duplicate handling, repeated historical holdout evaluation, validation search, external SemEval training data and any authored training contrasts used by the selected configuration.
- Check every citation against its publisher, verify dataset and model licenses, and distinguish known provenance from unresolved translation or annotation details.
- Verify the six-page limit, including references, against the professor's formatting rules.
