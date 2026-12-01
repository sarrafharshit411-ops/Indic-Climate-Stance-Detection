# Data provenance

## Primary dataset source

- Provider: 
- Citation or URL: 
- License and access terms: 

## Original dataset

- Release or version: 
- Original filenames: 
- Checksums: 
- Acquisition date: 

## English data

- Source and version: 
- Record identifiers: 

## Hindi translations

- Source records: 
- Translation version: 
- Reviewer: 

## Bengali translations

- Source records: 
- Translation version: 
- Reviewer: 

## Translation method

- Translator or tool and version: 
- Procedure: 
- Quality review: 

## Synthetic data

- Generator and version: 
- Generation procedure: 
- Record identifiers: 

## External datasets

- Source and citation: 
- Version and license: 
- Usage: 

## Pretrained models

- Model identifier: 
- Revision and license: 
- Usage: 

## Data augmentation

- Method and parameters: 
- Parent record identifiers: 
- Split restrictions: 

## Label methodology

- Target claim: 
- Class definitions: 
- Annotation and adjudication procedure: 

## Confirmed data provenance for current experiments

See [dataset documentation](docs/DATASET_DOCUMENTATION.md) for archive structure, majority voting and split differences. The source archive digest is recorded in data/DATASET_AUDIT.json. The portable CPU models use supplied source texts and translations only. The existing Bengali ensemble includes an mDeBERTa natural-language inference checkpoint trained with 395 external English SemEval climate training examples. Historical research also includes 72 training rows beyond the conflict-filtered dataset in the stance-contrast version. The locally authored examples are recorded in research/authored-stance-contrasts.tsv. Translation provider, original download URL, collection license and human review coverage remain unverified. Consult research/STANCE_NLI_RESULTS.md and research/STANCE_UPGRADE_RESULTS.md for experiment-specific disclosures.

## Verified Indic dataset

The supplied archive identifies 700 human-labelled and 2,000 AI-generated training rows. Validation and internal test each contain 150 rows identified as human-labelled. The archive includes translation and stance correction logs, duplicate review, and alternative training mixes. These files were treated as evidence about the supplied data. The archive was preserved. See docs/INDIC_DATASET_AND_SUBMISSION.md.
