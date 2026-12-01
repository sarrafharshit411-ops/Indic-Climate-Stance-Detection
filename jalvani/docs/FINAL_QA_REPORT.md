# Final QA report · 1 December 2026

## Verified locally

| Check | Evidence |
|---|---|
| Original multilingual archive | 2,300 GUIDs and three aligned text fields. The reproducible machine-readable audit catalogs normalized exact overlaps, lexical near matches, encoding flags and length distributions. |
| Research dashboard | HTTP and Streamlit health returned 200. Streamlit AppTest verified the evaluation page and configured group ID. |
| Research model API | Health, Swagger and best-model endpoints returned 200. The research CSV endpoint classified English, Hindi and Bengali rows with the selected ensemble and preserved 001, 002 and 003 in order. |
| CLI | The research checkpoint generated a validated Id,label export for all three languages. |
| Portable inference API | Health and Swagger returned 200. Real single, batch and CSV inference passed. Median warm single prediction was 3.09 ms over 30 requests on localhost, including HTTP overhead. |
| React interface | Vite build and TypeScript check passed. Edge browser tests at 390 and 1280 pixels verified the performance page, prediction and download of output_001.csv with preserved IDs. |
| Automated CSV tests | Verified class mapping, UTF-8 with BOM, Unicode IDs, quotes, embedded newlines, leading zeros, missing fields, duplicate IDs and malformed CSV rejection. |
| Dataset originals | The two archives were read in place. |

## Release status

Ready with limitations for local demonstration. The research ensemble achieved 67.81% validation macro-F1 and 64.35% historical test macro-F1. English met both 70% targets on that test. Hindi and Bengali fell below both targets. The historical holdout had been evaluated before this session. The project still needs a fresh source-disjoint evaluation for an independent estimate.

The compact CPU deployment model was fitted and validated locally. It achieved 55.11% validation macro-F1. The Render definition and Dockerfile are prepared. The Docker image build and hosted smoke tests are pending. This machine had no Docker executable, no linked Git remote and no configured Render credentials available to this session.

The actual professor input file and group ID are pending. The output labels default to the assignment example. The research UI and CLI also support the original lowercase spelling. The general-purpose CSV or TSV screen with arbitrary column mapping was not completed. The more extensive research controls remain in the Streamlit application.
