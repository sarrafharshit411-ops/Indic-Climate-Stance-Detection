# जलवाणी · JALVANI AI

JALVANI AI classifies Hindi and Bengali comments by their stance toward the claim that climate change and global warming are a serious concern.

## Start the project

Open a new PowerShell tab and run `jalvani` from any directory. This starts all three local services. Use `jalvani -NoBrowser` to keep the browser closed, or double-click `Launch JALVANI AI.cmd` inside the project.

| Service | Local address |
|---|---|
| Dashboard and evaluation CSV | http://127.0.0.1:8517 |
| Research API and documentation | http://127.0.0.1:8518/docs |
| CPU inference demo | http://127.0.0.1:7860 |

## Folder layout

| Path | Contents |
|---|---|
| `backend/` | Dataset validation, model loading, inference, model selection and APIs |
| `frontend/web/` | React and TypeScript dashboard source |
| `deployment/` | Local service entry points, built web assets and CPU deployment files |
| `scripts/` | Reproducible training, evaluation, examiner and launch commands |
| `data/raw/original/` | Original dataset archives and future raw uploads |
| `datasets/` | Dataset versions used by the existing research jobs |
| `models/` | Inference checkpoints and production model artifacts |
| `experiments/` | Training run records and configuration |
| `research/` | Evaluation outputs, ensemble settings and benchmark results |
| `tests/` | Active automated tests and dashboard smoke tests |
| `docs/` | Setup, data documentation, experiments and evaluation guides |
| `notebooks/` | Reserved for research notebooks |
| `logs/` | Local server, training and diagnostic logs |
| `archive/` | Older scripts, pre-release copies and retired layout |

The root contains the Windows launcher, the public `predict.py` command, Streamlit entry points and the worker scripts called by the research API.

## Prediction and examiner workflow

Use **Live prediction** or **Evaluation CSV** in the dashboard. The CSV input requires `Id,text`. Export writes `Id,label` in the same order to `output_<group_id>.csv`.

```powershell
python predict.py --input input.csv --output output_GROUPID.csv
```

For fresh training on a separate labeled dataset, follow the [examiner workflow](docs/EXAMINER_WORKFLOW.md).

## Results and development

- [Indic dataset and submission](docs/INDIC_DATASET_AND_SUBMISSION.md)
- [Transformer experiments](docs/INDIC_TRANSFORMER_RESULTS.md)
- [Cross-dataset results](docs/CROSS_DATASET_RESULTS.md)
- [Data provenance](DATA_PROVENANCE.md)
- [Project status](PROJECT_STATUS.md)

Install the baseline dependencies with `python -m pip install -r requirements.txt`. For training and transformer inference, install the appropriate PyTorch build and the dependencies in `requirements-ml.txt`. Rebuild the dashboard from `frontend/web/` with `npm ci`, `npm run check` and `npm exec vite -- build --config indic.vite.config.mts`. Run the Python tests with `python -m unittest discover -s tests -v`.
