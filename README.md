# Vial defect classification – MLOps pipeline

Group project for ITU BDS MLOps (Data Science in Production), 2026.

A CNN classifies images of glass vials from a production line as clean or
defective. The original monolithic notebooks (`notebooks/01_training.ipynb`
and `notebooks/02_deployment.ipynb`) are split into a modular Python project,
with a Dagger workflow (Go) run by GitHub Actions that tests, trains and
validates the model, and on `main` builds the serving image and deploys it to
Azure Container Apps.

The original task description is in the course repository:
[lasselundstenjensen/itu-sdse-project](https://github.com/lasselundstenjensen/itu-sdse-project).

## Group members

- Erik Aymerich
- Benjamin
- Youssef

## Project structure

```text
.
├── .github/workflows/     # GitHub Actions workflow that runs the Dagger functions
├── dagger/                # Dagger module (Go): test, train, validate, build, publish, deploy
├── data/                  # metadata csvs tracked with DVC; images are downloaded, not in git
│   ├── images/
│   └── test/
├── docker/                # Dockerfiles
├── docs/                  # architecture diagrams and dataset description
├── infra/azure/           # Azure Container Apps spec
├── notebooks/             # original notebooks from the course
├── src/
│   ├── common/            # code shared by training and deployment (MLflow setup)
│   ├── training/          # training pipeline
│   ├── deployment/        # model selection, promotion and export
│   ├── serving/           # inference service (/health, /invocations, /drift)
│   └── validation/        # checks that an exported model works
├── tests/
└── requirements.txt
```

## Pipeline

`.github/workflows/pipeline.yml` runs on every pull request and on every push
to `main`. Each job calls one function of the Dagger module in `dagger/`:

| Job | Dagger function | What it does | Runs on |
| --- | --- | --- | --- |
| `python-version` | `python-version` | prints the Python version of the pipeline image | PRs and `main` |
| `test` | `test` | installs `requirements.txt` and runs pytest | PRs and `main` |
| `train` | `train` | pulls the data, trains, promotes and exports the model, and uploads `models/model` as the `model` artifact | PRs and `main` |
| `validate` | `validate` | downloads the `model` artifact and checks that it classifies the test images | PRs and `main` |
| `publish` | `publish` | builds `docker/Dockerfile.model-serve` with the model and pushes `ghcr.io/<owner>/model-serve:<commit SHA>` | `main` only |
| `deploy` | `deploy` | runs that image on Azure Container Apps using `infra/azure/app.yaml` | `main` only |

`python-version`, `test`, `train` and `validate` must pass before a pull
request can be merged.

The same functions run locally with the [Dagger CLI](https://docs.dagger.io/install) (v0.21.12):

```bash
dagger functions                                   # list the functions
dagger call test
dagger call train export --path models/model
dagger call validate --model models/model
dagger call build --model models/model as-service --use-entrypoint up --ports 5001:5001
```

## Training

All commands are run from the project root.

### Setup

Requires Python 3.13.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Get the data

The metadata CSVs are tracked with DVC; the images listed in them are then
downloaded from the course object store (public, no credentials needed).

```bash
.venv/bin/dvc pull
.venv/bin/python -m src.training.data
```

### Train the model

```bash
.venv/bin/python -m src.training.run
```

This runs the whole training job in one MLflow run (about 20 seconds on a
laptop CPU): stratified 70/15/15 split, training with early stopping,
threshold tuning on the validation set, test-set evaluation and the drift
baseline. It produces:

- `artifacts/`: the model checkpoint (`vial_cnn_model.pth`),
  `model_results.json`, `drift_baseline_stats.json`, `class_names.json` and
  `image_statistics.json`
- `mlflow-state/`: the MLflow runs (SQLite) and the model artifact
  `model_pyfunc`, registered as `cnn_model` in Staging with the alias `best`

Both folders are generated output and are not committed.

| Module | What it does |
| --- | --- |
| `src/training/config.py` | paths and hyperparameters |
| `src/training/data.py` | downloads the images and loads `(image_path, label)` pairs |
| `src/training/preprocessing.py` | transforms, dataset, split, dataloaders, image statistics |
| `src/training/model.py` | the `SimpleCNN` model |
| `src/training/train.py` | training loop and threshold tuning |
| `src/training/evaluate.py` | test-set metrics |
| `src/training/drift_baseline.py` | statistics the serving drift check compares against |
| `src/training/wrapper.py` | `SimpleLoggingWrapper`, the MLflow model that is served |
| `src/training/run.py` | runs all of the above in order |

### Tests

```bash
.venv/bin/python -m pytest tests/training
```

## Validation

Checks that the exported model in `models/model` works: it is loaded the way
the serving container loads it and sent the 10 held-out test images in
`data/test` (downloaded if missing). It fails unless the model returns one
valid prediction and confidence per image. Accuracy is logged, not checked.

```bash
.venv/bin/python -m src.validation.validate
```

In CI the `validate` job runs this on the `model` artifact uploaded by the
`train` job.

## Serving

All commands are run from the project root. Serving needs an exported model
in `models/model`: run the training pipeline and then the deployment step
(`python -m src.deployment.run`), which writes the model there together with
`version.json` and `drift_baseline_stats.json`.

### Run locally

```bash
.venv/bin/pip install -r requirements-serving.txt
.venv/bin/python -m src.serving.main
```

This starts the API on port 5001. It runs the MLflow scoring server for the
model as a subprocess on port 5002, which is only reachable from inside the
app. Loading the model takes a few seconds; until then `/health` answers
`503 {"status": "loading"}`.

### Run with Docker

```bash
docker build -f docker/Dockerfile.model-serve -t model-serve .
docker run -p 5001:5001 model-serve
```

The image uses CPU-only PyTorch and contains `src/` and `models/model`. This
is the image that runs on Azure (`infra/azure/app.yaml`).

### Endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status": "ok"}` once the model is loaded, otherwise 503 |
| `GET /version` | version and training time of the served model |
| `POST /invocations` | prediction for one image |
| `POST /infer` | same as `/invocations` |
| `GET /drift?days=7` | drift checks over the requests of the last `days` days |

`/invocations` takes the raw image file as the request body. The JSON format
of the original notebook, `{"instances": ["<base64 image>"]}` with
`Content-Type: application/json`, still works too.

```bash
curl -X POST --data-binary @data/test/<image>.jpg \
  -H "Content-Type: image/jpeg" http://localhost:5001/invocations
```

```json
{"predictions": {"predictions": [1], "confidences": [0.9312], "raw_outputs": [0.9312], "num_samples": 1}}
```

A prediction of `1` means defective, `0` means clean. Input that is not a
readable image gets a `400`.

The model logs every request to `artifacts/inference_log.json`, and `/drift`
compares those requests with the baseline from training (two-sample KS tests
on the confidences and the predicted classes). The log lives inside the
container, so it starts empty after every deploy.

| Module | What it does |
| --- | --- |
| `src/serving/app.py` | the FastAPI app and its endpoints |
| `src/serving/scoring_server.py` | starts, checks and stops the MLflow scoring server |
| `src/serving/drift.py` | drift detection over the inference log |
| `src/serving/main.py` | starts the app with uvicorn on port 5001 |

### Tests

```bash
.venv/bin/python -m pytest tests/serving
```

`tests/serving/test_sample_image.py` sends an image to the real model and is
skipped when there is no exported model in `models/model`.

## Deployment

On every push to `main`, the `deploy` job runs the image built from that
commit on Azure Container Apps (resource group `rg-mlops-itu`, environment
`cae-mlops-itu`, Norway East). The app spec is `infra/azure/app.yaml`; the
`deploy` function fills in its placeholders and creates the app on the first
deploy and updates it after that.

The job logs in to Azure without a stored password: GitHub issues an OIDC token
for the run, and a federated credential on the service principal trusts tokens
for pushes to `main` only. The service principal can only change the
`rg-mlops-itu` resource group. The repository secrets `AZURE_CLIENT_ID`,
`AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID` say which service principal and
subscription to use.

The `model-serve` package on ghcr.io is public, so Azure can pull the image
without credentials.

Public URL:

```text
https://mlops-itu-ea-sports.orangebush-3d23e273.norwayeast.azurecontainerapps.io
```

To check the filled-in spec without deploying:

```bash
AZURE_SUBSCRIPTION_ID=<subscription id> dagger call deploy \
  --owner <github owner> --tag <image tag> \
  --subscription-id env:AZURE_SUBSCRIPTION_ID --dry-run
```
