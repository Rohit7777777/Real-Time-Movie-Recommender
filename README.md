---
title: Real-Time Movie Recommender
sdk: gradio
sdk_version: 6.9.0
python_version: "3.12"
app_file: app.py
---

# Real-Time Movie Recommendation Engine

**Offline model training · Real-time inference · ALS · FAISS · FastAPI**

A movie recommendation service that returns ten personalized, previously unseen movies for a MovieLens user ID. The project compares collaborative filtering using Alternating Least Squares (ALS) with a content-based TF-IDF baseline, evaluates ranking quality under standard and sparse user histories, and exposes recommendations through a REST API.

Models are trained offline and loaded from local snapshots at server startup. Recommendation requests are processed in real time; new ratings require retraining and restarting the service.

## Performance at a glance

| Metric | Result |
| --- | ---: |
| Dataset ratings | 100,836 |
| Movies in catalog | 9,742 |
| ALS Recall@10 — standard history | 8.50% |
| Relative Recall@10 vs. content baseline | 10× |
| ALS median local HTTP latency | 1.49 ms |
| ALS p95 local HTTP latency | 1.90 ms |

These are reported experimental results on MovieLens latest-small, not production SLA guarantees. See [Evaluation](#evaluation) and [API performance](#api-performance) for testing conditions.

## Contents

- [Features](#features)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Model training and ranking](#model-training-and-ranking)
- [Evaluation](#evaluation)
- [API performance](#api-performance)
- [Testing and verification](#testing-and-verification)
- [Deployment on Replit](#deployment-on-replit)
- [Security considerations](#security-considerations)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License and attribution](#license-and-attribution)

## Features

- Personalized top-10 recommendations using implicit-feedback ALS.
- Exact inner-product retrieval using FAISS `IndexFlatIP`.
- Content-based ranking using movie titles and genres as a comparison baseline.
- Exclusion of previously rated movies from recommendation results.
- Popularity-based fallback for unknown users and users without positive feedback.
- Chronological per-user evaluation with a separate sparse-history experiment.
- FastAPI endpoints with interactive OpenAPI documentation.
- Offline model snapshots and reproducible dataset acquisition through the deployment build.
- HTTP latency benchmarking and recommendation integrity checks.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python 3.12 | Training and serving runtime |
| ALS | Collaborative filtering and latent-factor learning |
| FAISS | Exact vector similarity search |
| TF-IDF | Content-based feature representation |
| FastAPI | REST API and OpenAPI documentation |
| Uvicorn | ASGI application server |
| Joblib | Local model snapshot serialization |
| MovieLens | Public research dataset |
| Replit | Deployment platform |

## System architecture

```mermaid
flowchart TD
    subgraph OFF[Offline training]
        D[MovieLens ratings and movie metadata] --> P[Data preprocessing]
        P --> A[ALS collaborative filtering]
        P --> C[Title and genre TF-IDF]
        P --> F[Popularity statistics]
        A --> S[Local model snapshot]
        C --> S
        F --> S
    end
    subgraph ON[Online inference]
        S --> API[FastAPI startup and model loading]
        U[HTTP request with user ID] --> API
        API --> R{Ranking method or fallback}
        R --> V[ALS and FAISS exact search]
        R --> T[Content similarity]
        R --> B[Popularity ranking]
        V --> X[Exclude previously rated movies]
        T --> X
        B --> X
        X --> O[Top 10 recommendations]
    end
```

The diagram represents the logical architecture. Model training is separated from the HTTP request path to avoid retraining on each request. Each server instance loads its snapshot at startup.

## Repository structure

```text
.
├── api.py                 # FastAPI application
├── train.py               # Offline model training and evaluation
├── benchmark.py           # HTTP latency and result validation
├── requirements.txt       # Python dependencies
├── .replit                # Replit runtime configuration
├── scripts/
│   ├── build.sh           # Deployment build and training
│   └── serve.sh           # Deployment startup
├── data/
│   └── ml-latest-small/   # Downloaded dataset (generated locally)
├── artifacts/            # Trained model snapshots (generated locally)
└── README.md
```

## Dataset

The project uses the September 2018 release of the GroupLens MovieLens latest-small dataset, containing 100,836 ratings, 9,742 movies and 610 users.

The two required CSV files are `movies.csv` (movie identifiers, titles and genres) and `ratings.csv` (user identifiers, movie identifiers, ratings and timestamps).

- Official dataset page: <https://grouplens.org/datasets/movielens/>
- Official archive: <https://files.grouplens.org/datasets/movielens/ml-latest-small.zip>
- The existing deployment workflow uses a commit-pinned mirror and verifies file checksums.

MovieLens latest-small is a research dataset. Preserve its original `README.txt`, observe the dataset's redistribution and commercial-use restrictions, and obtain any required permissions before commercial use. The official download may change in the future; use the release matching the reported experiments for reproduction.

## Quick start

### Prerequisites

Python 3.12, pip, Git, and an internet connection for dependencies and dataset acquisition. Run commands from the repository root.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p data/ml-latest-small
BASE_URL="https://raw.githubusercontent.com/smanihwr/ml-latest-small/ba3cd91761e54faa64483456b619d1a1f4d70971"
for file in movies.csv ratings.csv README.txt; do
  curl -fLsS "$BASE_URL/$file" -o "data/ml-latest-small/$file" || exit 1
done

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python train.py
uvicorn api:app --host 127.0.0.1 --port 8765
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

New-Item -ItemType Directory -Force data/ml-latest-small | Out-Null
$baseUrl = "https://raw.githubusercontent.com/smanihwr/ml-latest-small/ba3cd91761e54faa64483456b619d1a1f4d70971"
foreach ($file in @("movies.csv", "ratings.csv", "README.txt")) {
    Invoke-WebRequest -Uri "$baseUrl/$file" -OutFile "data/ml-latest-small/$file" -ErrorAction Stop
}

$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8765
```

The Windows commands avoid requiring activation of the virtual environment. Native dependency availability may vary by operating system and architecture. The manual download commands pin the source revision but do not independently verify checksums; use the existing checksum-verifying build workflow or verify against trusted expected hashes before training.

Once the server starts, open [interactive API documentation](http://127.0.0.1:8765/docs) or [service health](http://127.0.0.1:8765/health).

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Health and catalog information |
| GET | `/docs` | Interactive Swagger UI |
| GET | `/users/{user_id}/recommendations` | Default ALS recommendations |
| GET | `/users/{user_id}/recommendations?model=content` | Content-based recommendations |

### Example requests

```bash
# Default ALS ranking
curl 'http://127.0.0.1:8765/users/1/recommendations'

# Content-based ranking
curl 'http://127.0.0.1:8765/users/1/recommendations?model=content'

# Health check
curl 'http://127.0.0.1:8765/health'
```

On Windows PowerShell, use `curl.exe` or `Invoke-RestMethod`.

### Response semantics

Each recommended movie includes its MovieLens ID, title and genres. Results contain ten distinct movies, excluding movies previously rated by the requested user. Unknown users and users without positive feedback receive a popularity-based fallback.

Use `/docs` to inspect the exact response schema and execute requests. The commands above return actual JSON from the running service; no static recommendation payload is asserted here because recommendations depend on the trained snapshot.

## Model training and ranking

### Collaborative filtering

Ratings of at least four stars are treated as positive feedback. ALS learns user and item latent representations with 48 factors and confidence 20 for positives.

FAISS `IndexFlatIP` performs exact inner-product retrieval over item vectors. The service retrieves enough candidates to exclude previously rated movies before returning the top ten.

### Content-based baseline

Movie titles and genres are represented using TF-IDF. For each user, the baseline ranks movies by similarity to the sum of the unit-length vectors of movies the user liked.

### Cold-start behavior

Unknown users and users without positive feedback receive popular unseen movies. This fallback is distinct from personalized ranking and does not require a learned user preference vector.

### Model refresh

Run `python train.py` to regenerate the model snapshot after updating the supported input data, then restart the server to load the new snapshot. The service does not perform online learning or automatically ingest ratings.

## Evaluation

### Methodology

For every user, the earliest 80% of ratings (rounded down) are used for training. Ties within a timestamp are resolved by movie ID. Both methods rank the catalog while excluding previously rated training movies.

Recall@10 measures the fraction of held-out positive movies recovered in the top ten. The reported score is the mean of individual user recall values across users with at least one held-out positive movie.

```text
Recall@10(u) = |Top10(u) ∩ HeldOutPositive(u)| / |HeldOutPositive(u)|
```

This chronological per-user split does not impose a global time cutoff: later activity from other users can appear in training.

### Ranking results

| Experiment | Eligible users | ALS Recall@10 | Content Recall@10 | Relative lift |
| --- | ---: | ---: | ---: | ---: |
| Standard history | 592 | 8.50% | 0.85% | 10.00× |
| Five training ratings | 121 | 3.52% | 0.97% | 3.63× |

The relative lift is calculated from the rounded reported scores. Recall@10 is not classification accuracy.

### Sparse-history experiment

MovieLens latest-small selected users with at least 20 ratings. To simulate sparse histories, 20% of users were sampled with seed 42. Their histories were reduced to the first five training ratings, both models were retrained, and the sampled users were evaluated against their original holdouts. All other users retained their training histories.

The standard and sparse experiments cover different populations; their scores should not be interpreted as a paired comparison of the same users. After evaluation, the serving model is fitted on all ratings.

## API performance

| Model | Requests | p50 | p95 |
| --- | ---: | ---: | ---: |
| ALS | 200 | 1.49 ms | 1.90 ms |
| Content-based | 200 | 2.88 ms | 3.68 ms |

The reported benchmark used a single client issuing sequential HTTP requests over one warm loopback connection on a development machine. Warm-up requests were excluded, and results were checked for ten distinct unseen movie IDs. The catalog contained 9,742 movies.

These measurements do not establish concurrent throughput, public-network latency, cold-start latency or production service-level guarantees. CPU, RAM, operating system and exact dependency versions for the reported run were not provided; record these when reproducing the benchmark.

### Reproduce the benchmark

Start the API using the quick-start instructions, then open a second terminal from the repository root.

```bash
# macOS / Linux
.venv/bin/python benchmark.py
```

```powershell
# Windows
.\.venv\Scripts\python.exe benchmark.py
```

## Testing and verification

The supplied benchmark is the documented executable check for recommendation count, distinct IDs, unseen-item filtering and request latency. Additional automated test coverage and CI results are not claimed.

For a manual smoke test, verify that:

- `/health` reports the expected 9,742-movie catalog.
- The default and content-based endpoints return ten distinct movies for a known sample user.
- Returned IDs do not overlap that user's training/serving rating history, as appropriate.
- An unknown user receives the documented popularity fallback.
- The API handles invalid input without leaking stack traces or local paths.

The final two checks are recommended verification steps, not independently confirmed test results.

## Deployment on Replit

1. Import the GitHub repository into Replit using branch `main`. The checked-in `.replit` selects Python 3.12.
2. Click **Run**. The first run downloads the pinned dataset files, verifies checksums, and trains the model. Open `/docs` to exercise the API.
3. Choose **Publish → Autoscale** and review the deployment plan. Configure the build command as `bash scripts/build.sh` and the run command as `bash scripts/serve.sh`.
4. Ensure the build has outbound access to PyPI and `raw.githubusercontent.com`, and that the generated `.venv` and `artifacts` directories are retained in the deployment snapshot.
5. After publishing, open `/health` on the deployment URL and confirm the catalog size. Request `/users/1/recommendations` and verify ten results.

The service listens on port 3000 by default in deployment and honors the `PORT` environment variable. Training occurs during the build; each server instance loads the generated snapshot at startup.

### Live demo

Once deployed, use the public Replit URL with `/docs` for interactive requests or `/health` for service verification. A verified public demo URL has not been supplied.

## Security considerations

The project is a research and portfolio demonstration using public sample data. It should not be assumed to be hardened for production.

- **Trusted artifacts:** Joblib deserialization can execute arbitrary code. Load only locally trained, trusted snapshots; restrict write permissions to the model directory and do not accept model uploads from untrusted users.
- **Dataset integrity:** Use a pinned source and independently trusted checksums. Prefer the original GroupLens source when acquiring data for a new experiment.
- **Secrets:** Keep tokens, credentials, private keys and local environment files outside version control. Use deployment secret storage if credentials are introduced.
- **Input handling:** Validate user IDs and accepted model values; return controlled errors without exposing internal paths, stack traces or configuration details.
- **Public exposure:** Before broader deployment, consider rate limiting, request timeouts, resource limits and monitoring. Add authentication and per-user authorization if real private user data is ever introduced.
- **Dependencies:** Review dependency versions, pin reproducible releases where practical, and scan dependencies for known vulnerabilities.

The input-handling, public-exposure and dependency controls above are hardening recommendations; their implementation has not been verified.

### Recommended Git exclusions

```gitignore
.env
.env.*
!.env.example
*.pem
*.key
secrets/
.venv/
venv/
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
artifacts/
*.joblib
*.pkl
data/ml-latest-small/
*.log
logs/
.vscode/
.idea/
.DS_Store
Thumbs.db
```

These exclusions are for source control, not deployment artifacts. Do not remove files needed at runtime from the build output. If credentials were previously committed, revoke or rotate them and review Git history; `.gitignore` alone does not remove historical secrets.

## Limitations

- Offline training requires a new snapshot and server restart to incorporate updated ratings.
- Popularity fallback does not provide personalized recommendations for unknown users.
- MovieLens latest-small is a relatively small historical dataset; results may not generalize to modern viewing behavior or larger catalogs.
- Per-user temporal splitting can allow later interactions from other users into training.
- The content baseline uses only title and genre metadata.
- Exact FAISS search has not been evaluated here at substantially larger catalog sizes.
- Benchmarks describe sequential local requests, not concurrent or externally hosted traffic.

## Roadmap

The following are proposed improvements, not implemented features:

- [ ] Add hybrid collaborative and content-based ranking.
- [ ] Implement global temporal evaluation and paired sparse-history comparisons.
- [ ] Add Precision@10, NDCG@10, catalog coverage and a popularity-only evaluation baseline.
- [ ] Add automated unit and integration tests with CI.
- [ ] Evaluate concurrent throughput, cold starts and externally hosted latency.
- [ ] Compare exact retrieval against approximate nearest-neighbor indexes at larger scales.
- [ ] Introduce model versioning and automated retraining.
- [ ] Add containerized deployment, operational monitoring and public API resource protection.

## License and attribution

Dataset: [GroupLens Research, University of Minnesota — MovieLens](https://grouplens.org/datasets/movielens/). Refer to the original dataset `README.txt` for attribution, redistribution and usage terms, including restrictions on commercial use.

Source-code licensing is separate from dataset licensing. No source-code license is asserted in this README; consult the repository's `LICENSE` file if present. If no license has been selected, choose one before representing the source as openly licensed for reuse.

## Hugging Face Spaces

Choose Gradio, Blank, and the hardware labeled Free in your account. Upload the project files including the README metadata and scripts directory. Spaces installs the Gradio version from the metadata and the model dependencies from requirements.txt. The app verifies the MovieLens downloads and fits the serving model once at startup on CPU. It uses ephemeral storage. For a local run, install gradio==6.9.0 alongside the project dependencies and run `python app.py`.
