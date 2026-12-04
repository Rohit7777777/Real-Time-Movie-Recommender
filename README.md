---
title: Real-Time Movie Recommender
sdk: docker
app_port: 7860
base_path: /docs
---

# Real-time movie recommender

Train on GroupLens MovieLens latest-small (September 2018) and request ten unseen movies by user ID. Training runs offline. FastAPI loads a local model snapshot at startup and ranks movies per request. Retrain and restart to incorporate new ratings.

## Run with Python 3.12

From the repository root, install dependencies and download the data. The commands use a pinned mirror of the GroupLens files. See the included dataset README for attribution and usage terms.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/ml-latest-small
for file in movies.csv ratings.csv README.txt; do
  curl -fLsS "https://raw.githubusercontent.com/smanihwr/ml-latest-small/ba3cd91761e54faa64483456b619d1a1f4d70971/$file" -o "data/ml-latest-small/$file" || exit 1
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python train.py
uvicorn api:app --port 8765
```

In a second terminal, request recommendations or benchmark the running server.

```sh
curl 'http://127.0.0.1:8765/users/1/recommendations'
.venv/bin/python benchmark.py
```

Use the optional query parameter `model=content` for the baseline. Each result includes the MovieLens ID, title, and genres. For unknown users or users without positive feedback, both methods return popular unseen movies. Only load locally trained, trusted joblib snapshots.

## Ranking experiment

Ratings of at least four stars count as positive. ALS uses 48 factors and confidence 20 for positives. FAISS IndexFlatIP searches item vectors by exact inner product, retrieving enough candidates to remove everything the user rated. The baseline ranks by similarity to the sum of the liked movies' unit-length title and genre TF-IDF vectors.

For each user, the earliest 80% of ratings (rounded down) train the models. Ties within a timestamp use movie ID. Both methods rank the catalog with previously rated movies excluded. Recall@10 is the fraction of held-out positive movies recovered, averaged equally over users with at least one held-out positive. This per-user split permits later activity from other users in training.

| Evaluation on 100,836 ratings | Eligible users | ALS Recall@10 | Content Recall@10 |
| --- | ---: | ---: | ---: |
| Standard history | 592 | 8.50% | 0.85% |
| Five training ratings | 121 | 3.52% | 0.97% |

MovieLens selected users with at least 20 ratings. To simulate sparse histories, we sampled 20% of users with seed 42, kept their first five training ratings, retrained both models, and evaluated those users on their original holdouts. The other users retained their training histories. The two rows cover different populations. After evaluation the serving model is fitted on all ratings.

## API latency

On the development machine, 200 sequential requests per model over one warm loopback HTTP connection yielded ALS p50/p95 of 1.49/1.90 ms and content p50/p95 of 2.88/3.68 ms. The benchmark discards warm-up requests and checks for ten distinct unseen IDs. These figures describe a single client and a catalog of 9,742 movies. Concurrent traffic and external network latency require separate measurements.

## Publish on Replit

1. Import the GitHub repository into Replit using branch `main`. The checked-in `.replit` selects Python 3.12.
2. Click **Run**. The first run downloads the pinned MovieLens files, verifies their checksums, and trains the model. Open `/docs` to try the API.
3. Choose **Publish → Autoscale** and review the plan. The build command is `bash scripts/build.sh` and the run command is `bash scripts/serve.sh`. The build needs outbound access to PyPI and raw.githubusercontent.com. Keep the generated `.venv` and `artifacts` directories in the deployment snapshot.
4. After publishing, open `/health` on the public URL and confirm 9,742 movies. Open `/users/1/recommendations` and check for ten results.

The service listens on port 3000 by default and honors the PORT environment variable. Model training happens during the deployment build. Each new server instance loads the resulting snapshot at startup. The sample data is subject to GroupLens MovieLens terms, including a permission requirement for commercial use.
