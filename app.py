"""Gradio Space entry point. Build the serving model once per process."""
import os
import subprocess
from pathlib import Path

if os.environ.get("SPACE_ID"):
    import spaces
    import torch

import gradio as gr
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from recommender import Recommender


def load_model():
    subprocess.run(["bash", "scripts/download-data.sh"], check=True)
    data = Path("data/ml-latest-small")
    with threadpool_limits(limits=1):
        return Recommender(pd.read_csv(data / "movies.csv"), pd.read_csv(data / "ratings.csv"))


def score_content(features, profile, seen, device):
    import torch

    matrix = torch.sparse_csr_tensor(
        features.indptr, features.indices, features.data, size=features.shape, device=device
    )
    vector = torch.as_tensor(profile.toarray().T, device=device)
    scores = torch.sparse.mm(matrix, vector).flatten()
    scores[torch.as_tensor(seen, dtype=torch.long, device=device)] = -torch.inf
    count = min(10, scores.numel() - len(seen))
    return torch.argsort(scores, descending=True, stable=True)[:count].tolist()


if os.environ.get("SPACE_ID"):
    @spaces.GPU(duration=30)
    def rank_on_gpu(features, profile, seen):
        return score_content(features, profile, seen, "cuda")


def make_demo(engine):
    def recommend(user_id, model):
        user_id = int(user_id)
        row = engine.users.get_indexer([user_id])[0]
        if os.environ.get("SPACE_ID") and model == "content" and row >= 0 and engine.active[row]:
            rows = rank_on_gpu(engine.features, engine.profiles[row], engine.seen[row].indices)
        else:
            rows = engine.rank(user_id, model)
        return engine.movies.iloc[rows][["movieId", "title", "genres"]]

    user_demo = gr.Interface(
        fn=recommend,
        inputs=[gr.Number(value=1, precision=0, label="MovieLens user ID"),
                gr.Radio(["als", "content"], value="als", label="Ranking model")],
        outputs=gr.Dataframe(headers=["movieId", "title", "genres"], label="Recommended movies"),
        title="Movie recommendations",
        description="Choose a MovieLens user from 1 to 610 to see ten unseen movies. New IDs receive popular titles.",
    )

    movies = engine.movies
    movie_ids = pd.Index(movies.movieId)
    choices = [(f"{movie.movieId} — {movie.title}", movie.movieId)
               for movie in movies.itertuples()]
    vectors = engine.index.reconstruct_n(0, len(movies))
    norms = np.linalg.norm(vectors, axis=1)

    def similar_movies(movie_id):
        row = movie_ids.get_indexer([movie_id])[0]
        if row < 0:
            raise gr.Error("Select a movie from the list.")
        title = movies.iloc[row].title
        if norms[row] == 0:
            return f"{title} — insufficient ratings for ALS similarity", movies.iloc[0:0]
        candidates = np.flatnonzero(norms > 0)
        candidates = candidates[candidates != row]
        scores = (vectors @ vectors[row])[candidates] / (norms[candidates] * norms[row])
        closest = candidates[np.argsort(-scores, kind="stable")[:10]]
        return title, movies.iloc[closest][["movieId", "title", "genres"]]

    movie_demo = gr.Interface(
        fn=similar_movies,
        inputs=gr.Dropdown(choices, value=1, label="Search by movie ID or title"),
        outputs=[gr.Textbox(label="Selected movie"),
                 gr.Dataframe(headers=["movieId", "title", "genres"], label="Similar movies (ALS)")],
    )
    return gr.TabbedInterface([user_demo, movie_demo], ["By user", "By movie"], title="Movie recommendations")


if __name__ == "__main__":
    demo = make_demo(load_model())
    demo.launch(server_name="0.0.0.0")
