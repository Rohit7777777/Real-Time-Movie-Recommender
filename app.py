"""Gradio Space entry point. Build the serving model once per process."""
import subprocess
from pathlib import Path

import gradio as gr
import pandas as pd
from threadpoolctl import threadpool_limits

from recommender import Recommender


def load_model():
    subprocess.run(["bash", "scripts/download-data.sh"], check=True)
    data = Path("data/ml-latest-small")
    with threadpool_limits(limits=1):
        return Recommender(pd.read_csv(data / "movies.csv"), pd.read_csv(data / "ratings.csv"))


def make_demo(engine):
    def recommend(user_id, model):
        rows = engine.rank(int(user_id), model)
        return engine.movies.iloc[rows][["movieId", "title", "genres"]]

    return gr.Interface(
        fn=recommend,
        inputs=[gr.Number(value=1, precision=0, label="MovieLens user ID"),
                gr.Radio(["als", "content"], value="als", label="Ranking model")],
        outputs=gr.Dataframe(headers=["movieId", "title", "genres"], label="Recommended movies"),
        title="Movie recommendations",
        description="Choose a MovieLens user from 1 to 610 to see ten unseen movies. New IDs receive popular titles.",
    )


if __name__ == "__main__":
    make_demo(load_model()).launch(server_name="0.0.0.0")
