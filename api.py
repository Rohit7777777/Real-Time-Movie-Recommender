from contextlib import asynccontextmanager
from typing import Literal

import joblib
from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app):
    app.state.model = joblib.load("artifacts/model.joblib")
    yield


app = FastAPI(title="MovieLens recommendations", lifespan=lifespan)


@app.get("/users/{user_id}/recommendations")
def recommendations(user_id: int, model: Literal["als", "content"] = "als"):
    engine = app.state.model
    ids = engine.rank(user_id, model)
    return {"userId": user_id, "recommendations": engine.movies.iloc[ids][
        ["movieId", "title", "genres"]].to_dict("records")}


@app.get("/")
def service_info():
    return {"docs": "/docs", "example": "/users/1/recommendations"}


@app.get("/health")
def health():
    return {"status": "ready", "movies": len(app.state.model.movies)}
