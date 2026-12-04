import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from recommender import Recommender


def evaluate(movies, train, test):
    model = Recommender(movies, train)
    scores = []
    for user, group in test[test.rating >= 4].groupby("userId"):
        target = set(group.movieId)
        row = {"ratings": model.seen[model.users.get_loc(user)].nnz}
        for method in ("als", "content"):
            predicted = model.movies.iloc[model.rank(user, method)].movieId
            row[method] = len(target.intersection(predicted)) / len(target)
        scores.append(row)
    frame = pd.DataFrame(scores)
    return {"users": len(frame), **frame[["als", "content"]].mean().to_dict()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml-latest-small"))
    args = parser.parse_args()
    movies = pd.read_csv(args.data / "movies.csv")
    ratings = pd.read_csv(args.data / "ratings.csv").sort_values(["userId", "timestamp", "movieId"])
    groups = ratings.groupby("userId")
    holdout = groups.cumcount() >= np.floor(groups.userId.transform("size") * 0.8)
    train, test = ratings[~holdout], ratings[holdout]
    cohort = np.random.default_rng(42).choice(train.userId.unique(), size=max(1, train.userId.nunique() // 5), replace=False)
    sparse = train.userId.isin(cohort)
    reduced = train[~sparse | (train.groupby("userId").cumcount() < 5)]
    print(json.dumps({"all": evaluate(movies, train, test),
                      "five_ratings": evaluate(movies, reduced, test[test.userId.isin(cohort)])}, indent=2))
    output = Path("artifacts")
    output.mkdir(exist_ok=True)
    temp = output / "model.tmp"
    joblib.dump(Recommender(movies, ratings), temp)
    temp.replace(output / "model.joblib")


if __name__ == "__main__":
    main()
