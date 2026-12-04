"""Train and query the two movie rankers."""
import faiss
import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


class Recommender:
    def __init__(self, movies, ratings):
        self.movies = movies.reset_index(drop=True)
        self.users = pd.Index(sorted(ratings.userId.unique()))
        items = pd.Index(self.movies.movieId).get_indexer(ratings.movieId)
        users = self.users.get_indexer(ratings.userId)
        shape = (len(self.users), len(movies))
        self.seen = csr_matrix((np.ones(len(items), bool), (users, items)), shape)
        liked = ratings.rating.to_numpy() >= 4
        positives = csr_matrix((np.ones(liked.sum(), np.float32),
                                (users[liked], items[liked])), shape)
        als = AlternatingLeastSquares(factors=48, iterations=20, regularization=0.1,
                                      alpha=20, random_state=42, num_threads=1)
        als.fit(positives, show_progress=False)
        self.factors = als.user_factors
        self.index = faiss.IndexFlatIP(self.factors.shape[1])
        self.index.add(als.item_factors)
        text = movies.title.str.replace(r'\s*\(\d{4}\)$', '', regex=True) + ' ' + movies.genres
        self.features = TfidfVectorizer(dtype=np.float32).fit_transform(text)
        self.profiles = positives @ self.features
        counts = np.asarray(positives.sum(axis=0)).ravel()
        self.popular = np.argsort(-counts, kind="stable")
        self.active = positives.getnnz(axis=1) > 0

    def rank(self, user_id, model="als"):
        row = self.users.get_indexer([user_id])[0]
        seen = set(self.seen[row].indices) if row >= 0 else set()
        if row < 0 or not self.active[row]:
            order = self.popular
        elif model == "als":
            size = min(10 + len(seen), len(self.movies))
            _, indices = self.index.search(self.factors[row:row + 1], size)
            order = indices[0]
        else:
            scores = (self.features @ self.profiles[row].T).toarray().ravel()
            order = np.argsort(-scores, kind="stable")
        result = []
        for item in order:
            if item not in seen:
                result.append(item)
                if len(result) == 10:
                    break
        return result
