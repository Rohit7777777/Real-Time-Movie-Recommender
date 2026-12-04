"""Measure warm, sequential loopback HTTP latency and check recommendation invariants."""
import json
from http.client import HTTPConnection
from time import perf_counter_ns

import numpy as np
import pandas as pd

ratings = pd.read_csv("data/ml-latest-small/ratings.csv")
seen = ratings.groupby("userId").movieId.apply(set).to_dict()
users = np.random.default_rng(42).permutation(list(seen))
conn = HTTPConnection("127.0.0.1", 8765, timeout=10)
for model in ("als", "content"):
    elapsed = []
    for i, user in enumerate([0, *users[:210]]):
        start = perf_counter_ns()
        conn.request("GET", f"/users/{user}/recommendations?model={model}")
        response = conn.getresponse()
        body = response.read()
        duration = (perf_counter_ns() - start) / 1e6
        assert response.status == 200
        ids = {m["movieId"] for m in json.loads(body)["recommendations"]}
        assert len(ids) == 10 and ids.isdisjoint(seen.get(user, set()))
        if i >= 11:
            elapsed.append(duration)
    print(model, "requests", len(elapsed), "p50/p95 ms", np.percentile(elapsed, [50, 95]))
conn.close()
