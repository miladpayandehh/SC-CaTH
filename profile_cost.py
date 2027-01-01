"""Time one complete candidate list per call using cached features."""

from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from neural import Career, transform
from scoring import read

METHODS = ("Walk3", "Graph", "Flat", "Equal", "CaTH")


def scores(method, rows, net, ck):
    if method == "Walk3":
        return torch.from_numpy(rows[:, 19])
    z = ((transform(rows) - ck["mu"]) / ck["sd"]).clamp(-6, 6)
    if method == "Flat":
        return net.flat(z).flatten()
    graph = net.rel(torch.cat([z[:, :8], z[:, 11:22]], 1))
    if method == "Graph":
        return graph.flatten()
    profile = net.base(z[:, :11])
    if method == "Equal":
        return ((profile + graph + net.bridge(z)) / 3).flatten()
    return net.mix(z, profile, graph)[0]


@torch.no_grad()
def measure(corpus):
    ck = torch.load(f"out/{corpus}_fit0.pt", weights_only=True)
    net = Career().eval()
    net.load_state_dict(ck["weights"])
    x, anchors, _, _ = read(corpus, 2025)
    starts = np.r_[0, np.flatnonzero(np.diff(anchors)) + 1, len(x)]
    rng = np.random.default_rng(2217)
    for idx, (left, right) in enumerate(zip(starts[:-1], starts[1:])):
        rows = x[left:right]
        for method in METHODS:
            torch.topk(scores(method, rows, net, ck), 10)
        for repeat in range(5):
            for code in rng.permutation(len(METHODS)):
                method = METHODS[code]
                begin = perf_counter_ns()
                torch.topk(scores(method, rows, net, ck), 10)
                elapsed = perf_counter_ns() - begin
                yield corpus, idx, len(rows), method, repeat, elapsed / 1e6


if __name__ == "__main__":
    runs = [row for corpus in ("ACL", "EMNLP", "RFC") for row in measure(corpus)]
    raw = pd.DataFrame(runs, columns=["d", "query", "rows", "method", "repeat", "ms"])
    query = raw.groupby(["d", "method", "query"]).ms.median()
    summary = query.groupby(level=[0, 1]).agg(["size", "median", "mean"])
    summary["p90"] = query.groupby(level=[0, 1]).quantile(0.9)
    summary.to_csv("tables/profile_cost.csv")
