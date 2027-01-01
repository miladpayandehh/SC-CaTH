import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn

from scoring import Scores, read, training
from temporal import Encoder, vendor


def load(d, t):
    f = np.load(f"tmp/{d}{t}nodes.npz")
    return f["seq"], torch.from_numpy(f["node"])


def express(m, h, n, ids):
    m.s.h = h
    m.net.node_raw_features = n
    zero = np.zeros(len(ids))
    if m.key == "TGAT":
        return m.net.compute_node_temporal_embeddings(ids + 1, zero, 1, 12)
    return m.net.compute_node_temporal_embeddings(ids + 1, zero, 12, 32)


def run(d):
    st = time.perf_counter()
    ts = list(range(2015, 2021))
    obs = [(read(d, t), load(d, t)) for t in ts]
    sims = []
    for seed in range(10):
        torch.manual_seed(725 + seed)
        rng = np.random.default_rng(928 + seed)
        enc = nn.ModuleList([Encoder(m) for m in ["TGAT", "GraphMixer"]])
        opt = torch.optim.AdamW(enc.parameters(), lr=0.006, weight_decay=0.001)
        for step in range(100):
            (_, i, j, y), (h, n) = obs[int(rng.integers(6))]
            a = rng.integers(len(y), size=384)
            ids, inv = np.unique(np.r_[i[a], j[a]], return_inverse=True)
            opt.zero_grad()
            loss = sum(
                F.binary_cross_entropy_with_logits(
                    m.score(express(m, h, n, ids), inv[:384], inv[384:]),
                    torch.tensor(y[a], dtype=torch.float),
                )
                for m in enc
            )
            loss.backward()
            opt.step()
        sims.append(enc.eval())
        torch.save(enc.state_dict(), f"out/{d}_enc{seed}.pt")
        print(d, "fit", seed, time.perf_counter() - st, flush=True)
    x, _, _, y = training(d)
    tree = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=15,
        learning_rate=0.08,
        early_stopping=False,
        random_state=44,
    ).fit(x, y)
    linear = LogisticRegression(max_iter=1000).fit(np.log1p(x), y)
    texttree = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=15,
        learning_rate=0.08,
        early_stopping=False,
        random_state=44,
    ).fit(x[:, :11], y)
    for t in range(2022, 2026):
        rows = read(d, t)
        ev = Scores(d, t, 100, rows, False)
        x, i, j, _ = rows
        ev.save(
            "trees",
            dict(
                Tree=tree.decision_function(x),
                Logit=linear.decision_function(np.log1p(x)),
                TextTree=texttree.decision_function(x[:, :11]),
            ),
        )
        h, n = load(d, t)
        with torch.no_grad():
            for seed, models in enumerate(sims):
                scores = {}
                for m in models:
                    z = torch.cat(
                        [
                            express(m, h, n, ix)
                            for ix in np.array_split(np.arange(len(n) - 1), 10)
                        ]
                    )
                    scores[m.key] = torch.cat(
                        [
                            m.score(z, i[a], j[a])
                            for a in np.array_split(
                                np.arange(len(i)), 1 + len(i) // 32768
                            )
                        ]
                    ).numpy()
                ev.save("enc" + str(seed), scores)
                print(d, t, seed, time.perf_counter() - st, flush=True)


if __name__ == "__main__":
    vendor()
    for d in sys.argv[1:]:
        run(d)
