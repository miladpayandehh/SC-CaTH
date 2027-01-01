from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from neural import Career, transform
from professional import events, risk
from scoring import Scores, read


def cold(E, d, t):
    hist, c, p, V, q = risk(E, t)
    future = defaultdict(set)
    set0 = set(c)
    vs = set(V)
    for y, e, _ in E:
        if y == t:
            for u in set(e) - set0:
                future[u].update(set(e) & vs)
    future = {k: v for k, v in future.items() if v}
    L = len(V)
    tie = np.random.default_rng(t).random(L)
    scores = np.array([sum(z >= t - 2 for z in c[v]) for v in V])
    ranks = dict(zip(np.array(V)[np.lexsort((tie, -scores))], range(1, L + 1)))
    disc = 1 / np.log2(np.arange(2, 12))
    rows = []
    for u, choices in sorted(future.items()):
        ys = [ranks[j] for j in choices]
        den = disc[: len(ys)].sum()
        n = sum(disc[i - 1] for i in ys if i <= 10) / den
        rows.append(
            [
                d,
                t,
                u,
                L,
                len(choices),
                n,
                disc.sum() * len(choices) / L / den,
                ",".join(map(str, sorted(ys))),
            ]
        )
    return rows


def extra(d):
    E = events(d)
    rows = []
    model = Career()
    ck = torch.load("out/" + d + "_fit0.pt", weights_only=True)
    model.load_state_dict(ck["weights"])
    model.eval()
    for t in range(2022, 2026):
        rows += cold(E, d, t)
        h, c, p, V, q = risk(E, t)
        f = f"out/{d}_{t}_100"
        k = np.load(f + "_keys.npz")
        offset = np.r_[0, k["count"].cumsum()]
        l = np.r_[0, k["size"].cumsum()]
        assert sorted(
            np.random.default_rng(3000 + t).choice(sorted(q), min(len(q), 200), False)
        ) == list(k["u"])
        ix = k["candidates"]
        truth = k["target"]
        for z, u in enumerate(k["u"]):
            assert list(ix[offset[z] : offset[z + 1]]) == sorted(set(V) - p[u])
            assert list(truth[l[z] : l[z + 1]]) == q[u]
        x, i, j, y = read(d, t)
        assert np.array_equal(j, ix)
        scores = []
        with torch.no_grad():
            for start in range(0, len(y), 32768):
                a = transform(x[start : start + 32768])
                a = ((a - ck["mu"]) / ck["sd"]).clamp(-6, 6)
                z, g = model(a)
                scores.append(
                    np.column_stack(
                        [z[m].numpy() for m in ["CaTH", "Graph", "Profile", "Flat"]]
                    )
                )
        s = np.vstack(scores)
        for mode in ["All", "Active", "Hard", "Matched"]:
            code = i.astype("int64") * 100 + np.floor(np.log2(1 + x[:, 4])).astype(int)
            use = {
                "All": np.ones(len(y), bool),
                "Active": x[:, 5] > 0,
                "Hard": (x[:, 5] > 0) & (x[:, 15] > 0),
                "Matched": np.isin(code, code[y]),
            }[mode]
            use &= np.isin(i, i[y & use])
            part = [g[use] for g in [x, i, j, y]]
            ev = Scores(d, t, mode, part)
            ev.tie = np.random.default_rng(880 + t).random(len(y))[use]
            ev.save(
                "diagnostic",
                dict(
                    CaTH=s[use, 0],
                    Graph=s[use, 1],
                    Profile=s[use, 2],
                    Flat=s[use, 3],
                    RA=x[use, 16],
                    Walk3=x[use, 19],
                    Decay=x[use, 9],
                ),
            )
            if mode == "All":
                z = np.load(ev.file + "_diagnostic.npz")
                r = np.load(f + "_net0.npz")
                assert np.array_equal(z["r"][0], r["r"][0]) and np.array_equal(
                    z["top"][0], r["top"][0]
                )
        print(d, t, len(k["u"]), flush=True)
    return rows


if __name__ == "__main__":
    r = sum([extra(d) for d in ["RFC", "ACL", "EMNLP"]], [])
    pd.DataFrame(
        r, columns="data year anchor pool targets Recent Expected ranks".split()
    ).to_csv("out/entry.csv", index=False)
