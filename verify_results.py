import itertools as it

import numpy as np
import pandas as pd

from analyse import D, bound, disc, ideal


def check():
    count = 0
    for n in range(2, 7):
        U = list(range(10))
        ids = np.arange(10)
        mask = np.array([[(j >> i) & 1 for i in ids] for j in range(1, 1024)])
        for perm in it.permutations(range(n)):
            V = list(perm) + list(range(n, 10))
            diff = disc[np.argsort(V)] - disc
            assert abs(max(mask @ diff / ideal[mask.sum(1) - 1]) - bound(U, V)) < 1e-12
            count += 1
    print(count, "permutations tested with 1023 binary target sets each")
    for a, b in [("123 145 246 356", (1, 0)), ("124 135 236 456", (0, 1))]:
        e = a.split()
        assert sorted("".join(k) for s in e for k in it.combinations(s, 2)) == [
            "12",
            "13",
            "14",
            "15",
            "23",
            "24",
            "26",
            "35",
            "36",
            "45",
            "46",
            "56",
        ]
        assert (
            tuple(sum((set("23") <= set(k)) and u in k for k in e) for u in "16") == b
        )
    print("Byline counterexample verified")
    x = pd.read_csv("tables/metrics.csv")
    a = pd.read_csv("out/queries.csv.gz", low_memory=False)
    print(len(a), "query, model, fit records")
    b = a[(a.f == "100") & a.d.isin(D)]
    for (d, m), q in b.groupby(["d", "m"]):
        z = x[(x.d == d) & (x.m == m)]
        assert len(z[z["set"] == "All"]) == 1
        all_ = z[z["set"] == "All"].iloc[0]
        groups = z[z["set"].isin(["One", "Few", "Many"])]
        assert (
            all_.Q == groups.Q.sum()
            and abs(np.average(groups["query"], weights=groups.Q) - all_["query"])
            < 1e-12
        )
        assert abs(q.groupby("u").N.mean().mean() - all_.N) < 1e-12
    print("Three corpora times 25 methods, anchor and pooled query means reconciled")
    for d in D:
        df = b[(b.d == d) & (b.m == "CaTH") & (b.s == 0)]
        print(
            d,
            int(df.candidates.sum()),
            int(df.positives.sum()),
            len(df),
            df.u.nunique(),
        )
    print("PASS")


if __name__ == "__main__":
    check()
