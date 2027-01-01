import numpy as np
import pandas as pd

D = ["ACL", "EMNLP", "RFC"]
disc = 1 / np.log2(np.arange(2, 12))
ideal = disc.cumsum()


def bound(a, b):
    old = dict(zip(a, disc))
    diff = sorted([w - old.get(v, 0) for w, v in zip(disc, b)], reverse=True)
    return max(0, np.max(np.cumsum(diff) / ideal))


def load(d, t, f):
    pre = "out/" + d + "_" + str(t) + "_" + str(f) + "_"
    k = np.load(pre + "keys.npz")
    n = k["size"]
    l = n.cumsum() - n
    u = k["u"]
    g = np.repeat(np.arange(len(n)), n)
    idx = k["target"]
    out = []
    gates = []
    caps = []
    syn = "_" in d
    if isinstance(f, str):
        files = ["diagnostic"]
    elif syn:
        files = ["rules", "net0"]
    elif f == 100:
        files = ["rules", "trees"] + [
            s + str(i) for i in range(10) for s in ["net", "enc", "common"]
        ]
    else:
        files = ["net0"]
    for file in files:
        z = np.load(pre + file + ".npz")
        seed = int(file[-1]) if file[-1].isdigit() else 0
        a = {}
        for m, r, top in zip(z["methods"], z["r"], z["top"]):
            assert (r > 0).all() and (r <= k["count"][g]).all()
            assert len(np.unique(g * 100000 + r)) == len(g)
            hit = r <= 10
            assert np.array_equal(top[g[hit], r[hit] - 1], idx[hit])
            assert np.all(
                np.add.reduceat(hit.astype(int), l)
                == np.array(
                    [np.isin(row, idx[q : q + b]).sum() for row, q, b in zip(top, l, n)]
                )
            )
            N = (
                np.add.reduceat(np.where(hit, 1 / np.log2(1.0 + r), 0), l)
                / ideal[np.minimum(n, 10) - 1]
            )
            a[m] = N
            out.append(
                pd.DataFrame(
                    dict(
                        d=d,
                        t=t,
                        f=f,
                        m=m,
                        s=seed,
                        u=u,
                        docs=k["docs"],
                        deg=k["degree"],
                        positives=n,
                        candidates=k["count"],
                        N=N,
                        RR=1 / np.minimum.reduceat(r, l),
                        R5=np.add.reduceat((r <= 5) * 1, l) / n,
                        R10=np.add.reduceat(hit * 1, l) / n,
                        R20=np.add.reduceat((r <= 20) * 1, l) / n,
                    )
                )
            )
        if file.startswith("net") and not syn:
            gate = np.load(pre + "gate" + str(seed) + ".npy")
            assert np.allclose(gate.sum(1), 1)
            gates.append(
                pd.DataFrame(
                    dict(
                        d=d,
                        t=t,
                        f=f,
                        s=seed,
                        u=u,
                        docs=k["docs"],
                        profile=gate[:, 0],
                        graph=gate[:, 1],
                        joint=gate[:, 2],
                    )
                )
            )
            if f == 100:
                A = z["top"][list(z["methods"]).index("Graph")]
                B = z["top"][0]
                b = np.array([max(bound(i, j), bound(j, i)) for i, j in zip(A, B)])
                delta = a["CaTH"] - a["Graph"]
                assert (abs(delta) <= b + 1e-10).all()
                for rho in (0, 0.025, 0.05, 0.1, 0.2, 0.4, 1):
                    caps.append(
                        pd.DataFrame(
                            dict(
                                d=d,
                                t=t,
                                s=seed,
                                u=u,
                                rho=rho,
                                changed=(b > 0) & (b <= rho),
                                fallback=b > rho,
                                delta=delta * (b <= rho),
                                absolute=abs(delta) * (b <= rho),
                                bound=b,
                            )
                        )
                    )
    return out, gates, caps


def avg(df, keys, cols):
    return (
        df.groupby(keys + ["u"])[cols]
        .mean()
        .groupby(level=list(range(len(keys))))
        .mean()
        .reset_index()
    )


def contrast(p, control):
    x = p[p.m == "CaTH"].groupby(["u", "s"]).N.mean().unstack()
    z = p[p.m == control].groupby(["u", "s"]).N.mean().unstack()
    assert x.index.equals(z.index)
    v = x.values - z.values
    v = v if v.shape[1] > 1 else v.reshape(len(v), 1)
    rng = np.random.default_rng(7701)
    n, b = v.shape
    obs = v.mean()
    a = []
    r = []
    for j in range(50):
        cnt = rng.multinomial(n, np.repeat(1 / n, n), 100)
        a.extend(
            np.take_along_axis(cnt @ v / n, rng.integers(b, size=(100, b)), 1).mean(1)
        )
        r.extend(rng.choice([-1.0, 1.0], cnt.shape) @ v.mean(1) / n)
    return [
        n,
        obs,
        *np.quantile(a, [0.025, 0.975]),
        (1 + (abs(np.array(r)) >= abs(obs) - 1e-14).sum()) / 5001,
    ]


def run():
    rows = []
    gates = []
    caps = []
    for d in D + [k + "_" + str(s) for k in ["aligned", "uniform"] for s in range(10)]:
        for t in range(2022, 2026):
            for f in [100, 50, 25, "Active", "Hard", "Matched"] if d in D else [100]:
                a, b, c = load(d, t, f)
                rows += a
                gates += b
                caps += c
        print(d, len(rows), flush=True)
    df = pd.concat(rows, ignore_index=True)
    df["stratum"] = np.where(df.docs == 1, "One", np.where(df.docs <= 4, "Few", "Many"))
    df.to_csv("out/queries.csv.gz", index=False)
    met = ["N", "RR", "R5", "R10", "R20"]
    allr = df[(df.f == 100) & df.d.isin(D)]
    samples = []
    test = []
    for name, p in [
        ("All", allr),
        *list(allr.groupby("stratum")),
        ("Solo", allr[allr.deg == 0]),
    ]:
        summ = avg(p, ["d", "m"], met)
        counts = (
            p.drop_duplicates(["d", "u", "t"])
            .groupby("d")
            .agg(
                Q=("u", "size"),
                A=("u", "nunique"),
                pos=("positives", "sum"),
                pairs=("candidates", "sum"),
            )
        )
        summ = summ.join(counts, on="d")
        summ["set"] = name
        summ["query"] = [
            p[(p.d == z.d) & (p.m == z.m)].N.mean() for z in summ.itertuples()
        ]
        samples.append(summ)
        if name != "Solo":
            for d, h in p.groupby("d"):
                for m in [
                    "Graph",
                    "Profile",
                    "Joint",
                    "Equal",
                    "Flat",
                    "NoTeam",
                    "Walk3",
                    "Tree",
                    "Logit",
                ]:
                    test.append([d, name, m, *contrast(h, m)])
    stats = pd.concat(samples)
    stats.to_csv("tables/metrics.csv", index=False)
    tab = pd.DataFrame(test, columns="d group against anchors delta low high p".split())
    p = tab[(tab.group == "One") & (tab.against == "Graph")].sort_values("p")
    tab.loc[p.index, "adjusted"] = np.minimum(
        1, np.maximum.accumulate(p.p.values * [3, 2, 1])
    )
    tab.to_csv("tables/effects.csv", index=False)
    avg(allr, ["d", "s", "m"], ["N"]).to_csv("tables/seeds.csv", index=False)
    allr.groupby(["d", "t", "m"]).N.mean().to_csv("tables/years.csv")
    z = pd.concat(caps)
    w = avg(z, ["d", "rho"], ["changed", "fallback", "delta", "bound", "absolute"])
    w["maximum"] = z.groupby(["d", "rho"]).absolute.max().values
    assert (w.maximum <= w.rho + 1e-10).all()
    w.to_csv("tables/caps.csv", index=False)
    z = pd.concat(gates)
    z["low"] = z.docs == 1
    avg(z, ["d", "low", "f"], ["profile", "graph", "joint"]).to_csv(
        "tables/gates.csv", index=False
    )
    x = df[df.d.isin(D) & (df.s == 0)].copy()
    x["f"] = x.f.astype(str)
    z = avg(x, ["d", "f", "m"], met)
    z["queries"] = x.groupby(["d", "f", "m"]).size().values
    z.to_csv("tables/pools.csv", index=False)
    x = df[~df.d.isin(D)]
    z = avg(x, ["d", "m"], met)
    z["kind"] = z.d.str.split("_").str[0]
    z.to_csv("tables/simulation.csv", index=False)
    c = pd.read_csv("out/entry.csv")
    c.groupby("data").agg(
        queries=("anchor", "size"),
        positives=("targets", "sum"),
        popular=("Recent", "mean"),
        uniform=("Expected", "mean"),
    ).to_csv("tables/entry.csv")
    print("rows", len(df))


if __name__ == "__main__":
    run()
