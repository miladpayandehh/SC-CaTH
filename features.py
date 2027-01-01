import sys
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from professional import events, risk


def simulated(kind, s):
    rng = np.random.default_rng(s)
    E = []
    n = 350
    topics = rng.integers(0, 12, n)
    for y in range(2012, 2026):
        for _ in range(115):
            a = int(rng.integers(n))
            group = np.arange(n)
            if kind == "aligned" and rng.random() < 0.8:
                group = group[topics == topics[a]]
            e = tuple(
                sorted(
                    [a]
                    + rng.choice(
                        group[group != a], rng.integers(1, 4), replace=False
                    ).tolist()
                )
            )
            E.append(
                (
                    y,
                    e,
                    " ".join("field" + str(topics[i]) for i in e)
                    + " term"
                    + str(rng.integers(100)),
                )
            )
    return sorted(E)


def csr(rows, n):
    return sp.csr_matrix(
        (
            np.ones(sum(map(len, rows)), dtype="f"),
            np.concatenate(rows),
            np.r_[0, np.cumsum(list(map(len, rows)))],
        ),
        shape=(len(rows), n),
    )


def off(M):
    M = M.tocsr()
    M.setdiag(0)
    M.eliminate_zeros()
    return M


def diag(a):
    return sp.diags(np.asarray(a, dtype="f").ravel(), format="csr")


def build(d, E, y, repeat=0, consume=None):
    start = time.perf_counter()
    hist, c, p, V, q = risk(E, y)
    n = max(c) + 1
    rng = np.random.default_rng(3000 + y)
    U = sorted(
        rng.choice(sorted(q), min(len(q), 160 if y <= 2021 else 200), replace=False)
    )
    V = np.array(V)
    U = np.array(U)
    tt = np.array([r[0] for r in hist])
    events0 = [r[1] for r in hist]
    H = csr(events0, n)
    T = TfidfVectorizer(stop_words="english", dtype=np.float32).fit_transform(
        [r[2] for r in hist]
    )
    age = y - tt
    decay = (2.0 ** (-(age - 1) / 2)).astype("f")
    X = normalize(H.T @ T)
    Z = normalize(H.T @ diag(decay) @ T)
    last = np.array([max(c[u], default=0) for u in range(n)])
    F = np.array(
        [
            [
                len(c[u]),
                sum(k >= y - 2 for k in c[u]),
                y - last[u],
                last[u] - min(c[u], default=0),
            ]
            for u in range(n)
        ],
        "f",
    )
    h = H.tocoo()
    h.row[tt[h.row] == last[h.col]]
    m = H.copy().tocoo()
    m.data *= tt[m.row] == last[m.col]
    J = normalize(m.T @ T)
    assert X.shape[0] == n
    ok = np.ones((len(U), len(V)), bool)
    truth = np.zeros_like(ok)
    for z, u in enumerate(U):
        ok[z, np.isin(V, list(p[u]))] = False
        truth[z, np.isin(V, q[u])] = True
    assert not (truth & ~ok).any()
    a, b = np.where(ok)
    i, j = U[a], V[b]
    label = truth[a, b]

    def pairs(A, B):
        return (A[U] @ B[V].T).toarray()[a, b]

    base = np.column_stack([F[i], F[j], pairs(X, X), pairs(Z, Z), pairs(J, J)])
    t0 = time.perf_counter()
    # Scores are calculated only on query rows. Sparse propagation includes inactive historical intermediaries.
    for frac in (
        [50, 25]
        if repeat
        else [100, 50, 25]
        if y >= 2022 and d in ("ACL", "EMNLP", "RFC")
        else [100]
    ):
        st = time.perf_counter()
        keep = (
            np.random.default_rng(461 + y + 1000 * repeat).random(len(hist))
            < frac / 100
        )
        h = H[keep]
        w = decay[keep]
        size = h.sum(1).A1
        W = off(h.T @ h)
        A = W.sign()
        de = A.sum(1).A1
        R = off(h.T @ diag(w / np.maximum(1, size - 1)) @ h)
        mass = R.sum(1).A1
        P = normalize(R, norm="l1")

        def mat(L, B):
            return (L[U] @ B[:, V]).toarray()[a, b]

        cn = mat(A, A)
        ra = mat(A @ diag(1 / np.maximum(de, 1)), A)
        weighted = mat(R, R)
        two = mat(P, P)
        three = (P[U] @ P @ P[:, V]).toarray()[a, b]

        def count(r, s):
            cols = np.unique(r)
            hh = h[:, cols]
            valid = hh.getnnz(axis=1) > 0
            dots = h[valid] @ A[:, np.unique(s)]
            dots.data *= 0.5 * (dots.data - 1)
            G = hh[valid].T @ dots
            return np.asarray(
                G[np.searchsorted(cols, r), np.searchsorted(np.unique(s), s)]
            ).ravel()

        G = count(i, j)
        G2 = count(j, i)
        neighbor = normalize(P @ Z)
        features = np.column_stack(
            [
                base,
                de[i],
                de[j],
                mass[i],
                mass[j],
                cn,
                ra,
                weighted,
                two,
                three,
                G,
                G2,
                pairs(neighbor, Z),
                pairs(Z, neighbor),
            ]
        ).astype("f")
        assert (
            features.shape[1] == 24
            and np.isfinite(features).all()
            and features.min() >= 0
        )
        if frac == 100:
            # Direct checks for nonedges, including both within-event counts.
            by = defaultdict(list)
            for e in events0:
                for u in e:
                    by[u].append(e)
            for ix in rng.choice(len(i), min(100, len(i)), replace=False):
                u, v = i[ix], j[ix]
                assert v not in p[u] and label[ix] == (v in q[u])
                assert len(p[u] & p[v]) == cn[ix]
                for l, r, g in [(u, v, G), (v, u, G2)]:
                    assert (
                        sum(
                            t * (t - 1) // 2
                            for t in (len(p[r].intersection(e)) for e in by[l])
                        )
                        == g[ix]
                    )
            seq = np.zeros((n + 1, 32, 2), "i")
            node = np.zeros((n + 1, 8), "f")
            node[1:] = np.log1p(
                np.column_stack(
                    [F, de, mass, W.sum(1).A1, R.max(axis=1).toarray().ravel()]
                )
            )
            histlist = defaultdict(list)
            for t, e, _ in reversed(hist):
                for u in e:
                    if len(histlist[u]) < 32:
                        histlist[u].extend((v + 1, y - t) for v in e if u != v)
            for u, r in histlist.items():
                if r:
                    seq[u + 1, -min(32, len(r)) :] = r[:32][::-1]
            np.savez(f"tmp/{d}{y}nodes", node=node, seq=seq)
        idx = np.arange(len(i))
        if y < 2022:
            # Uniform negatives for each query.
            take = []
            for l, r in zip(
                *[
                    np.r_[0, np.cumsum(ok.sum(1))][v]
                    for v in [slice(None, -1), slice(1, None)]
                ]
            ):
                ids = np.arange(l, r)
                neg = ids[~label[ids]]
                take.extend(ids[label[ids]])
                take.extend(rng.choice(neg, min(64, len(neg)), False))
            idx = np.unique(take)
        if consume:
            consume(
                d,
                y,
                frac,
                [features, i.astype("i"), j.astype("i"), label],
                repeat,
                int(keep.sum()),
            )
            continue
        np.savez(
            f"tmp/{d}{y}_{frac}",
            x=features[idx],
            i=i[idx].astype("i"),
            j=j[idx].astype("i"),
            y=label[idx],
        )
        print(
            d,
            y,
            frac,
            len(hist),
            len(V),
            len(q),
            len(U),
            len(i),
            label.sum(),
            len(idx),
            round(t0 - start, 4),
            round(time.perf_counter() - st, 4),
            int(keep.sum()),
            flush=True,
        )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        E = (
            events(d)
            if "_" not in d
            else simulated(*[int(t) if t.isdigit() else t for t in d.split("_")])
        )
        if "_" in d:
            with open("out/" + d + ".txt", "w") as f:
                for t, e, z in E:
                    print(t, ",".join(map(str, e)), z, file=f)
        for y in range(2015, 2026):
            build(d, E, y)
