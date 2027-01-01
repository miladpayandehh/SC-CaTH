import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from professional import risk
from protocol import years
from features import off,csr,diag
def blocks(d,E,y,fracs=(100,),alpha=2,window=4):
    train,dev,test=years(d)
    hist, c, p, V, q = risk(E, y,window)
    n = max(c) + 1
    rng = np.random.default_rng(3000 + y)
    U = sorted(
        rng.choice(sorted(q), min(len(q), 160 if y <= dev else 200), replace=False)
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
    decay = (2.0 ** (-(age - 1) / alpha)).astype("f")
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
    for frac in fracs:
        repeat=0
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
        opportunity_u=mat(W,A)
        opportunity_v=mat(A,W)
        def concordance(g,k):
            return 2*g/np.maximum(1,k*(k-1))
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
                concordance(G,opportunity_u),concordance(G2,opportunity_v),
                np.divide(mass[i],F[i,0]),np.divide(mass[j],F[j,0]),
            ]
        ).astype("f")
        assert (
            features.shape[1] == 28
            and np.isfinite(features).all()
            and features.min() >= 0
        )
        assert features[:,24:].max()<=1.00001
        yield frac,features,i,j,label
