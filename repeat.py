import numpy as np
import pandas as pd

from analyse import D, avg, ideal

result = []
for d in D:
    for t in range(2022, 2026):
        z = np.load(f"out/{d}_{t}_100_keys.npz")
        for f in [25, 50]:
            for r in range(5):
                name = f"out/{d}_{t}_" + (f"mask{f}r{r}" if r else str(f)) + "_"
                k = np.load(name + "keys.npz")
                for j in ["u", "size", "docs", "candidates", "target", "count"]:
                    assert np.array_equal(z[j], k[j])
                a = np.load(name + ("check.npz" if r else "net0.npz"))
                m = k["size"]
                l = np.cumsum(m) - m
                n = np.repeat(np.arange(len(m)), m)
                for key, rank, top in zip(a["methods"], a["r"], a["top"]):
                    if key not in ["Graph", "Profile", "Flat", "CaTH"]:
                        continue
                    assert (rank > 0).all() and (rank <= k["count"][n]).all()
                    h = rank <= 10
                    assert np.array_equal(top[n[h], rank[h] - 1], k["target"][h])
                    N = (
                        np.add.reduceat(np.where(h, 1 / np.log2(rank + 1.0), 0), l)
                        / ideal[np.minimum(m, 10) - 1]
                    )
                    result.append(
                        pd.DataFrame(dict(d=d, t=t, f=f, r=r, u=k["u"], m=key, N=N))
                    )
data = pd.concat(result)
data.to_csv("out/thinning.csv", index=False)
s = avg(data, ["d", "f", "r", "m"], ["N"])
s.to_csv("tables/masks.csv", index=False)
assert (s.query("m=='Profile'").groupby("d").N.std() < 1e-12).all()
