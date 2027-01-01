"""Post-fit input sensitivity with the gate and all other inputs fixed."""

import numpy as np
import pandas as pd
import torch

from analyse import D, avg, ideal
from neural import Career, transform
from scoring import Scores, read


def audit():
    rows = []
    for d in D:
        ck = torch.load(f"out/{d}_fit0.pt", weights_only=True)
        m = Career()
        m.load_state_dict(ck["weights"])
        m.eval()
        for y in range(2022, 2026):
            sample = read(d, y)
            ev = Scores(d, y, 100, sample, False)
            x = sample[0]
            k = np.load(ev.file + "_keys.npz")
            n = k["size"]
            l = n.cumsum() - n
            orig = np.load(ev.file + "_net0.npz")
            ref = orig["top"][0]
            res = []
            keys = ["Full", "Count", "Transfer", "Walk3"]
            for slab in range(0, len(x), 32768):
                v = transform(x[slab : slab + 32768])
                scores = []
                for ix in [[], [20, 21], [22, 23], [19]]:
                    a = v.clone()
                    a[:, ix] = 0
                    z = ((a - ck["mu"]) / ck["sd"]).clamp(-6, 6)
                    p = m.base(z[:, :11])
                    r = m.rel(torch.cat([z[:, :8], z[:, 11:22]], 1))
                    scores.append(m.mix(z, p, r)[0].numpy())
                res.append(np.stack(scores))
            zz = np.hstack(res)
            ev.save("sensitivity", dict(zip(keys, zz)))
            for name, s in zip(keys, zz):
                r, top = ev.rank(s)
                if name == "Full":
                    assert np.array_equal(ref, top) and np.array_equal(orig["r"][0], r)
                a = (
                    np.add.reduceat(np.where(r <= 10, 1 / np.log2(1.0 + r), 0), l)
                    / ideal[np.minimum(n, 10) - 1]
                )
                rows.append(
                    pd.DataFrame(
                        dict(
                            d=d,
                            u=ev.u,
                            year=y,
                            feature=name,
                            N=a,
                            changed=(top != ref).any(1),
                        )
                    )
                )
            print(d, y, flush=True)
    x = pd.concat(rows)
    a = avg(x, ["d", "feature"], ["N", "changed"])
    a["loss"] = a.d.map(a.query("feature=='Full'").set_index("d").N) - a.N
    a.to_csv("tables/sensitivity.csv", index=False)


if __name__ == "__main__":
    with torch.no_grad():
        audit()
