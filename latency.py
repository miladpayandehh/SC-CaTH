import time

import pandas as pd
import torch

from neural import Career, transform
from scoring import read


def test(d):
    w = torch.load(f"out/{d}_fit0.pt", weights_only=True)
    m = Career()
    m.load_state_dict(w["weights"])
    m.eval()
    rows = read(d, 2025)
    x = rows[0]
    sizes = [128, 512, 1024]
    if d != "RFC":
        sizes += [2048, 4096, 8192]
    out = []
    with torch.no_grad():
        for n in sizes:
            for i in range(33):
                start = time.perf_counter_ns()
                z = ((transform(x[:n]) - w["mu"]) / w["sd"]).clamp(-6, 6)
                p = m.base(z[:, :11])
                r = m.rel(torch.cat([z[:, :8], z[:, 11:22]], 1))
                a = m.mix(z, p, r)[0]
                torch.topk(a, 10)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= 3:
                    out.append([d, n, i - 3, elapsed])
    return out


if __name__ == "__main__":
    pd.DataFrame(
        sum([test(d) for d in ["ACL", "EMNLP", "RFC"]], []),
        columns=["d", "n", "repeat", "ms"],
    ).to_csv("tables/latency.csv", index=False)
