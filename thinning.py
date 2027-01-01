import sys

import numpy as np
import torch

from features import build, events
from neural import Career, transform
from scoring import Scores


def replay(d, t, f, rows, r, num):
    ev = Scores(d, t, "mask" + str(f) + "r" + str(r), rows)
    ss = []
    with torch.no_grad():
        for start in range(0, len(rows[1]), 32768):
            z = (
                (transform(rows[0][start : start + 32768]) - ck["mu"]) / ck["sd"]
            ).clamp(-6, 6)
            a, _ = model(z)
            ss.append(
                np.column_stack(
                    [a[m].numpy() for m in ("CaTH", "Graph", "Flat", "Profile")]
                )
            )
    ev.save("check", dict(zip(("CaTH", "Graph", "Flat", "Profile"), np.vstack(ss).T)))
    print(d, t, f, r, num, flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        E = events(d)
        model = Career()
        ck = torch.load("out/" + d + "_fit0.pt", weights_only=True)
        model.load_state_dict(ck["weights"])
        model.eval()
        for y in range(2022, 2026):
            for r in range(1, 5):
                build(d, E, y, r, replay)
