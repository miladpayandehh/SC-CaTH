from pathlib import Path

import pandas as pd


def balance(file):
    data = pd.read_csv(file, low_memory=False)
    one = data[
        (data.f.astype(str) == "100")
        & (data.docs == 1)
        & data.d.isin(["ACL", "EMNLP", "RFC"])
    ]
    anchors = one.groupby(["d", "u", "m"]).N.mean().unstack()
    rows = []
    for d, group in anchors.groupby(level=0):
        for name in ["Graph", "Flat", "Equal", "Walk3"]:
            diff = group.CaTH - group[name]
            delta = diff.where(diff.abs() > 1e-12, 0)
            rows.append(
                [
                    d,
                    name,
                    len(delta),
                    sum(delta > 0),
                    sum(delta == 0),
                    sum(delta < 0),
                    delta.clip(lower=0).mean(),
                    -delta.clip(upper=0).mean(),
                    delta.mean(),
                ]
            )
    return pd.DataFrame(
        rows, columns="d reference anchors wins ties losses gain cost delta".split()
    )


if __name__ == "__main__":
    balance(Path("out/queries.csv.gz")).to_csv("tables/balance.csv", index=False)
