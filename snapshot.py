"""Create a numeric replication snapshot. Source XML is optional with the snapshots."""

import gzip
import json

from sklearn.feature_extraction.text import TfidfVectorizer

from professional import events


def save(d):
    E = events(d, raw=True)
    an = TfidfVectorizer(stop_words="english").build_analyzer()
    ids = {
        v: "tok%07d" % k
        for k, v in enumerate(
            sorted(set(token for _, _, title in E for token in an(title)))
        )
    }
    with gzip.open(d + ".jsonl.gz", "wt") as f:
        for y, e, title in E:
            f.write(json.dumps([y, e, " ".join(ids[t] for t in an(title))]) + "\n")
    print(
        d,
        len(E),
        len(ids),
        len({v for _, e, _ in E for v in e}),
        sum(len(e) == 1 for _, e, _ in E),
        sum(len(e) for _, e, _ in E),
        flush=True,
    )


if __name__ == "__main__":
    for d in ["ACL", "EMNLP", "RFC"]:
        save(d)
