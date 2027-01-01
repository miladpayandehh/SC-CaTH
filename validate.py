import gzip
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from professional import events

for d in ["ACL", "EMNLP", "RFC"]:
    a = events(d, raw=True)
    b = [json.loads(line) for line in gzip.open(d + ".jsonl.gz", "rt")]
    assert len(a) == len(b) and all(
        t == v and list(e) == f for (t, e, _), (v, f, _) in zip(a, b)
    )
    for y in range(2015, 2026):
        x, z = [
            TfidfVectorizer(stop_words="english", dtype=np.float32).fit_transform(
                [s for t, e, s in data if t < y]
            )
            for data in (a, b)
        ]
        assert x.shape == z.shape and (x != z).nnz == 0
    print(d, len(a), "all eleven histories identical", flush=True)
