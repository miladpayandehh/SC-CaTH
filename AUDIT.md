# Temporal filtering audit — reference release

**Status:** newly prepared independent audit procedure, not the historical audit log for the manuscript's Table of time windows and leakage controls. The original training source, original checkpoint, original per-query outputs and original audit log were not provided for this release. The published numerical sensitivity check cannot be verified from these files alone.

## Run against the synthetic CSVs

```sh
python -m pip install -r requirements-model.txt
python audit_temporal.py --data data --output reports/reference_temporal_audit.json
python test_reference.py
```

The first command installs model dependencies; the second computes a JSON report from the actual local data and exits nonzero on structural failures. It does not import historical values from the paper. The final command runs deterministic software tests with a small artificial fixture; it is not an experimental benchmark.

| Feature family | Reference procedure | Evidence / qualification |
|---|---|---|
| Link, degree, popularity, shared neighbors | Strictly earlier than each decision time; all equal-time targets withheld | Audit recomputes release degree and common-neighbor counts and compares with the CSV. |
| Candidate pools | Correct chronological split; disjoint positive pairs, no self or duplicate candidates, no observed non-positive at cutoff; warm-only train/validation | Audit checks each CSV query against link timestamps. |
| Career positions | Start at or before cutoff; duration calculated from start and min(end, cutoff) | Reference snapshot builder; fixture exercises ongoing duration and excludes future events. |
| Hyperedges | Timestamp at or before cutoff; supply-chain gate does not renormalize factual attention | Reference snapshot builder and fixture; audit counts pre-career fallback contexts. |
| Skills | Timestamp at or before cutoff | Reference snapshot builder. |
| Profile text | Baseline text only; no later snapshot, likes, synthetic affinity or full-window target-derived fields | Reference implementation uses baseline fields; not a verification of original experiment tensors. |
| Prototype bank | Only training population identifiers and cutoff-filtered states | Reference code; historical bank not available. |

## Historical evidence still needed

- Exact original experiment commit, configuration, trained checkpoint and per-query ranks.
- Original trace demonstrating feature cutoffs and masking in the reported encoder.
- Original pre-career sensitivity run outputs, including seed-level values for both variants.
- Original real-world dataset preprocessing, baseline implementations and sparsity subsampling script.

Do not label the historical audit as verified on the basis of this document. To reproduce the sensitivity analysis, a researcher must run both configurations, compare the actual outputs with the reported results, and retain the generated artifacts. A structural count does not establish a performance effect.
