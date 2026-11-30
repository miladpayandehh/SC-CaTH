# SC-CaTH reference implementation

## Scope and provenance

These additions are a newly written, independent PyTorch reference implementation based on the SC-CaTH manuscript's mathematical description and public synthetic CSV schema (v1.0.0). They are not a recovered copy of the original training source, original experiment configurations, or original checkpoints. The numerical results in the manuscript have not been independently reproduced with these files. The repository's existing dataset generator, validator, CSVs, README and requirements are not replaced.

The implementation covers the synthetic professional-link ranking task: cutoff-aware profile/career/semantic views, typed sparse pairwise attention, hyperedge aggregation, two 4-head graph layers, career-conditioned attention, a Sprecher-inspired spline block, training-only prototypes, symmetric similarity/complementarity/supply-chain heads, recency-weighted mutual contacts, signed fixed-attention gating, BPR plus auxiliary hinge objective, and top-K ranking with single-edge evidence. The real-world DBLP/OpenAlex and KARRIEREWEGE experiments, external baseline implementations, Optuna/NSGA-II searches, original sparsity subsampling script, and hardware-efficiency experiments are not included.

## Setup

Extract the new files into the root of the existing GitHub repository, next to `generate_dataset.py`. Do not remove any original dataset files. Use Python 3.10+ and install the extra dependencies:

```sh
python -m pip install -r requirements-model.txt
python test_reference.py
python smoke_test.py
python audit_temporal.py --data data --output reports/reference_temporal_audit.json
```

The first semantic encoding run requires access to the Hugging Face model `sentence-transformers/all-MiniLM-L6-v2` (or a local cached copy). Embeddings are stored in `runs/semantic.pt`; the cache is keyed to the baseline input text. The small smoke test uses random vectors solely in an isolated artificial fixture and never saves them to the production cache or publishes performance metrics. The audit computes its output from local CSVs. An audit failure must be investigated, not suppressed.

## Training and inference

A short debugging run (not a reported result):

```sh
python train.py --data data --epochs 1 --limit 4 --device cpu --out runs/debug
```

Run the reference synthetic experiment with the full release:

```sh
python train.py --data data --seed 42 --epochs 200 --batch-size 256 --out runs/reference_seed42
python inference.py --data data --checkpoint runs/reference_seed42/best.pt --split test
python inference.py --data data --checkpoint runs/reference_seed42/best.pt --user U0001 --cutoff 2025-02-01 --kc 200 --kcf 50 --k 10 --evidence 3
```

Repeat with seeds 123, 456, 789 and 1024 and separate output directories for seed-level variation. The full run uses exact cutoff snapshots and can be very slow on CPU or memory-intensive on GPU. It writes the actual configuration, validation history, best checkpoint, test metrics and per-query ranks. Do not compare debug results with the manuscript. Evaluation uses the supplied candidate lists, not retrieval-generated candidate lists; live ranking uses exact cosine retrieval. Candidate order ties are broken by user ID.

To investigate the pre-career fallback, use the same seed and configuration with the optional `--drop-precareer` flag and a different output directory:

```sh
python train.py --data data --seed 42 --epochs 200 --batch-size 256 --drop-precareer --out runs/reference_seed42_no_precareer
```

Compare the actual paired ranks and seed-level outcomes. This is a new run, not evidence that the historical sensitivity experiment has been reproduced.

## Choices where the manuscript does not fully specify executable details

- Categorical and transition tokens use a stable 8,192-entry hash vocabulary with namespace prefixes; collisions are possible. The entity vocabulary uses identifiers, not full-window target-derived features. Missing experience is imputed with the training-population median and scaled by the IQR. Missing categorical values use an unknown token. Baseline profile and semantic text are used as supplied by the release; career and relational histories are time-filtered. No later semantic snapshot is inferred from baseline text. Position start and censored duration use learned continuous projections rather than an unspecified discretization.
- Hyperedge aggregation uses learned member and incident-edge attention. Typed pairwise attention is implemented with four heads, with each head scaled by the square root of its own dimension. Shared degree-one spline basis functions use a uniform grid on [-3, 3] with clamped continuation. The paper does not uniquely specify these numerical details. User initial states average the three individual views. Dropout is shared between the fused representations in factual and gated passes; additional pairwise-feature dropout is not implemented. Empty-career fallback uses training-only profile centroids and cluster-average career states.
- The full cutoff graph is evaluated instead of extracting and caching optimized pair-local subgraphs. All factual attention weights are retained in the gated computation (no renormalization); the full-graph gate gives the endpoint response without discarding dependencies. Single-edge evidence is evaluated within the two-layer receptive-field union plus shared-neighbor hyperedges. Prototype banks are fitted on training-population states at the decision cutoff and refreshed every ten training epochs for cached training snapshots; validation and inference fit fresh banks from the training population only. Exact cosine retrieval uses PyTorch rather than FAISS. No latency or memory-comparability claim is made.
- BPR uses four sampled non-positives per released training query. The implementation uses all sampled pairs for the gated auxiliary objective; ranking gradients stop at the signed gate difference as in the manuscript. A validation split selects the checkpoint; test metrics are computed after selection. The reference code reports single-positive ranking metrics only, not the paper's separate rating-error and statistical analyses.
- This implementation is not tuned to recover the reported scores. No historical metrics, timings, significance values or audit outcomes are hardcoded.

## Verification status

Six deterministic unit tests and the small artificial-fixture CLI smoke test passed during preparation of these files. The full public CSV archive and semantic model weights were not available to the execution environment, so full-dataset training, evaluation, and audit remain to be run. See `AUDIT.md`. Before making claims of numerical reproducibility, run the actual experiments and preserve all artifacts. For exact historical reproducibility, release the original source and artifacts when available.

## Figures

`figures/Fig1.png` through `figures/Fig14.png` are byte-for-byte copies of the supplied manuscript archive, not newly generated figures. `FIGURE_SHA256.txt` records their hashes. The figures retain the manuscript numbering and should be accompanied by the manuscript's figure captions and applicable AI-use disclosures.
