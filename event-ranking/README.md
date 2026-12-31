# Group composition and first co-occurrence ranking

This directory contains the independent empirical study for **Do shared neighbours matter more when they appear together?** It replaces the experimental design used in the older SC-CaTH draft. No scores from that draft, benchmark fixtures or fitted models are imported. The estimand is first observed pair co-occurrence among known nodes. There are no career, supply-chain or causal claims here.

## Reproduction

Use a clean folder and Python 3.12 on a 64-bit Linux CPU. The benchmark uses dense matrices. Allow several GB of memory and disk. No GPU, account credentials or private attributes are needed. Runtime depends on the host.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

The script downloads the original three time-stamped simplex archives, checks SHA-256 before reading arrays and stops on any discrepancy. If an upstream host is unavailable, the same original archives can be placed in data/ using the names in hashes.txt. Do not substitute projected graphs. The authors' source pages and citation requests are [Enron](https://www.cs.cornell.edu/~arb/data/email-Enron/), [EU](https://www.cs.cornell.edu/~arb/data/email-Eu/) and [Congress](https://www.cs.cornell.edu/~arb/data/congress-bills/). Cite Benson et al. (2018), the two Fowler papers (2006), Yin et al. (2017) and Leskovec et al. (2007) as appropriate. This repository does not grant a licence to redistribute the source archives. It never reads the name files.

## Pipeline and outputs

* build.py orders events, excludes singletons, extends boundaries through ties, and constructs 26 historical features per ordered eligible pair. The cache keys array gives their exact order. Origin k ends at the timestamp of retained event floor(kN/10), indexed from one. Meta stores the end counts and times of the history and outcome window, active nodes, risk size, ordered positives, evaluated anchors, retained events and indexed nodes.
* run.py fits four tree models with shared seed-specific training samples and validation-selected budgets, evaluates ten fixed rules and runs the three synthetic mechanisms. Pair denotes Base in the article. Control adds exposure opportunities. Joint adds both joint counts. Full adds both centred features. Full and Joint have identical information given the other covariates.
* neural.py fits the two fixed-budget neural checks. MLPpair uses Control inputs and MLP uses Full inputs. Iteration-limit warnings reflect the fixed budget. No convergence claim is made. probes.py adds size-normalised and exponentially decayed allocation and personalised PageRank.
* results/*.fit.csv contains model and seed, sampled row counts, positive counts, chosen iterations and validation NDCG at both tree budgets. Missing neural validation fields are intentional. The compressed CSVs hold one row per evaluated anchor, fold, model and seed. The ranks and target_ids fields are parallel space-separated lists of positive ranks and corresponding reindexed candidates. Seed -1 is reserved for fixed rules. Ties use the same random keys within each window.
* check_null.py enumerates reference allocations. audit.py verifies the two projection histories and checks every rank list and metric against the cache. verify.py reconstructs test sets using sets of participants and checks 250 randomly selected oriented counts per window against direct event enumeration. analysis.py runs the audit, checks the five seeds and generates the summaries and paired contrasts. The main family consists of the three Full vs Control comparisons. Other contrasts are exploratory. report.py produces PDF figures and LaTeX tables in manuscript/.
* export.py creates the synthetic event streams and compact local masks for checking the candidate lists. In derived/*.npz the status matrix uses zero for an excluded ordered pair, one for a candidate without an observed target and two for an observed target. Node indices are zero-based positions after sorting the archive IDs. No label lookup is necessary. Never interpret a missing event as evidence that two individuals have no relationship.
* For an independent tabular check of a private replication package, use python analysis.py after constructing the cache. Exact timings or identical floating-point outputs across platforms are not guaranteed. No fitted model is needed to audit ranks. The manuscript's supplementary package includes per-query results. This public directory publishes source code and aggregate tables only.

The analysis is exploratory. Anchor-cluster intervals condition on the observed streams and do not address dependencies across anchors. The legislative timestamps identify bill introduction, not necessarily the date of each cosponsorship. This is a retrospective benchmark, not a deployable prediction system.

The crossed sensitivity analysis in sensitivity.py independently resamples five matched fits and the observed anchor clusters. It writes results/crossed.csv. The replication script runs this after generating the main tables. The report generator writes table fragments, which were expanded into the submission source to keep the manuscript in a single TeX file.
