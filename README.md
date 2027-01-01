# SC-CaTH V7

Byline concordance and candidate sampling for recommending new collaborators from sparse publication histories

The extended experiment evaluates 3,364 annual requests across five archives. The principal comparison is Select versus Walk3, with matched feature controls. The original neural experiments remain a reference. Structural evidence can distinguish histories without necessarily improving held-out ranking.

## V7 workflow

Run bash reproduce.sh in a disposable copy. It regenerates all reference results before running the extension. Use at least 12 GB free disk. Do not mix existing caches from different versions. For the private replication bundle, start with the supplied five coded snapshots. For public reconstruction use the pinned input hashes. Live XML can change. If a check fails, obtain the corresponding archived files before making a numerical comparison. SHA256 for the extra snapshots covers decompressed content.

- external.py reads NAACL volumes and the induced example network distributed at https://github.com/HopeSailor/sch_collaborator_recommendation/tree/a59ebeca78a53e81842831eb6e4438899b49d1c6 . The AMiner label refers only to the selected example. The SCH model files retain the upstream license in SCH_LICENSE. Local import names are adjusted.
- protocol.py and plan.txt document calendar splits and exploratory choices. build7.py and blocks.py reconstruct features. check7.py verifies targets, memberships, group counts and concentration directly. Run rank7.py and uniform7.py for the two sampling policies. Variants of the original neural model use variants.py. sch_test.py and support7.py fit and evaluate the historical SCH adaptation. cold7.py describes the isolated cohort across years.
- summary7.py reads the private cache CSV files and recreates the extension tables without fitting. gain100, gain50 and gain25 store mean NDCG at ten. fullR and fullRR store recall at ten and reciprocal rank. choice and tuning record development decisions. Select chooses between UFull and Route. The latter adds cue leaders. UniformFit repeats UFull under the other script as a check. RRF denotes the two-cue RankSum in the paper. Pair omits group features. Refits are separate from the ten-seed reference. Missing cells indicate an unrun configuration. Results are averages over years within each anchor and then over anchors, except annual and census tables.
- For manuscript artwork run bash export_eps.sh from a clean copy. This calls draw.py followed by plot7.py to insert the new diagram and contrast plot, yielding 15 EPS files. Host timings vary. The root timing tables preserve the reference series. No private candidate scores, bylines, checkpoints or author names belong in the repository.

## Original three-archive experiment
Career-conditioned temporal hypergraphs for recommending new professional collaborators. This revision studies authors of ACL and EMNLP publications and contributors to RFC documents. The unit of evidence is a dated document. "Career" means observed publication history within one corpus. The study contains no employment histories, supply chain labels or causal recommendation effects.

## What the evidence supports

The study covers 2,162 test queries, including 562 in RFC. Walk3 is stronger on both conference corpora. On 77 RFC anchors with exactly one earlier document, the mixture scores 0.1876 in NDCG@10 versus 0.1365 for Graph. Equal mixing and independently fitted feature models remain important controls. The study makes no claim of personalised recommendations without evidence about the requester. Earlier repository versions can be inspected on the archive-before-professional-rewrite branch.

## Reproduce

All tracked files are at the repository root. Run from a clean working copy on Linux with Python 3.12, curl, a C++17 compiler, about 10 GB RAM and 10 GB free disk. Install requirements.txt with the CPU build of PyTorch 2.8.0. Run bash reproduce.sh. The scripts create local scratch directories xml, tmp, out and tables. Numerical kernels use one thread. Leave Python assertions enabled. A complete run rewrites generated results. The supplied aggregate CSV files can be read without running anything.

The original dated sources are the ACL Anthology XML repository (https://github.com/acl-org/acl-anthology/tree/master/data/xml) and RFC Editor index (https://www.rfc-editor.org/rfc-index.xml). get.py requests the 37 XML files. xml.sha256 records exact versions used. Upstream files can change, especially the live RFC index. Do not ignore a mismatch. If authorised coded snapshots are available, place the three *.jsonl.gz files next to professional.py in a private working copy. Verify them with snapshots.sha256. Contact the corresponding author for access conditions. These contain ordered document years, integer contributors and lexical token codes. They take precedence over XML. The code does not require names for this route. The original providers retain their rights. Use no identifiers to infer personal attributes. DyGLib modules are downloaded directly from commit 3aacc36b94b8d2d8293d70a74fdf6d39089b4163 and verified against upstream.txt before use.

## Methods and outputs

- professional.py, snapshot.py and validate.py define extraction, token coding and equivalence checks. validate.py additionally needs original XML. features.py builds past-only matrices for each origin and samples eligible queries. Training uses 64 uniform negatives per query when available. All eligible candidates are scored at test.
- neural.py fits three experts, an anchor gate and two independent controls. CaTH is the gated score. Graph, Joint and Profile are jointly trained experts. Equal uses an unweighted mixture. Flat and NoTeam have independent parameters. NoTeam also removes walk length three and semantic transfer. Profile is the relationship-masked fallback when only title and career information is retained.
- bench.py uses the DyGLib classes with a snapshot sampler in temporal.py and fits two trees and logistic regression. common.py implements a compact NCN variant. These are study configurations, not published benchmark numbers. scoring.py and rank.cpp retain exact positive ranks and the first ten identities.
- thinning.py and repeat.py test five nested random document masks at each of two retention levels for the first fit. audit.py separately tests alternative pools and computes a no-profile entry baseline. Matched uses future outcomes only for diagnostics. simulate.py fits the same feature networks on 20 controlled streams.
- analyse.py recomputes metrics from ranks. metrics.csv includes denominators, query and anchor means. effects.csv uses paired anchor and fit resampling, with Holm adjustment only on the three focal contrasts. caps.csv reports changes from Graph to CaTH. These caps apply to observed list pairs. latency.py measures scoring with features already in memory. draw.py generates vector figures and table bodies. The runtime logs report shared-host measurements, which vary by run.

Every test ranking file uses ascending anchor IDs. The cumulative positive counts in size delimit the flat target and rank arrays. count delimits candidates. For a fixed origin the same random tie keys apply across the main methods.

## Interpretation

The development split logs losses only. No early stopping is used. A first author observation in a corpus is not the beginning of employment. A shared byline does not measure interpersonal acceptance. Results concern future recorded coauthorship among active contributors, conditional on at least one eligible new coauthor. The accompanying manuscript details source limitations, simulation rules and the role of AI assistance.

intervene.py applies fixed-weight feature removals to seed zero. It records the effect of zeroing within-document counts, transferred title scores and the three-step walk separately before scaling. sensitivity.csv reports full minus modified NDCG and ordered list changes. This is an exploratory sensitivity analysis. It does not estimate a causal effect or replace an independently trained ablation.

## Paired checks and figures

balance.py counts gains, ties and losses in NDCG at ten for anchors with one prior document. Each anchor contributes one average after pooling fits and years. The gain and cost columns divide by all anchors. The study uses a tolerance of 1e-12 only for classifying ties. The RFC contrast with Graph has 34 gains, 30 ties and 13 losses. This breakdown is exploratory.

verify_results.py checks the byline example, enumerates binary relevance sets and reconciles subgroup means. The main run and repeat agree on all 984 compressed NumPy files. The repeat uses the same host and coded records. latency.csv supplies the original timing panel and latency_repeat.csv records the separate run. latency_audit.csv is the most recent run. Execution times can change between runs.

For the 13 original plots only, copy the root CSV files to tables/ beside the scripts and run python draw.py. It reads the three corpus logs at the root and writes Fig1.eps through Fig13.eps in article/. Use Liberation Sans and Matplotlib 3.10.8. Alternatively, bash export_eps.sh fills missing CSV files from the root and produces the 15 final EPS files.

## Cost and numerical checks

The fixed row experiment in latency.py and the complete list experiment in profile_cost.py answer different questions. The latter loads the first fit and each 2025 candidate list. It records five calls after warm-up in random method order, then summarises request medians by corpus. Only aggregated timings are retained in profile_cost.csv. The measured interval starts with cached features and ends with top-k selection. Walk3 reads an existing column. These timings cannot be used to compare index construction, retrieval or network latency.

Run python check_math.py after compiling rank.so. It exercises the byline example, parameter counts, gate margins and derivatives, plus 100 list pairs drawn from 13 candidates, each tested on 8,191 possible target sets.

The public release excludes individual histories, candidate arrays, personal rankings and model checkpoints. Numerical author codes can remain linkable to public bylines. The committed data describe aggregates or generation settings. The checksums support reconstruction and distinguish a changed upstream index from a different implementation.
