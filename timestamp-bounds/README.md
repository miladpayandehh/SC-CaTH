# Timestamp resolution and first co-occurrence ranking

Six timestamped simplex streams, 20 simulated histories, and a paired comparison of the same scoring function under two observation rules. Main findings are small differences in ranking utility even where top-ten lists frequently differ. The same fitted weights see both views during training. Neither a privacy guarantee nor a superiority claim follows.

## Reproduction

Start here in an isolated directory on Linux with Python 3.11, pip and a C++17 compiler. Install the CPU build of torch 2.8.0 and the pinned packages from requirements.txt. Run bash reproduce.sh from this folder. Use normal Python with assertions enabled. Reserve several GB of working memory and disk. The scripts use one numerical thread and fetch the original archives and three pinned DyGLib modules if absent. Check archives.txt and upstream.txt before changing sources. The original providers retain their rights. If downloads require confirmation, use the original archives at https://www.cs.cornell.edu/~arb/data/ and place the named tar.gz files under data/. Only the numeric event, time and size files are parsed.

1. prepare.py builds origin-specific arrays. Columns 4 and 5 are recent anchor and candidate strength. The evaluation uses column 5 for candidate filters. Full participant IDs only allocate rows.
2. falsify.py checks the seven-node example, relevance maximisation, maximal cliques and the binning simulation. Simulated files have one event per line with zero-based node indices.
3. trees.py computes diffusion scores and three fixed boosting fits per stream. learn.py fits the three feature networks and two temporal encoders together for seeds 0 to 9. Models share samples but have distinct parameters. multiscale.py adds a two-horizon convolution comparator after the main evaluation.
4. evaluate.py selects on block 6 and records test ranks. order.cpp uses the same tie variate for all methods on each candidate. verify.py rebuilds risk sets and checks features. summarize.py recomputes metrics and paired inference. limits.py evaluates a retrospective change cap. report.py recreates numeric LaTeX rows and vector figures.
5. For a quick rendering without training, run python report.py using the supplied aggregate results. To rerun the statistical summaries with the private records, compile order.so as in reproduce.sh and run summarize.py and limits.py. Do this in a working copy because outputs are overwritten.

## Reading the files

Dataset order in the figures is Enron, High, Primary, EU, Bills and NDC. N is NDCG at ten averaged within anchor then across anchors. queryN weights each eligible query equally. In means.csv change is the fraction with positive two-sided bound relative to Mid. dual.csv contains the additional convolution results. diff.csv uses anchor/seed bootstrap intervals and conditional sign flips. Only two contrasts have adjusted p values. Matched filters on outcomes. Bills and NDC use retrospective dates. spec.txt records the initial design and subsequent extension, not an external registration. See budgets.csv for the later sensitivity analysis. Runtime logs include staged and resumed work and are machine dependent.

Private records include query metadata, masks, positive ranks, top lists and metrics. Offsets in targets/ranks are cumulative positive counts. Padding in top lists is -1. Fixed methods appear with seed 0 only. Dual has its own records. The saved neural weights include training normalisation and loss traces for the joint runs. Trees are refitted by script. Public files exclude identity-level output, weights and raw archives. Do not infer real relationships from these co-occurrences.
