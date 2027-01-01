from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.edgecolor": "#42576a",
        "axes.labelcolor": "#16304a",
        "text.color": "#16304a",
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
    }
)
C = ["#006f71", "#a54218", "#274984", "#7d548e", "#738392"]
D = ["ACL", "EMNLP", "RFC"]


def load(k):
    return pd.read_csv("tables/" + k + ".csv")


from matplotlib.patches import Rectangle

mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 8.5,
        "hatch.linewidth": 0.7,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.1,
        "lines.markersize": 4,
    }
)
W = 119 / 25.4
ink = "#162f43"


def save(i):
    fig = plt.gcf()
    Path("article").mkdir(exist_ok=True)
    fig.savefig(f"article/Fig{i}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def arch():
    fig = plt.figure(figsize=(W, 171 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 119), ylim=(171, 0))
    ax.axis("off")

    def label(x, y, t, b=False, c=ink):
        ax.text(
            x,
            y,
            t,
            ha="center",
            va="center",
            fontsize=8.6 if b else 8.2,
            color=c,
            weight="bold" if b else "normal",
            linespacing=1.25,
        )

    def box(x, y, w, h, title, desc, c=ink):
        ax.add_patch(Rectangle((x - w / 2, y), w, h, ec=c, lw=0.8, fc="white"))
        ax.plot([x - w / 2, x + w / 2], [y, y], lw=1.8, c=c, solid_capstyle="butt")
        label(x, y + 3.4, title, True, c)
        label(x, y + (h + 6) / 2, desc)

    def wire(points):
        ax.plot(*zip(*points), color=ink, lw=0.8)

    def down(x, y, end):
        ax.annotate(
            "",
            (x, end),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.8,
                shrinkA=0,
                shrinkB=0.8,
                color=ink,
                mutation_scale=8,
            ),
        )

    box(
        59.5,
        1,
        117,
        14,
        "History frozen before the prediction year",
        "Document years, contributor sets and titles\nActive in the last four years   /   exclude self and all previous partners",
    )
    down(59.5, 15, 21)
    box(
        59.5,
        21,
        117,
        19,
        "Feature construction for each eligible pair",
        "8 activity measures   +   3 title similarities   +   4 network summaries\n5 path scores   +   2 byline counts   +   2 profile transfers\nScale and log transform, standardise on training rows, clip to [−6, 6]",
    )
    xs = [18, 54, 90]
    wire([(18, 45), (115, 45), (115, 79)])
    wire([(59.5, 40), (59.5, 45)])
    for x in xs:
        down(x, 45, 51)
    for j, (x, name, cols) in enumerate(
        zip(
            xs,
            ["Profile   /   11", "Graph   /   19", "Joint   /   24"],
            ["1 to 11", "1 to 8, 12 to 22", "1 to 24"],
        )
    ):
        box(
            x,
            51,
            34,
            20,
            name,
            "Inputs " + cols + "\n32 SiLU, 16 SiLU\nOne logit",
            C[j],
        )
        wire([(x, 71), (x, 76)])
    wire([(18, 76), (90, 76)])
    down(29, 76, 83)
    wire([(115, 79), (89, 79)])
    down(89, 79, 83)
    box(
        29,
        83,
        56,
        19,
        "Three scores per candidate",
        "Independent parameters\nAuxiliary binary losses\nduring training",
        C[2],
    )
    box(
        89,
        83,
        58,
        19,
        "One gate per anchor",
        "Inputs 1 to 4, 12 and 14\n12 SiLU units, 3 linear outputs\nSoftmax weights",
        C[0],
    )
    wire([(29, 102), (29, 107), (89, 107), (89, 102)])
    down(59.5, 107, 113)
    box(
        59.5,
        113,
        117,
        15,
        "CaTH score   /   weighted sum of logits",
        "Training loss = binary loss on the mixture + mean expert loss\nAt inference, all candidates for an anchor share the same weight vector",
        C[0],
    )
    down(59.5, 128, 134)
    box(
        59.5,
        134,
        117,
        13,
        "Rank the complete eligible set",
        "Keep the ten highest scores and compare with the Graph top ten",
    )
    down(59.5, 147, 153)
    box(
        59.5,
        153,
        117,
        16,
        "Optional replacement rule",
        "Compute the largest absolute change over binary relevance sets\nAccept within tolerance, otherwise retain the Graph list",
        C[1],
    )
    save(1)


def panels(ylabel):
    fig, aa = plt.subplots(1, 3, figsize=(W, 2.43), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.985, wspace=0.15, bottom=0.29, top=0.87)
    for j, ax in enumerate(aa):
        ax.set_title("abc"[j] + "   " + D[j], fontsize=8.6, weight="bold")
        ax.grid(axis="y", c="#ccd4da", lw=0.45)
        ax.tick_params(length=2, pad=2)
        ax.margins(x=0.13)
    aa[0].set_ylabel(ylabel)
    return fig, aa


def legend(fig, axes, n):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="lower center",
        ncol=n,
        fontsize=8.4,
        columnspacing=1.1,
        handlelength=2,
    )


def line(ax, x, y, i, label):
    ax.plot(
        x,
        y,
        marker=["o", "s", "^", "D", "x"][i],
        ls=["-", "--", "-.", ":", "--"][i],
        c=C[i],
        label=label,
    )


def single(x):
    return (
        x.iloc[0] if len(x) == 1 else (_ for _ in ()).throw(ValueError("Nonunique row"))
    )


def table(name, rows):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}"
        return str(v)

    def row(r):
        return (
            " & ".join(
                r"\textbf{" + cell(v) + "}"
                if r[0] == "CaTH" or v == "CaTH"
                else cell(v)
                for v in r
            )
            + r" \\"
        )

    Path("tables/" + name + ".tex").write_text("\n".join(row(r) for r in rows) + "\n")


def bold(x):
    return r"\textbf{" + f"{x:.4f}" + "}"


def report():
    h = load("sensitivity")
    table(
        "sensitivity",
        [
            [
                row.d,
                row.feature,
                bold(row.N) if row.feature == "Full" else row.N,
                row.changed,
                row.loss,
            ]
            for row in h.itertuples()
        ],
    )
    a = load("metrics")
    g = load("gates")
    b = load("effects")
    e = load("entry")
    c = load("caps")
    p = load("pools")
    s = load("simulation")
    m = load("masks")
    v = load("years")
    r = load("seeds")
    t = load("latency")
    dat = pd.read_csv(
        "snapshot.log", sep=" ", names="d docs terms people single total".split()
    )
    table(
        "data",
        [[z.d, z.docs, z.people, z.single, z.total, z.terms] for z in dat.itertuples()],
    )
    sizes = []
    clock = []
    for d in D:
        for z in Path(d + ".log").read_text().splitlines():
            _, year, f, h, V, q, Q, n, y, _, x1, x2, _ = z.split()
            if int(year) >= 2022 and f == "100":
                sizes.append([d, year, h, V, q, Q, n, y])
                clock.append(
                    [d, int(year), int(V), int(q), int(n), float(x1) + float(x2)]
                )
    table("split", sizes)
    methods = "Random Activity Recent Text Decay Last CN RA Weighted Walk2 Walk3 Transfer Logit Tree TextTree TGAT GraphMixer NCN Profile Graph Joint Flat NoTeam Equal CaTH".split()

    def sub(d, k="All"):
        return a[(a.d == d) & (a["set"] == k)].set_index("m")

    table(
        "all",
        [[i] + [sub(d).N[i] for d in D] + [sub(d).R10[i] for d in D] for i in methods],
    )
    table(
        "secondary",
        [
            [i, d] + list(sub(d).loc[i, ["RR", "R5", "R10", "R20", "query"]])
            for d in D
            for i in ["Graph", "Flat", "Walk3", "CaTH"]
        ],
    )
    table(
        "cold",
        [
            [d, k, int(sub(d, k).A.CaTH), int(sub(d, k).Q.CaTH)]
            + [sub(d, k).N[i] for i in ["Graph", "Profile", "Walk3", "Flat"]]
            + [bold(sub(d, k).N.CaTH)]
            for d in D
            for k in ["One", "Few", "Many"]
        ],
    )
    table(
        "entry",
        [
            [z.data, z.queries, z.positives, z.uniform, z.popular]
            for z in e.itertuples()
        ],
    )
    table(
        "effect",
        [
            [
                z.d,
                z.group,
                z.against,
                z.delta,
                z.low,
                z.high,
                "%.4f" % z.adjusted if pd.notnull(z.adjusted) else "n/a",
            ]
            for z in b.itertuples()
            if (z.group == "One" and z.against in ["Graph", "Flat", "Walk3"])
            or (z.group == "All" and z.against in ["Graph", "Flat", "Equal"])
        ],
    )
    table(
        "weights",
        [
            [z.d, "One" if z.low else "More", z.profile, z.graph, z.joint]
            for z in g.query("f==100").itertuples()
        ],
    )
    table(
        "caps",
        [
            [z.d, z.rho, z.changed, z.fallback, z.maximum, "%.6f" % z.delta]
            for z in c.itertuples()
            if z.rho in (0.1, 0.2, 0.4, 1)
        ],
    )
    table(
        "trial",
        [
            [i]
            + [
                f"{z:.4f}"
                for d in D
                for z in (
                    r[(r.d == d) & (r.m == i)].N.min(),
                    r[(r.d == d) & (r.m == i)].N.max(),
                )
            ]
            for i in [
                "TGAT",
                "GraphMixer",
                "NCN",
                "Graph",
                "Profile",
                "Joint",
                "Flat",
                "Equal",
                "NoTeam",
                "CaTH",
            ]
        ],
    )
    table(
        "synth",
        [
            [i]
            + [
                z
                for kind in ("aligned", "uniform")
                for z in (
                    s[(s.kind == kind) & (s.m == i)].N.mean(),
                    s[(s.kind == kind) & (s.m == i)].N.std(),
                )
            ]
            for i in [
                "Random",
                "Decay",
                "Walk3",
                "Profile",
                "Graph",
                "Flat",
                "Equal",
                "CaTH",
            ]
        ],
    )
    table(
        "pool",
        [
            [
                d,
                k,
                int(x.queries["CaTH"]),
                x.N.Graph,
                x.N.Flat,
                x.N.Walk3,
                bold(x.N.CaTH),
            ]
            for d in D
            for k in ["100", "Active", "Hard", "Matched"]
            for x in [p[(p.d == d) & (p.f == k)].set_index("m")]
        ],
    )
    rows = []
    for d in D:
        for f in (25, 50, 100):
            z = (
                m[(m.d == d) & (m.f == f)].groupby("m").N
                if f < 100
                else p[(p.d == d) & (p.f == "100")].groupby("m").N
            )
            rows.append(
                [
                    d,
                    f,
                    z.mean().Graph,
                    z.mean().Profile,
                    z.mean().Flat,
                    bold(z.mean().CaTH),
                    z.min().CaTH,
                    z.max().CaTH,
                ]
            )
    table("thin", rows)
    table(
        "time",
        [
            [d, n, round(q.ms.median(), 3), round(q.ms.quantile(0.9), 3)]
            for (d, n), q in t.groupby(["d", "n"])
        ],
    )
    table(
        "year",
        [
            [d, y, z.N.Walk3, z.N.Graph, z.N.Profile, z.N.Equal, bold(z.N.CaTH)]
            for (d, y), q in v.groupby(["d", "t"])
            for z in [q.set_index("m")]
        ],
    )
    fig, aa = panels("Active roster (thousands)")
    for d, ax in zip(D, aa):
        z = np.array([q[1:] for q in clock if q[0] == d])
        ax.bar(range(4), z[:, 1] / 1000, color=C[2], width=0.57)
        ax.set_xticks(range(4), ["22", "23", "24", "25"], fontsize=8)
        ax.set_xlabel("Year (20xx)")
    save(2)
    fig, aa = panels("Query NDCG at ten")
    for d, ax in zip(D, aa):
        for j, key in enumerate(["CaTH", "Graph", "Walk3"]):
            z = v[(v.d == d) & (v.m == key)]
            line(ax, range(4), z.N, j, key)
        ax.set_xticks(range(4), ["22", "23", "24", "25"], fontsize=8)
        ax.set_xlabel("Year (20xx)")
    legend(fig, aa, 3)
    save(3)
    fig, aa = panels("Anchor NDCG at ten")
    for d, ax in zip(D, aa):
        for j, key in enumerate(["CaTH", "Graph", "Profile", "Flat"]):
            line(
                ax, range(3), [sub(d, k).N[key] for k in ["One", "Few", "Many"]], j, key
            )
        ax.set_xticks(range(3), ["1", "2 to 4", "5+"])
        ax.set_xlabel("Earlier documents")
    legend(fig, aa, 4)
    save(4)
    fig, aa = plt.subplots(1, 2, figsize=(W, 3.25), sharey=True, layout="constrained")
    for ax, k in zip(aa, ["All", "One"]):
        ax.set_title(
            "a    All anchors" if k == "All" else "b    One document", fontsize=9
        )
        ax.axvline(0, c="gray", lw=0.8, ls=":")
        labels = []
        for j, d in enumerate(D):
            for h, key in enumerate(["Graph", "Flat", "Walk3"]):
                z = single(b[(b.d == d) & (b.group == k) & (b.against == key)])
                l = j * 3 + h
                ax.plot([z.low, z.high], [l, l], color=C[j], lw=1.4)
                ax.plot(z.delta, l, ["o", "s", "^"][j], c=C[j])
                labels.append(d + " / " + key)
        ax.set(
            yticks=range(9),
            yticklabels=labels,
            ylim=(8.7, -0.7),
            xlabel="CaTH minus reference",
        )
        ax.tick_params(labelsize=8)
    save(5)
    fig, aa = panels("Mean gate weight")
    for ax, d in zip(aa, D):
        z = g[(g.d == d) & (g.f == 100)].sort_values("low", ascending=False)
        bot = np.zeros(2)
        for j, key in enumerate(["profile", "graph", "joint"]):
            ax.bar(
                range(2),
                z[key],
                bottom=bot,
                label=key.title(),
                color=C[j],
                width=0.54,
                hatch=["", "//", ".."][j],
                edgecolor="white",
            )
            bot += z[key].values
        ax.set_xticks([0, 1], ["One", "More"])
        ax.set_ylim(0, 1.02)
    legend(fig, aa, 3)
    save(6)
    fig, aa = panels("NDCG at ten")
    for ax, d in zip(aa, D):
        for j, key in enumerate(["CaTH", "Graph", "Profile"]):
            q = m[(m.d == d) & (m.m == key)].groupby("f").N
            a0 = single(p[(p.d == d) & (p.m == key) & (p.f == "100")]).N
            xx = [25, 50, 100]
            line(ax, xx, list(q.mean()) + [a0], j, key)
            ax.vlines(xx[:2], q.min(), q.max(), color=C[j], lw=1.5)
        ax.set(xticks=xx, xlabel="Retention (%)")
    legend(fig, aa, 3)
    save(7)
    fig, aa = panels("Queries retained (%)")
    for ax, d in zip(aa, D):
        qq = p[(p.d == d) & (p.m == "CaTH")].set_index("f")
        ax.bar(
            range(3),
            [
                100 * qq.queries[k] / qq.queries["100"]
                for k in ["Active", "Hard", "Matched"]
            ],
            color=C[:3],
            width=0.6,
        )
        ax.set_xticks(range(3), ["Active", "Hard", "Matched"], fontsize=8, rotation=32)
        ax.set_ylim(0, 105)
    save(8)
    fig, aa = panels("NDCG at ten")
    for ax, d in zip(aa, D):
        for j, key in enumerate(["CaTH", "Graph", "Flat"]):
            vals = r[(r.d == d) & (r.m == key)].N.to_numpy()
            ax.scatter(
                j + 0.16 * np.linspace(-1, 1, 10),
                vals,
                color=C[j],
                s=14,
                marker=["o", "s", "^"][j],
            )
            ax.hlines(vals.mean(), j - 0.29, j + 0.29, color="black", lw=0.9)
        ax.set_xticks(range(3), ["CaTH", "Graph", "Flat"], rotation=32)
    save(9)
    fig, aa = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
    for ax, typ in zip(aa, ["aligned", "uniform"]):
        for j, key in enumerate(["CaTH", "Graph", "Decay", "Random"]):
            vals = s[(s.kind == typ) & (s.m == key)].N.to_numpy()
            ax.scatter(
                j + np.linspace(-0.13, 0.13, len(vals)),
                vals,
                color=C[j],
                s=15,
                marker=["o", "s", "^", "D"][j],
            )
            ax.hlines(vals.mean(), j - 0.28, j + 0.28, color="black", lw=1.1)
        ax.set_xticks(range(4), ["CaTH", "Graph", "Decay", "Random"], rotation=25)
        ax.set_title(
            ("a    " if typ == "aligned" else "b    ") + typ.capitalize(), fontsize=9
        )
    aa[0].set_ylabel("NDCG at ten")
    save(10)
    fig, aa = plt.subplots(1, 2, figsize=(W, 2.7))
    for ax, k, title in zip(
        aa, ["changed", "maximum"], ["a    Fraction changed", "b    Maximum change"]
    ):
        for j, d in enumerate(D):
            z = c[c.d == d]
            line(ax, z.rho, z[k], j, d)
        ax.set(xlabel="Allowed NDCG change", ylabel=title)
        ax.grid(axis="y", c="#ccd4da", lw=0.45)
    fig.subplots_adjust(left=0.14, right=0.98, wspace=0.56, bottom=0.31, top=0.94)
    legend(fig, aa, 3)
    save(11)
    fig, ax = plt.subplots(figsize=(W, 3.65))
    fig.subplots_adjust(left=0.29, bottom=0.21, top=0.98, right=0.96)
    data = load("balance")
    labels = []
    for j, row in enumerate(data.itertuples()):
        base = 0
        labels.append(row.d + " / " + row.reference)
        for i, n in enumerate((row.wins, row.ties, row.losses)):
            width = n / row.anchors * 100
            ax.barh(
                j,
                width,
                left=base,
                color=[C[0], "white", C[1]][i],
                edgecolor=ink,
                lw=0.5,
                height=0.77,
                label=["Higher", "Equal", "Lower"][i] if j == 0 else None,
            )
            ax.text(
                base + width / 2,
                j,
                str(n),
                color=ink if i == 1 else "white",
                ha="center",
                va="center",
                fontsize=8,
            )
            base += width
    ax.set(
        xlim=(0, 100),
        ylim=(11.65, -0.65),
        yticks=range(12),
        yticklabels=labels,
        xlabel="Share of anchors (%)",
    )
    legend(fig, [ax], 3)
    save(12)
    fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
    for j, d in enumerate(D):
        z = t[t.d == d].groupby("n").ms
        line(ax, z.median().index, z.median(), j, d)
        ax.vlines(z.median().index, z.quantile(0.1), z.quantile(0.9), color=C[j], lw=1)
    ax.set(
        xlabel="Precomputed candidate rows",
        ylabel="Elapsed time (ms)",
        xscale="log",
        yscale="log",
    )
    ax.set_xticks(sorted(t.n.unique()), sorted(t.n.unique()))
    ax.set_yticks([0.3, 0.5, 1, 2, 5, 10], ["0.3", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.legend()
    ax.grid(axis="y", c="#ccd4da", lw=0.45)
    save(13)


if __name__ == "__main__":
    arch()
    report()
