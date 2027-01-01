from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "ps.fonttype": 42,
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
    fig.savefig(f"article/Fig{i}.eps", format="eps")
    path = Path(f"article/Fig{i}.eps")
    # Keep separately subsetted fonts distinct in the combined PostScript file.
    prefix = f"/SCFIG{chr(64+i)}+LiberationSans".encode()
    path.write_bytes(path.read_bytes().replace(b"/LiberationSans", prefix))
    plt.close(fig)


def arch():
    from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

    fig = plt.figure(figsize=(W, 180 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 119), ylim=(180, 0))
    ax.axis("off")
    teal, amber, blue, plum = "#00615F", "#91401D", "#23477B", "#653E73"
    rule = "#91A3AF"

    def word(x, y, t, color=ink, bold=False, anchor="center", size=8.2):
        ax.text(
            x,
            y,
            t,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
            ha=anchor,
            fontsize=size,
            linespacing=1.2,
            zorder=5,
        )

    def wire(points, color=ink, width=0.7, dash=False):
        ax.plot(*zip(*points), lw=width, c=color, ls="--" if dash else "-", zorder=1)

    def arrow(x, y, u, v, color=ink):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                color=color,
                lw=0.8,
                mutation_scale=7,
            ),
        )

    def rect(x, y, w, h, edge=ink, fill="white"):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=1.25",
                fc=fill,
                ec=edge,
                lw=0.75,
                zorder=2,
            )
        )

    def stage(y, letter, name, end):
        rect(4, y, 6, 5.5, ink, ink)
        word(4, y, letter, "white", True, size=9)
        word(9.5, y, name, ink, True, "left", 9)
        wire([(end, y), (118, y)], rule, 0.55)

    stage(3.5, "a", "History available at the start of year t", 69)
    ax.add_patch(Ellipse((16, 17), 26, 18, ec=teal, fc="none", lw=1.1))
    for y in (12.8, 21.2):
        x = 32.5
        ax.add_patch(
            Ellipse(
                (x, (17 + y) / 2),
                29,
                7.5,
                angle=np.degrees(np.arctan((17 - y) / 20)),
                ec=blue,
                fc="none",
                lw=0.85,
                ls="--",
            )
        )
    for x, y, key, col in [
        (9, 17, "u", teal),
        (22.5, 12.8, "i", ink),
        (22.5, 21.2, "j", ink),
        (42.5, 17, "v", blue),
    ]:
        ax.add_patch(Circle((x, y), 2.8, ec=col, fc="white", lw=0.85, zorder=3))
        word(x, y, key, col, True)
    word(24, 29.2, "One shared pair in u’s byline", teal, True)
    arrow(48, 17, 54, 17)
    rect(87, 17.9, 62, 20.4, rule)
    word(87, 11.2, "Prior documents only", blue, True)
    word(87, 17.1, "Years, titles and contributor sets\nFour-year active roster")
    word(87, 24.2, "Exclude u and all earlier partners", ink, True)
    stage(35, "b", "Pair features and input routing", 60)
    xs = [58, 74, 90, 108]
    colors = [teal, blue, amber, plum]
    for x, c, name in zip(xs, colors, ["Profile", "Graph", "Joint", "Gate"]):
        word(x, 41, name, c, True)
    word(2, 41, "Raw columns", ink, True, "left")
    rows = [
        ("1 to 8", "Activity", "111", "1 to 4"),
        ("9 to 11", "Title cosines", "101", ""),
        ("12 to 15", "Degree and mass", "011", "12, 14"),
        ("16 to 20", "Paths", "011", ""),
        ("21, 22", "Byline counts", "011", ""),
        ("23, 24", "Title transfer", "001", ""),
    ]
    for k, (cols, name, bits, gate) in enumerate(rows):
        y = 46.5 + k * 5
        wire([(1, y - 2.5), (118, y - 2.5)], rule, 0.32)
        word(2, y, cols, ink, False, "left")
        word(18, y, name, ink, False, "left")
        for x, c, b in zip(xs, colors, bits):
            if b == "1":
                ax.add_patch(Circle((x, y), 1.07, color=c))
        word(xs[3], y, gate, plum, True)
    rect(59.5, 78, 117, 6.3, ink, ink)
    word(
        59.5,
        78,
        "Scale, log transform, standardise on training pairs, clip to [−6, 6]",
        "white",
        True,
    )
    stage(86.5, "c", "Expert scores and anchor weights", 64)
    for k, (x, c, name, width, output) in enumerate(
        zip(
            [14.5, 43.5, 72.5, 103.5],
            colors,
            ["Profile", "Graph", "Joint", "Anchor gate"],
            [11, 19, 24, 6],
            ["p", "r", "b", "g"],
        )
    ):
        word(x, 93, name, c, True)
        rect(x, 99, 26, 6, c)
        word(x, 99, f"{width} inputs", c, True)
        arrow(x, 102, x, 105, c)
        rect(x, 109, 26, 7, c)
        word(x, 109, "12 SiLU" if k == 3 else "32 SiLU", c)
        arrow(x, 112.5, x, 115.5, c)
        rect(x, 119.5, 26, 7, c)
        word(x, 119.5, "3 linear" if k == 3 else "16 SiLU", c)
        arrow(x, 123, x, 126, c)
        rect(x, 130, 26, 7, c, c)
        word(x, 130, "Softmax g" if k == 3 else "Logit " + output, "white", True)
        wire([(x, 133.5), (x, 137)], c)
    wire([(14.5, 137), (72.5, 137)])
    arrow(43.5, 137, 43.5, 140)
    wire([(103.5, 137), (83, 137)], plum)
    arrow(83, 137, 83, 140, plum)
    rect(59.5, 144.2, 103, 8, ink)
    word(
        59.5,
        144.2,
        "s = g₁ p + g₂ r + g₃ b      /      one weight vector per anchor",
        ink,
        True,
    )
    stage(153.5, "d", "Fitting and prediction", 47)
    for x, c, title, desc in [
        (
            28,
            teal,
            "Training",
            "Binary loss on s plus the mean\nloss on p, r and b\nAdamW, 100 updates",
        ),
        (
            89,
            blue,
            "Inference",
            "Rank all eligible candidates by s\nOptional bound on top ten change\nRetain Graph if above tolerance",
        ),
    ]:
        rect(x, 168, 54 if x == 28 else 58, 21, c)
        word(x, 161.4, title, c, True)
        word(x, 170.2, desc)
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
    cost = pd.read_csv("tables/profile_cost.csv").set_index(["method", "d"])
    rows = []
    for name in ["Walk3", "Graph", "Flat", "Equal", "CaTH"]:
        fields = [name]
        for d in ["ACL", "EMNLP", "RFC"]:
            fields.extend(f"{cost.loc[(name, d), k]:.3f}" for k in ("median", "p90"))
        if name == "CaTH":
            fields = [r"\textbf{" + f + "}" for f in fields]
        rows.append(" & ".join(fields) + r" \\")
    Path("tables/listcost.tex").write_text("\n".join(rows) + "\n")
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
