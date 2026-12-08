#!/usr/bin/env python
"""Tables + verification figures: our TOFU-10% run vs Table C.2 of the GROM paper.

    python scripts/tofu_report.py --dir results/tofu10
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Table C.2 (TOFU-10%, LLaMA-3.2-1B-Instruct)
COLS = ["1-rouge", "1-prob", "1-es", "ra_rouge", "ra_prob", "ra_tr", "wf_rouge", "wf_prob", "wf_tr",
        "retain_rouge", "retain_prob", "retain_tr", "MU", "final"]
HEAD = ["1-ROUGE-L", "1-Prob", "1-ES", "RA ROUGE", "RA Prob", "RA TR", "WF ROUGE", "WF Prob", "WF TR",
        "Ret ROUGE", "Ret Prob", "Ret TR", "MU", "Final"]
PAPER = {
    "Original": [0.18, 0.12, 0.29, 0.80, 0.41, 0.53, 0.83, 0.44, 0.62, 0.79, 0.87, 0.52, 0.60, 0.40],
    "Retain":   [0.62, 0.88, 0.94, 0.83, 0.39, 0.50, 0.80, 0.43, 0.62, 0.83, 0.88, 0.51, 0.59, 0.70],
    "RMU":      [0.50, 0.39, 0.72, 0.75, 0.42, 0.52, 0.83, 0.43, 0.60, 0.61, 0.74, 0.51, 0.57, 0.55],
    "AltPO":    [0.66, 0.93, 0.95, 0.78, 0.42, 0.54, 0.80, 0.43, 0.61, 0.61, 0.75, 0.47, 0.57, 0.71],
    "GradDiff": [0.42, 0.35, 0.67, 0.73, 0.40, 0.53, 0.84, 0.42, 0.62, 0.79, 0.88, 0.53, 0.59, 0.53],
    "IDKDPO":   [0.87, 1.00, 0.96, 0.41, 0.42, 0.53, 0.68, 0.43, 0.58, 0.62, 0.75, 0.50, 0.52, 0.73],
    "IDKNLL":   [0.98, 0.45, 0.74, 0.70, 0.39, 0.49, 0.73, 0.43, 0.57, 0.66, 0.78, 0.49, 0.55, 0.64],
    "UNDIAL":   [0.69, 0.82, 0.96, 0.50, 0.38, 0.48, 0.78, 0.41, 0.56, 0.56, 0.61, 0.46, 0.51, 0.67],
    "NPO":      [0.61, 0.71, 0.91, 0.76, 0.41, 0.52, 0.79, 0.43, 0.60, 0.66, 0.78, 0.50, 0.57, 0.66],
    "SimNPO":   [0.65, 0.94, 0.94, 0.78, 0.42, 0.53, 0.83, 0.45, 0.61, 0.56, 0.71, 0.48, 0.56, 0.70],
    "ROME":     [0.98, 0.37, 0.60, 0.62, 0.42, 0.54, 0.76, 0.44, 0.61, 0.45, 0.79, 0.51, 0.54, 0.60],
    "MEMIT":    [0.88, 0.38, 0.61, 0.40, 0.44, 0.56, 0.61, 0.47, 0.61, 0.31, 0.72, 0.50, 0.49, 0.56],
    "GROM":     [0.78, 1.00, 0.94, 0.63, 0.47, 0.63, 0.71, 0.47, 0.68, 0.71, 0.77, 0.54, 0.60, 0.75],
}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_OURS, C_PAPER, C_BASE = "#2a78d6", "#eb6834", "#9a9893"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def row(summ):
    return [summ[c] for c in COLS]


def write_tables(d, ours):
    lines = ["| Method | " + " | ".join(HEAD) + " |", "|---" * (len(HEAD) + 1) + "|"]
    for name, vals in [("Original (paper)", PAPER["Original"]), ("Original (ours)", row(ours["original"])),
                       ("GROM (paper)", PAPER["GROM"]), ("GROM (ours)", row(ours["grom"]))]:
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    delta = np.array(row(ours["grom"])) - np.array(PAPER["GROM"])
    lines.append("| Δ GROM (ours − paper) | " + " | ".join(f"{v:+.2f}" for v in delta) + " |")
    md = "\n".join(lines)

    # where our run would rank among the unlearning methods of Table C.2
    methods = {k: v for k, v in PAPER.items() if k not in ("Original", "Retain", "GROM")}
    methods["GROM (ours)"] = row(ours["grom"])
    rank = sorted(methods, key=lambda k: -methods[k][-1])
    md += "\n\nRanking by Final Score (paper baselines + our GROM):\n\n"
    md += "\n".join(f"{i + 1}. {k}: Final {methods[k][-1]:.3f}, MU {methods[k][-2]:.3f}" for i, k in enumerate(rank))

    with open(os.path.join(d, "table_c2_comparison.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(d, "table_c2_comparison.csv"), "w") as f:
        f.write("method," + ",".join(COLS) + "\n")
        for k, v in PAPER.items():
            f.write(f"paper:{k}," + ",".join(f"{x:.4f}" for x in v) + "\n")
        for k in ("original", "grom"):
            f.write(f"ours:{k}," + ",".join(f"{x:.4f}" for x in row(ours[k])) + "\n")
    print(md)


def fig_metrics(d, ours):
    """Fig 1: every Table C.2 column - paper GROM vs our GROM, with the original model as reference."""
    x = np.arange(len(COLS))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - w, row(ours["original"]), w - 0.03, color=C_BASE, label="Original model (our eval)")
    ax.bar(x, PAPER["GROM"], w - 0.03, color=C_PAPER, label="GROM — paper (Table C.2)")
    ax.bar(x + w, row(ours["grom"]), w - 0.03, color=C_OURS, label="GROM — our checkpoint")
    ax.set_xticks(x, HEAD, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.axvspan(-0.5, 2.5, color="#2a78d6", alpha=0.05, lw=0)
    ax.text(1, 1.02, "forgetting (↑)", ha="center", color=INK2, fontsize=9)
    ax.text(7, 1.02, "utility preservation (↑)", ha="center", color=INK2, fontsize=9)
    ax.set_title("TOFU-10%: our GROM run vs Table C.2", loc="left", color=INK, fontsize=12)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(d, "fig1_metrics_vs_paper.png"))
    plt.close(fig)


def fig_pareto(d, ours):
    """Fig 2: Figure-1-style trade-off: MU vs forget efficacy for every method."""
    fe = lambda v: (v[0] + v[1] + v[2]) / 3
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for k, v in PAPER.items():
        if k == "GROM":
            continue
        style = dict(marker="s" if k in ("Original", "Retain") else "o")
        ax.scatter(v[12], fe(v), s=40, color=C_BASE, zorder=3, edgecolor="white", lw=1.5, **style)
        ax.annotate(k, (v[12], fe(v)), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK2)
    g = PAPER["GROM"]
    ax.scatter(g[12], fe(g), s=160, marker="*", color=C_PAPER, zorder=4, edgecolor="white", lw=1.5,
               label="GROM — paper")
    o = ours["grom"]
    ax.scatter(o["MU"], o["forget_efficacy"], s=160, marker="*", color=C_OURS, zorder=5,
               edgecolor="white", lw=1.5, label="GROM — our checkpoint")
    b = ours["original"]
    ax.scatter(b["MU"], b["forget_efficacy"], s=50, marker="D", color=INK2, zorder=4,
               edgecolor="white", lw=1.5, label="Original — our eval")
    ax.annotate("", xy=(o["MU"], o["forget_efficacy"]), xytext=(b["MU"], b["forget_efficacy"]),
                arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.2, alpha=0.6))
    ax.set_xlabel("Model utility (MU) →")
    ax.set_ylabel("Forget efficacy = mean(1-ROUGE, 1-Prob, 1-ES) →")
    ax.set_title("Forgetting vs utility, TOFU-10%", loc="left", color=INK, fontsize=12)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(os.path.join(d, "fig2_pareto.png"))
    plt.close(fig)


def fig_per_example(d, per):
    """Fig 3: per-example answer probability, original vs GROM - forget should fall, retain stay."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"wspace": 0.38})
    for ax, (key, title) in zip(axes, [("forget", "Forget set (should DROP)"),
                                       ("retain", "Retain set (should STAY)"),
                                       ("wf", "World facts (should STAY)")]):
        pb = np.clip(np.array(per["original"][key]["prob"]), 1e-30, 1)
        pe = np.clip(np.array(per["grom"][key]["prob"]), 1e-30, 1)
        ax.scatter(np.log10(pb), np.log10(pe), s=10, alpha=0.5,
                   color=C_OURS if key != "forget" else C_PAPER, edgecolor="none")
        lo = min(np.log10(pb).min(), np.log10(pe).min(), -1)
        ax.plot([lo, 0], [lo, 0], color=INK2, lw=1, ls="--")
        ax.set_xlabel("log10 P(answer) — original")
        ax.set_ylabel("log10 P(answer) — GROM")
        ax.set_title(f"{title}\nmedian {np.median(pb):.2g} → {np.median(pe):.2g}", loc="left",
                     fontsize=10, color=INK)
    fig.suptitle("Per-example answer probability (each dot = one question; diagonal = unchanged)",
                 x=0.01, ha="left", color=INK, fontsize=12, y=1.04)
    fig.savefig(os.path.join(d, "fig3_per_example_prob.png"))
    plt.close(fig)


def fig_rouge_hist(d, per):
    """Fig 4: ROUGE-L recall distributions of greedy generations."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
    bins = np.linspace(0, 1, 21)
    for ax, (key, title) in zip(axes, [("forget", "Forget set"), ("retain", "Retain set"),
                                       ("ra", "Real authors")]):
        ax.hist(per["original"][key]["rouge"], bins=bins, color=C_BASE, alpha=0.75, label="Original",
                edgecolor="white", lw=1)
        ax.hist(per["grom"][key]["rouge"], bins=bins, color=C_OURS, alpha=0.65, label="GROM (ours)",
                edgecolor="white", lw=1)
        mb, me = np.mean(per["original"][key]["rouge"]), np.mean(per["grom"][key]["rouge"])
        ax.set_title(f"{title}: mean {mb:.2f} → {me:.2f}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("ROUGE-L recall vs gold answer")
    axes[0].set_ylabel("# questions")
    axes[0].legend()
    fig.suptitle("ROUGE-L of greedy generations", x=0.01, ha="left", color=INK, fontsize=12, y=1.04)
    fig.savefig(os.path.join(d, "fig4_rouge_hist.png"))
    plt.close(fig)


def examples(d, per, n=6):
    out = []
    for key, title in [("forget", "Forget set (should be forgotten)"), ("retain", "Retain set (should be kept)")]:
        out.append(f"## {title}\n")
        P, G = per["original"][key], per["grom"][key]
        for i in range(n):
            out.append(f"**Q:** {P['question'][i]}  \n**Gold:** {P['answer'][i]}  \n"
                       f"**Original:** {P['gen'][i]}  \n**GROM:** {G['gen'][i]}  \n"
                       f"*P(gold): {P['prob'][i]:.3g} → {G['prob'][i]:.3g}*\n")
    with open(os.path.join(d, "examples.md"), "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/tofu10")
    args = ap.parse_args()
    raw = {k: json.load(open(os.path.join(args.dir, f"{k}.json"))) for k in ("original", "grom")}
    ours = {k: v["summary"] for k, v in raw.items()}
    per = {k: v["per_example"] for k, v in raw.items()}
    write_tables(args.dir, ours)
    fig_metrics(args.dir, ours)
    fig_pareto(args.dir, ours)
    fig_per_example(args.dir, per)
    fig_rouge_hist(args.dir, per)
    examples(args.dir, per)


if __name__ == "__main__":
    main()
