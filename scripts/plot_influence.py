"""Per-example deletion-influence figure for TOFU-10% (Theorem 2).

Reads the `influences` array dumped by deletion_influence.py and renders a
single-column figure: forget examples ranked by influence, expressed as a
percentage of the total edit norm ||P*||_F.
"""
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="influence_tofu10.json",
                help="JSON dump written by deletion_influence.py")
ap.add_argument("--out", default="influence_tofu10.pdf",
                help="output figure path")
args = ap.parse_args()

BLUE = "#2a78d6"      # categorical slot 1 -- emphasis on the extreme
FILL = "#9ec5f4"      # blue-200, recessive fill for the bulk
INK = "#1a1a1a"       # primary text
MUTED = "#6b7280"     # secondary text / annotations
GRID = "#e5e7eb"      # hairline grid, one shade off surface

d = json.load(open(args.inp))
infl = np.array(d["influences"], dtype=float)
Pn = float(d["P_norm"])
rel = 100.0 * infl / Pn                      # as % of ||P*||_F
order = np.argsort(rel)[::-1]
rel_sorted = rel[order]
n = len(rel_sorted)
gmax, gmed = rel_sorted[0], float(np.median(rel_sorted))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.5,
})

fig, ax = plt.subplots(figsize=(3.3, 1.95), dpi=400)

# recessive fill for the bulk; emphasis on the single most influential example
colors = [FILL] * n
colors[0] = BLUE
ax.bar(np.arange(1, n + 1), rel_sorted, width=1.0,
       color=colors, linewidth=0, zorder=3)

# median reference: a threshold annotation, not a gridline
ax.axhline(gmed, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=4)
ax.text(n * 0.99, gmed + gmax * 0.04, f"median {gmed:.2f}%",
        ha="right", va="bottom", fontsize=6.5, color=MUTED)

# selective direct label: only the extreme (gamma)
ax.annotate(f"$\\gamma$ = {gmax:.2f}% of $\\|P^\\star\\|_F$",
            xy=(2, gmax), xytext=(n * 0.20, gmax * 1.10),
            fontsize=7, color=INK, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED,
                            shrinkA=2, shrinkB=1.5))

ax.set_xlabel("forget examples, ranked by influence", fontsize=7.5, color=INK)
ax.set_ylabel("$\\|\\Delta P_i\\|_F$  (% of $\\|P^\\star\\|_F$)",
              fontsize=7.5, color=INK)
ax.set_xlim(0, n + 1)
ax.set_ylim(0, gmax * 1.18)

# recessive chrome: hairline horizontal grid, no top/right spines
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(labelsize=6.5, colors=MUTED, length=2, width=0.5)
for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_color(INK)

fig.tight_layout(pad=0.25)
fig.savefig(args.out, bbox_inches="tight")

print(f"n={n}  max={gmax:.3f}%  median={gmed:.3f}%  mean={rel.mean():.3f}%")
print(f"top-1 share of total influence: {100*infl[order][0]/infl.sum():.2f}%")
print(f"examples above 1% of ||P*||: {(rel_sorted > 1.0).sum()}")
