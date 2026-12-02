# schematic, no data: geometry follows from grad_W = (p - e_y) h(x)^T, mass in row k
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = "thesis/Figures/fig14_reference_geometry"
K = 10  # MNIST classes

INK, MUTED, SURFACE = "#0b0b0b", "#898781", "#fdfdfa"
BLUE, ORANGE, GREEN, REDC, VIOLET = "#2a78d6", "#d35400", "#27ae60", "#c0392b", "#4a3aa7"

fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.5, 4.6),
                                    gridspec_kw={"width_ratios": [1.15, 1.0, 1.25]})
fig.patch.set_facecolor(SURFACE)
for a in (ax0, ax1, ax2):
    a.set_facecolor(SURFACE)
    a.grid(False)

# ---- panel (a): the last-layer gradient is one hot row -----------------------
# grad_W = (p - e_y) h(x)^T, so a sample of class k writes its mass into row k.
ax0.axis("off")
ax0.set_aspect("equal")
ax0.set_xlim(-0.4, 8.6)
ax0.set_ylim(-1.5, 10.9)


def matrix(x0, hot, label, color, spread=False):
    for row in range(K):
        if spread:
            shade, alpha = color, 0.55
        else:
            shade, alpha = (color, 0.9) if row == hot else ("#e8e7e1", 1.0)
        ax0.add_patch(Rectangle((x0, K - 1 - row), 1.7, 0.82, fc=shade, alpha=alpha,
                                ec="white", lw=0.8))
    ax0.text(x0 + 0.85, -0.55, label, ha="center", va="top", fontsize=9, color=color)


matrix(0.0, 3, "$g_i$\nclass 3", BLUE)
matrix(2.3, 7, "$g_i$\nclass 7", ORANGE)
matrix(4.6, None, "$r=\\overline{g}$\nmean over\nclasses", REDC, spread=True)
ax0.text(6.55, 5.0, "every class\nlands in its\nown row,\nso the mean\nspreads mass\nover all ten",
         fontsize=8.5, color=INK, va="center")
ax0.text(-0.3, 10.4, "rows of the $10\\times512$ last-layer weight gradient", fontsize=8.5,
         color=MUTED)
ax0.set_title("(a) One global reference", fontsize=11.5)

# ---- panel (b): the resulting cosine is the same for every sample ------------
# g_k = e_k and r = (1/K) sum_j e_j give cos = (1/K)/(1/sqrt(K)) = 1/sqrt(K),
# identical for every class and identical for clean and corrupted samples.
c = 1.0 / np.sqrt(K)
ax1.bar(np.arange(K) - 0.19, [c] * K, width=0.36, color=BLUE, label="clean sample")
ax1.bar(np.arange(K) + 0.19, [c] * K, width=0.36, color=REDC, label="corrupted sample")
ax1.axhline(c, color=INK, ls="--", lw=1.1)
ax1.text(9.4, c + 0.022, "$1/\\sqrt{K} = %.2f$" % c, fontsize=9, color=INK, ha="right")
ax1.set_xticks(np.arange(K))
ax1.set_xticklabels([str(i) for i in range(K)], fontsize=8)
ax1.set_xlabel("class of the arriving sample", fontsize=9)
ax1.set_ylabel("$\\cos(g_i, r)$", fontsize=10)
ax1.set_ylim(0, 0.46)
ax1.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
ax1.grid(axis="x", visible=False)
ax1.set_title("(b) The similarity term is constant,\nso the score reduces to $\\|g_i\\|$",
              fontsize=11.5)

# ---- panel (c): per-class reference, drift compared within class k ----------
ax2.set_aspect("equal")
ax2.axis("off")
O = np.array([0.0, 0.0])
ck = np.array([1.30, 0.00])
cg = np.array([0.62, 0.92])
drift = cg - ck                                    # where class k is being pulled
gc = ck + np.array([-0.34, 0.74])                  # clean sample of class k
gn = ck + np.array([0.62, -0.52])                  # corrupted sample of class k

ax2.plot(*O, "o", ms=5, color="#555")
for v, col, lab, dx, dy, ha in ((ck, "#2c3e50", r"$c[k]$", .06, -.16, "left"),
                                (cg, "#7f8c8d", r"$c_{\mathrm{global}}$", -.12, .16, "right")):
    ax2.add_patch(FancyArrowPatch(tuple(O), tuple(v), arrowstyle="-|>",
                                  mutation_scale=14, lw=2.4, color=col))
    ax2.text(v[0] + dx, v[1] + dy, lab, fontsize=10.5, color=col, ha=ha)

ax2.add_patch(FancyArrowPatch(tuple(ck), tuple(cg), arrowstyle="-|>", mutation_scale=13,
                              lw=2.6, color=ORANGE, ls="--", zorder=4))
ax2.text(-0.30, 0.50, r"$c_{\mathrm{global}}-c[k]$" + "\nclass $k$'s drift",
         fontsize=9, color=ORANGE, ha="left", va="center")

for g, col, lab, sym, tx, ty, ha in (
        (gc, GREEN, "clean", r"$\mathrm{sim}>0$", 0.30, 0.26, "center"),
        (gn, REDC, "corrupted", r"$\mathrm{sim}<0$", 0.20, -0.30, "left")):
    ax2.add_patch(FancyArrowPatch(tuple(ck), tuple(g), arrowstyle="-|>",
                                  mutation_scale=13, lw=2.2, color=col, zorder=6))
    ax2.plot(*g, "o", ms=6, color=col, zorder=7)
    ax2.text(g[0] + tx, g[1] + ty, "$g_i-c[k]$\n(%s)  %s" % (lab, sym), fontsize=9,
             color=col, ha=ha)

ax2.set_xlim(-0.35, 2.70)
ax2.set_ylim(-1.15, 1.55)
ax2.set_title("(c) One reference per class:\nthe sign now separates the two", fontsize=11.5)

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=160, facecolor=fig.get_facecolor())
print("wrote", OUT)
