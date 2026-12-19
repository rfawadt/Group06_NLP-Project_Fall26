"""Report figures from outputs/results/*.json -> outputs/figures/*.png (static, light, print).

Colours: reference categorical slots 1-3 (blue, orange, aqua), fixed order; text in neutral ink.
"""
import json, os, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, F = f"{ROOT}/outputs/results", f"{ROOT}/outputs/figures"
os.makedirs(F, exist_ok=True)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})
MODELS = ["bloom-560m", "bloom-1b1", "bloom-1b7", "bloom-3b"]
SHORT = {"bloom-560m": "560m", "bloom-1b1": "1.1b", "bloom-1b7": "1.7b", "bloom-3b": "3b"}
PAPER_RC = {"bloom-560m": 23.1, "bloom-1b1": 23.9, "bloom-1b7": 24.8, "bloom-3b": 25.2}
PAPER_ACC = {"bloom-560m": 21.1, "bloom-1b1": 22.9, "bloom-1b7": 24.8, "bloom-3b": 26.0}
L17 = "en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa".split()
mean = json.load(open(f"{R}/results.json"))
summ = json.load(open(f"{R}/results_sum.json"))
v2 = json.load(open(f"{R}/results_v2.json")) if os.path.exists(f"{R}/results_v2.json") else mean
v2s = json.load(open(f"{R}/results_sum_v2.json")) if os.path.exists(f"{R}/results_sum_v2.json") else summ


def bars(ax, groups, series, colors, labels, errs=None, w=0.36):
    x = np.arange(len(groups))
    for k, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        off = (k - (len(series) - 1) / 2) * (w + 0.03)
        ax.bar(x + off, vals, w, color=c, label=lab, zorder=2)
        if errs and errs[k] is not None:
            lo, hi = errs[k]
            ax.errorbar(x + off, vals, yerr=[np.array(vals) - lo, hi - np.array(vals)], fmt="none", ecolor=INK2,
                        elinewidth=0.8, capsize=2, zorder=3)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


# 1. reproduction: ours vs paper (accuracy and RankC are different measures -> two panels, one axis each).
# Points, not bars: the differences are fractions of a point, so the axis cannot start at zero.
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
x = np.arange(len(MODELS))
for ax, key, paper, title in ((axs[0], "acc_avg", PAPER_ACC, "Average accuracy (%)"),
                              (axs[1], "rankc_avg", PAPER_RC, "Average RankC (%)")):
    o = np.array([mean["b17"][m]["orig"][key] for m in MODELS]) * 100
    ax.scatter(x - 0.13, [paper[m] for m in MODELS], marker="D", s=30, color=C1, label="Paper (Table 5)", zorder=3)
    ax.errorbar(x + 0.13, o[:, 0], yerr=[o[:, 0] - o[:, 1], o[:, 2] - o[:, 0]], fmt="o", color=C2, markersize=5.5,
                elinewidth=1.2, capsize=3, label="Ours (95% CI)", zorder=3)
    ax.set_xticks(x, [SHORT[m] for m in MODELS]); ax.set_xlim(-0.5, len(MODELS) - 0.5)
    ax.grid(axis="x", visible=False); ax.set_xlabel("BLOOM size")
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.margins(y=0.18)
axs[0].legend(loc="upper left", fontsize=8, handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(w_pad=2)
fig.savefig(f"{F}/fig1_reproduction.png"); plt.close(fig)

# 2. RankC vs overlap, BLOOM-3b, 136 pairs: paper's mean-CE score vs summed CE (small multiples, shared axes)
pairs = list(itertools.combinations(range(17), 2))
ov = [mean["overlap17"][f"{L17[i]}-{L17[j]}"][0] for i, j in pairs]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharex=True, sharey=True)
for ax, res, title in ((axs[0], mean, "Paper's score (mean CE)"), (axs[1], summ, "Summed CE")):
    mat = np.array(res["b17"]["bloom-3b"]["orig"]["rankc_matrix"]) * 100
    rc = [mat[i, j] for i, j in pairs]
    r = res["b17"]["bloom-3b"]["orig"]["corr_overlap"]["bmlama"][0]
    ax.scatter(ov, rc, s=14, color=C1, alpha=0.75, edgecolor="white", linewidth=0.4, zorder=2)
    b = np.polyfit(ov, rc, 1); xs = np.linspace(0, max(ov), 10)
    ax.plot(xs, np.polyval(b, xs), color=INK2, linewidth=1.2)
    ax.set_title(f"{title}: r = {r:.2f}", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("Subword overlap of the pair (BMLAMA text)")
axs[0].set_ylabel("RankC of the pair (%)")
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{F}/fig2_overlap.png"); plt.close(fig)

# 3. the script swap: delta RankC vs original-script Urdu, per target, BLOOM-3b, both scorings (v2 data)
T = ["en", "hi", "fa", "ar"]
TN = ["English", "Hindi", "Persian", "Arabic"]
VARS = (("ur_deva", "Urdu in Devanagari"), ("ur_latn", "Roman Urdu"))


def swap_panel(ax, d, names, w=0.36):
    ser, errs = [], []
    for v, _ in VARS:
        t3 = [d[f"{v}-{t}"]["delta_rankc"] for t in T]
        ser.append([x[0] * 100 for x in t3])
        errs.append((np.array([x[1] * 100 for x in t3]), np.array([x[2] * 100 for x in t3])))
    bars(ax, names, ser, [C1, C2], [n for _, n in VARS], errs, w=w)
    ax.axhline(0, color=INK2, linewidth=0.8)


fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
for ax, res, title in ((axs[0], v2, "Paper's score (mean CE)"), (axs[1], v2s, "Summed CE")):
    swap_panel(ax, res["b53"]["bloom-3b"], TN)
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("Compared with")
axs[0].set_ylabel("Δ RankC vs original-script Urdu (pp)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{F}/fig3_script_swap.png"); plt.close(fig)

# 3b. same, all four sizes, paper's score only (used on the slides)
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
for ax, m in zip(axs, MODELS):
    swap_panel(ax, v2["b53"][m], T, w=0.38)
    ax.set_title(f"BLOOM-{SHORT[m]}", fontsize=9.5, loc="left", color=INK)
axs[0].set_ylabel("Δ RankC vs original Urdu (pp)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09))
fig.tight_layout(w_pad=1)
fig.savefig(f"{F}/fig3b_script_swap_sizes.png"); plt.close(fig)

# 3c. all four sizes under both scores (report): rows = score, columns = size
fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.3), sharey=True, sharex=True)
for row, (res, lab) in enumerate(((v2, "Paper's score (mean CE)"), (v2s, "Summed CE"))):
    for ax, m in zip(axs[row], MODELS):
        swap_panel(ax, res["b53"][m], T, w=0.38)
        if row == 0:
            ax.set_title(f"BLOOM-{SHORT[m]}", fontsize=9.5, loc="left", color=INK)
    axs[row][0].set_ylabel(f"{lab}\nΔ RankC (pp)")
h, l = axs[0][0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.045))
fig.tight_layout(w_pad=1, h_pad=1.2)
fig.savefig(f"{F}/fig3c_script_swap_sizes_both.png"); plt.close(fig)

# 4. length bias: how often the top-ranked candidate is the longest, vs chance (BLOOM-3b)
rows = [r for r in (l.split() for l in open(f"{R}/length_bias_b17_bloom-3b.txt")) if r[0] in ("en", "fr", "es", "zh", "ru", "el")] + \
       [l.split() for l in open(f"{R}/length_bias_b53_bloom-3b.txt")][1:]
v2lb = [l.split() for l in open(f"{R}/length_bias_b53v2.txt")]
v2lb = {r[0]: r for r in v2lb[v2lb.index(["==", "bloom-3b"]) + 1:]}  # reviewed variants, BLOOM-3b
rows = [v2lb.get(r[0], r) for r in rows]
rows = [r for r in rows if r[0] in ("en", "fr", "es", "ru", "zh", "el", "hi", "ar", "fa", "ur", "ur_deva", "ur_latn")]
seen, rr = set(), []
for r in rows:
    if r[0] not in seen:
        seen.add(r[0]); rr.append(r)
fig, ax = plt.subplots(figsize=(7.0, 2.7))
bars(ax, [r[0].replace("ur_deva", "ur-Deva").replace("ur_latn", "ur-Latn") for r in rr], [[float(r[2]) * 100 for r in rr], [float(r[3]) * 100 for r in rr]], [C2, C1],
     ["Model's top answer is the longest candidate", "Expected if length did not matter"], w=0.38)
ax.set_ylabel("% of queries"); ax.set_ylim(0, 100); ax.tick_params(axis="x", labelsize=8)
ax.axvline(5.5, color=INK2, linewidth=0.8, linestyle=":")
ax.text(2.5, 93, "BMLAMA-17", ha="center", fontsize=8, color=INK2)
ax.text(8.5, 93, "BMLAMA-53", ha="center", fontsize=8, color=INK2)
ax.legend(fontsize=8.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(f"{F}/fig4_length_bias.png"); plt.close(fig)
print("figures written to", F)
