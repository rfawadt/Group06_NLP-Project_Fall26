"""Extra report figures (fig5-fig9) + chance baselines, from outputs/results/*.json and runs/*/en.json. CPU only."""
import json, itertools
import numpy as np
import matplotlib.pyplot as plt
from figures import R, F, C1, C2, C3, INK, INK2, MODELS, SHORT, L17, mean, v2, v2s
from analysis import PAPER, ROOT

# chance baselines: random rankings. E|top_j(a) & top_j(b)| = j^2/n, so a query's expected RankC is sum_j w_j j/n.
def chance(ds):
    n = np.array([len(c) for c in json.load(open(f"{ROOT}/runs/{ds}/bloom-560m/en.json"))["cands"]])
    rc = []
    for k in n:
        w = np.exp(np.arange(k, 0, -1.0)); w /= w.sum()
        rc.append((w * np.arange(1, k + 1) / k).sum())
    return 100 * np.mean(rc), 100 * np.mean(1 / n)

CH = {ds: chance(ds) for ds in ("b17orig", "b53orig")}
for ds, (rc, acc) in CH.items():
    print(f"{ds}: random-ranking RankC {rc:.1f}%, chance accuracy {acc:.1f}%")
json.dump({ds: {"rankc": rc, "acc": acc} for ds, (rc, acc) in CH.items()}, open(f"{R}/chance.json", "w"), indent=1)

# 5. full 17x17 RankC matrix, BLOOM-3b (the paper's heatmap)
def heat_axes(ax):
    ax.set_xticks(range(17), L17); ax.set_yticks(range(17), L17); ax.grid(False)
    ax.tick_params(length=0, labelsize=8)
    for s_ in ax.spines.values():
        s_.set_visible(False)


mat = np.array(mean["b17"]["bloom-3b"]["orig"]["rankc_matrix"]) * 100
np.fill_diagonal(mat, np.nan)
fig, ax = plt.subplots(figsize=(5.0, 4.3))
im = ax.imshow(mat, cmap="Blues", vmin=CH["b17orig"][0], vmax=np.nanmax(mat))
heat_axes(ax)
for i, j in itertools.product(range(17), range(17)):
    if i != j:
        ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7.2,
                color="white" if mat[i, j] > 38 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("RankC (%)", color=INK2); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, length=2)
ax.set_title(f"Pairwise RankC (%). The colour scale starts at the random floor ({CH['b17orig'][0]:.1f}).",
             fontsize=8.5, loc="left", color=INK)
fig.tight_layout()
fig.savefig(f"{F}/fig5_rankc_heatmap.png"); plt.close(fig)

# 6. per-language accuracy, ours vs paper, 17 languages x 4 sizes
fig, ax = plt.subplots(figsize=(3.8, 3.6))
cols = dict(zip(MODELS, ["#a9c8ef", "#6fa3e3", C1, "#164a8a"]))
allv, cells = [], []
for m in MODELS:
    paper = [float(x) for x in PAPER[m][2].split()]
    ours = [mean["b17"][m]["orig"]["acc"][l] * 100 for l in L17]
    allv += paper + ours
    cells += [(o - p_, p_, o, l, m) for l, p_, o in zip(L17, paper, ours)]
    ax.scatter(paper, ours, s=18, color=cols[m], edgecolor="white", linewidth=0.4, label=SHORT[m], zorder=2)
lim = (min(allv) - 2, max(allv) + 2)
ax.plot(lim, lim, color=INK2, linewidth=0.8, linestyle="--", zorder=1)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Paper accuracy (%)"); ax.set_ylabel("Our accuracy (%)")
for d_, p_, o, l, m in sorted(cells)[:2]:  # the two largest shortfalls, labelled
    ax.annotate(f"{l}, {SHORT[m]}", (p_, o), xytext=(6, -9), textcoords="offset points", fontsize=7, color=INK2)
diff = np.array([c[0] for c in cells])
ax.set_title(f"68 language-size cells; median |difference| {np.median(abs(diff)):.1f} pp", fontsize=8.5, loc="left", color=INK)
ax.legend(title="BLOOM size", fontsize=7.5, title_fontsize=7.5, loc="upper left", handletextpad=0.2)
fig.tight_layout()
fig.savefig(f"{F}/fig6_per_language.png"); plt.close(fig)

# 7. size trend: accuracy grows, RankC barely does. Two panels, one measure each; lines labelled directly.
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
x = range(4)
for ax, key, ch, title in ((axs[0], "acc_avg", CH["b17orig"][1], "Average accuracy (%)"),
                           (axs[1], "rankc_avg", CH["b17orig"][0], "Average RankC (%)")):
    for res, c, lab in ((mean, C1, "Paper's score (mean CE)"), (json.load(open(f"{R}/results_sum.json")), C2, "Summed CE")):
        v = np.array([res["b17"][m]["orig"][key] for m in MODELS]) * 100
        ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.2, linewidth=0)
        ax.plot(x, v[:, 0], color=c, marker="o", markersize=4.5, linewidth=2, label=lab)
    ax.axhline(ch, color=INK2, linestyle=":", linewidth=1)
    ax.text(3.15, ch + 0.7, f"random ranking ({ch:.1f})", ha="right", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [SHORT[m] for m in MODELS]); ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("BLOOM size"); ax.set_xlim(-0.2, 3.2); ax.grid(axis="x", visible=False)
axs[0].set_ylim(8, 40)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{F}/fig7_size_trend.png"); plt.close(fig)

# 8. the hypothesis test: change in overlap vs change in RankC, all variant-target pairs and sizes
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
mk = {"en": "o", "hi": "s", "fa": "^", "ar": "D"}
full = {"en": "English", "hi": "Hindi", "fa": "Persian", "ar": "Arabic"}
for ax, res, title in ((axs[0], v2, "Paper's score (mean CE)"), (axs[1], v2s, "Summed CE")):
    # the four BLOOM sizes only (the LoRA-adapted 560m is reported separately), so r is over 32 points
    pts = [p for p in res["urdu_delta_corr"]["points"] if p[0] in MODELS]
    r = np.corrcoef([p[3] for p in pts], [p[4] for p in pts])[0, 1]
    for _, var, t, dov, drc in pts:
        ax.scatter(dov, drc * 100, s=26, marker=mk[t], color=C1 if var == "ur_deva" else C2, alpha=0.85,
                   edgecolor="white", linewidth=0.5, zorder=2)
    a = np.array([[p[3], p[4] * 100] for p in pts]); b = np.polyfit(a[:, 0], a[:, 1], 1)
    xs = np.linspace(a[:, 0].min(), a[:, 0].max(), 10); ax.plot(xs, np.polyval(b, xs), color=INK2, linewidth=1)
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_title(f"{title}: r = {r:.2f}", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("Δ subword overlap vs original Urdu")
axs[0].set_ylabel("Δ RankC vs original Urdu (pp)")
h = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ((C1, "Urdu in Devanagari"), (C2, "Roman Urdu"))]
h += [plt.Line2D([], [], marker=m, ls="", color=INK2, label="vs " + full[t]) for t, m in mk.items()]
fig.legend(handles=h, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=7.5, handletextpad=0.1, columnspacing=1.0)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{F}/fig8_delta_overlap.png"); plt.close(fig)

# 9. dataset fix: change in RankC per pair (fixed - original), BLOOM-3b, as a matrix (blue = lower, orange = higher)
from matplotlib.colors import LinearSegmentedColormap
d = (np.array(mean["b17"]["bloom-3b"]["fixed"]["rankc_matrix"]) - np.array(mean["b17"]["bloom-3b"]["orig"]["rankc_matrix"])) * 100
np.fill_diagonal(d, np.nan)
v = np.nanmax(abs(d))
fig, ax = plt.subplots(figsize=(5.0, 4.3))
im = ax.imshow(d, cmap=LinearSegmentedColormap.from_list("bo", [C1, "#ffffff", C2]), vmin=-v, vmax=v)
heat_axes(ax)
for i, j in itertools.product(range(17), range(17)):
    if i != j and abs(d[i, j]) >= 0.95:
        ax.text(j, i, f"{d[i, j]:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=6.8, color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("Δ RankC (pp), fixed − original", color=INK2)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=2)
ax.set_title("Change in pairwise RankC after the fix (cells with |Δ| ≥ 1 labelled)",
             fontsize=8.5, loc="left", color=INK)
fig.tight_layout()
fig.savefig(f"{F}/fig9_dataset_fix.png"); plt.close(fig)
print("wrote fig5-fig9")
