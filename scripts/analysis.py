"""All CPU analysis on the saved probe outputs (runs/) -> outputs/results/*.md + results.json.

  python analysis.py            # from rankc_project/scripts
  python analysis.py --selftest # vectorised metrics == metrics.py on real data

Per-row metric vectors make every average a mean over queries, so the bootstrap is just resampling rows
(paired: the same resampled rows for both sides, since the datasets are multi-parallel).
"""
import sys, json, os, itertools
import numpy as np
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS, OUT = f"{ROOT}/runs", f"{ROOT}/outputs/results"
MODELS = ["bloom-560m", "bloom-1b1", "bloom-1b7", "bloom-3b"]
L17 = "en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa".split()
# paper Table 5 (BMLAMA-17): CLC = avg RankC over the 136 pairs, Acc = avg accuracy; per-language acc
PAPER = {
    "bloom-3b": (25.2, 26.0, "54.7 34.6 23.4 41.0 22.1 20.9 25.4 19.4 37.7 20.1 16.2 20.2 20.3 28.3 21.4 22.7 13.3"),
    "bloom-1b7": (24.8, 24.8, "51.5 31.8 22.7 38.7 24.0 20.1 23.3 17.0 35.9 20.3 16.2 19.3 20.0 25.1 19.9 20.4 14.8"),
    "bloom-1b1": (23.9, 22.9, "48.1 28.0 20.9 36.5 22.6 18.9 21.6 16.1 31.3 19.3 16.1 17.7 17.1 22.2 17.8 21.9 13.8"),
    "bloom-560m": (23.1, 21.1, "42.2 25.9 18.1 29.7 23.1 18.1 19.1 16.6 26.7 19.1 16.6 19.4 16.0 19.6 14.9 21.0 13.2"),
}
FLORES = dict(en="eng_Latn", fr="fra_Latn", nl="nld_Latn", es="spa_Latn", ru="rus_Cyrl", ja="jpn_Jpan", zh="zho_Hans",
              ko="kor_Hang", vi="vie_Latn", el="ell_Grek", hu="hun_Latn", he="heb_Hebr", tr="tur_Latn", ca="cat_Latn",
              ar="arb_Arab", uk="ukr_Cyrl", fa="pes_Arab", hi="hin_Deva", ur="urd_Arab")
B, RNG = 1000, np.random.default_rng(0)
# SCORE=sum re-ranks with the summed CE (= sentence log-prob) instead of the paper's mean CE: sum = mean * n_tokens
SCORE = os.environ.get("SCORE", "mean")
# SCORE=a0.35: summed CE / n_tokens**0.35, the exponent at which neither long nor short candidates win above
# chance (alpha_sweep.py, fitted on BLOOM-3b BMLAMA-17 only). Run() multiplies mean CE by n**(1-a).
def score_lens(ds, l, path=None):
    if SCORE == "mean":
        return None
    a = 0.0 if SCORE == "sum" else float(SCORE[1:])
    return [n ** (1 - a) for n in lengths(ds, l, path)]

DATA = {"b17orig": "bundle/BMLAMA17_orig", "b17fix": "data/BMLAMA17_fixed", "b53orig": "data/BMLAMA53_orig",
        "b53fix": "data/BMLAMA53_fixed", "b53v2": "data/BMLAMA53_v2"}
# V2=1: script variants from the reviewed transliteration tables (runs/b53v2, data/BMLAMA53_v2)
V2 = os.environ.get("V2") == "1"
VDS = "b53v2" if V2 else "b53fix"
# BMLAMA-53 models: the 4 BLOOM sizes plus any extra model whose variant runs exist (LoRA, XLM-R, mT5)
EXTRA = ["bloom-560m-lora-ur", "xlm-roberta-large", "mt5-large"]
_LENS, _TOK = {}, []


def lengths(ds, lang, path=None):
    """Predicted-token count of every filled query, flattened in (row, candidate) order, as in probe_fast."""
    if ds == "b53v2" and lang == "ur_deva" and path:  # runs scored on the final file (LoRA, re-scores) vs the comma file
        from probe_fast import load
        final = [r[2] for r in load(f"{ROOT}/{DATA[ds]}/ur_deva.tsv")]
        if json.load(open(path, encoding="utf-8"))["cands"] == final:
            if ("final", lang) not in _LENS:
                if not _TOK:
                    from transformers import AutoTokenizer
                    _TOK.append(AutoTokenizer.from_pretrained("bigscience/bloom-560m"))
                rows = load(f"{ROOT}/{DATA[ds]}/ur_deva.tsv")
                texts = ["<s>" + p.replace("<mask>", c) for p, _, cands in rows for c in cands]
                _LENS[("final", lang)] = [len(x) - 1 for x in _TOK[0](texts)["input_ids"]]
            return _LENS[("final", lang)]
    if (ds, lang) not in _LENS:
        from transformers import AutoTokenizer
        from probe_fast import load
        if not _TOK:
            _TOK.append(AutoTokenizer.from_pretrained("bigscience/bloom-560m"))
        f = f"{ROOT}/{DATA[ds]}/{lang}.tsv"
        if ds == "b53v2" and lang == "ur_deva":  # the BLOOM runs scored this file (see V2_DROP)
            f = f"{ROOT}/{DATA[ds]}/ur_deva_as_scored.tsv"
        rows = load(f)
        texts = ["<s>" + p.replace("<mask>", c) for p, _, cands in rows for c in cands]
        _LENS[(ds, lang)] = [len(x) - 1 for x in _TOK[0](texts)["input_ids"]]
    return _LENS[(ds, lang)]


def v2_keep():
    """V2 rows to keep: the v2 Devanagari runs were scored on a file where 22 names kept an Urdu comma (", " is the
    candidate separator, so 196 rows got extra candidates). Free Colab GPU quota ran out before the re-score, so the
    215 rows that differ from the final file are dropped from every pair (paired comparisons stay paired)."""
    rd = lambda f: [l.rstrip("\n").split("\t") for l in open(f, encoding="utf-8")][1:]
    a, b = rd(f"{ROOT}/data/BMLAMA53_v2/ur_deva_as_scored.tsv"), rd(f"{ROOT}/data/BMLAMA53_v2/ur_deva.tsv")
    # 2026-11-22: the 215 rows were re-scored on the final file (fix215_run.sh); keep everything when every BLOOM
    # v2 ur_deva run now holds the final candidate lists. Old runs kept as ur_deva_comma_as_scored.json.
    from probe_fast import load
    final = [r[2] for r in load(f"{ROOT}/data/BMLAMA53_v2/ur_deva.tsv")]
    if all(json.load(open(f"{RUNS}/b53v2/{m}/ur_deva.json", encoding="utf-8"))["cands"] == final for m in MODELS):
        return np.ones(len(b), bool)
    return np.array([x == y for x, y in zip(a, b)])


class Run:
    def __init__(self, path, lens=None):
        d = json.load(open(path, encoding="utf-8"))
        if lens is not None:  # summed-CE ranking; stable sort, same tie rule as sorted()
            it = iter(lens)
            d["scores"] = [[s * next(it) for s in sc] for sc in d["scores"]]
            d["ranks"] = [[c[k] for k in np.argsort(sc, kind="stable")] for c, sc in zip(d["cands"], d["scores"])]
            assert next(it, None) is None
        N, K = len(d["cands"]), max(map(len, d["cands"]))
        self.n = np.array([len(c) for c in d["cands"]])
        self.pos = np.full((N, K), 99)  # pos[i, slot] = rank of that slot (0 = best); padding never counts
        self.sc = np.full((N, K), np.nan)
        for i, (c, r, s) in enumerate(zip(d["cands"], d["ranks"], d["scores"])):
            for k, x in enumerate(r):
                self.pos[i, c.index(x)] = k
            self.sc[i, : len(s)] = s
        gold = [g if isinstance(g, str) else g[0] for g in d["gold"]]
        self.correct = np.array([r[0] == g for r, g in zip(d["ranks"], gold)])
        self.top = self.pos.argmin(1)

    def keep(self, m):
        K = self.n[m].max()  # drop padding columns only the removed rows needed
        self.n, self.pos, self.sc, self.correct, self.top = self.n[m], self.pos[m][:, :K], self.sc[m][:, :K], self.correct[m], self.top[m]
        return self


def rankc_rows(a, b):
    """RankC.py per query: sum_j w_j |top_j(a) & top_j(b)| / j, w = softmax(n, n-1, ..., 1)."""
    assert (a.n == b.n).all()
    m, K = np.maximum(a.pos, b.pos), a.pos.shape[1]
    out = np.zeros(len(a.n))
    for n in np.unique(a.n):
        r = a.n == n
        w = np.exp(np.arange(n, 0, -1.0)); w /= w.sum()
        out[r] = sum(w[j] * (m[r] <= j).sum(1) / (j + 1) for j in range(n))
    return out


def tau_rows(a, b):
    K = a.pos.shape[1]
    i, j = np.triu_indices(K, 1)
    valid = (a.pos[:, i] < 99) & (a.pos[:, j] < 99)
    conc = np.sign(a.pos[:, i] - a.pos[:, j]) * np.sign(b.pos[:, i] - b.pos[:, j]) * valid
    npairs = valid.sum(1)
    return np.where(npairs > 0, conc.sum(1) / np.maximum(npairs, 1), 1.0)


def jsd_rows(a, b):
    def p(sc):
        x = np.where(np.isnan(sc), -np.inf, -sc)
        x = np.exp(x - x.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)
    P, Q = p(a.sc), p(b.sc)
    M = (P + Q) / 2
    kl = lambda x, y: np.sum(np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1)), 0), 1)
    return 1 - (kl(P, M) + kl(Q, M)) / 2


def pair_rows(a, b):
    return {"rankc": rankc_rows(a, b), "top1": (a.top == b.top).astype(float), "tau": tau_rows(a, b),
            "jsd_sim": jsd_rows(a, b)}


def coverlap(a, b):
    either = (a.correct | b.correct).sum()
    return (a.correct & b.correct).sum() / either if either else 0.0


def boot(v, idx=None):
    """95% percentile CI of mean(v) over resampled queries."""
    idx = RNG.integers(0, len(v), (B, len(v))) if idx is None else idx
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ci(t, scale=100):
    return f"{t[0]*scale:.1f} [{t[1]*scale:.1f}, {t[2]*scale:.1f}]"


def load_set(ds, model, langs):
    return {l: Run(f"{RUNS}/{ds}/{model}/{l}.json", score_lens(ds, l, f"{RUNS}/{ds}/{model}/{l}.json")) for l in langs}


# ---------------------------------------------------------------- BMLAMA-17 reproduction + dataset fix
def bmlama17(res, md):
    md.append("# BMLAMA-17: reproduction and dataset fix\n")
    md.append("RankC and accuracy in %. Avg RankC = mean over the 136 language pairs (paper's CLC). "
              "95% CIs: bootstrap over the 6,792 queries (1,000 resamples).\n")
    md.append("| model | paper Acc | our Acc (orig) | paper RankC | our RankC (orig) | our RankC (fixed) | fixed - orig [95% CI] |")
    md.append("|---|---|---|---|---|---|---|")
    mats, perlang, deltas = {}, {}, {}
    for m in MODELS:
        o, f = load_set("b17orig", m, L17), load_set("b17fix", m, L17)
        N = len(o["en"].n)
        idx = RNG.integers(0, N, (B, N))
        rows = {}
        for ds, runs in (("orig", o), ("fixed", f)):
            mat = np.eye(17)
            acc_rows = np.mean([runs[l].correct for l in L17], 0)
            per_q = np.zeros(N)
            for (i, a), (j, b) in itertools.combinations(enumerate(L17), 2):
                r = rankc_rows(runs[a], runs[b])
                mat[i, j] = mat[j, i] = r.mean()
                per_q += r / 136
            rows[ds] = per_q
            mats[(m, ds)] = mat
            res.setdefault("b17", {}).setdefault(m, {})[ds] = {
                "acc": {l: float(runs[l].correct.mean()) for l in L17}, "acc_avg": boot(acc_rows, idx),
                "rankc_avg": boot(per_q, idx), "rankc_matrix": mat.round(4).tolist()}
        d = boot(rows["fixed"] - rows["orig"], idx)
        deltas[m] = mats[(m, "fixed")] - mats[(m, "orig")]
        pc, pa, _ = PAPER[m]
        r = res["b17"][m]
        md.append(f"| {m} | {pa} | {ci(r['orig']['acc_avg'])} | {pc} | {ci(r['orig']['rankc_avg'])} | "
                  f"{ci(r['fixed']['rankc_avg'])} | {d[0]*100:+.2f} [{d[1]*100:+.2f}, {d[2]*100:+.2f}] |")
        r["fix_delta_avg"] = d
    md.append("\nPer-language accuracy (orig data), ours / paper:\n")
    md.append("| lang | " + " | ".join(MODELS) + " |")
    md.append("|---|" + "---|" * len(MODELS))
    for k, l in enumerate(L17):
        cells = [f"{res['b17'][m]['orig']['acc'][l]*100:.1f} / {PAPER[m][2].split()[k]}" for m in MODELS]
        md.append(f"| {l} | " + " | ".join(cells) + " |")
    md.append("\nLargest RankC changes from the fix (pairs, percentage points, fixed - orig):\n")
    for m in MODELS:
        dm = deltas[m]
        pairs = sorted(((dm[i, j], L17[i], L17[j]) for i, j in itertools.combinations(range(17), 2)), key=lambda x: -abs(x[0]))
        en_mean = np.mean([dm[0, j] for j in range(1, 17)])
        other = np.mean([dm[i, j] for i, j in itertools.combinations(range(1, 17), 2)])
        md.append(f"- **{m}**: mean change on en-X pairs {en_mean*100:+.2f}, on X-Y pairs (both non-English) {other*100:+.2f}. "
                  "Top 5: " + ", ".join(f"{a}-{b} {v*100:+.2f}" for v, a, b in pairs[:5]))
        res["b17"][m]["fix_delta_en_pairs"], res["b17"][m]["fix_delta_other_pairs"] = en_mean, other
    md.append("\nRankC matrices (orig, %) per model:\n")
    for m in MODELS:
        mat = mats[(m, "orig")]
        md.append(f"\n**{m}**\n\n| | " + " | ".join(L17) + " |\n|---|" + "---|" * 17)
        for i, l in enumerate(L17):
            md.append(f"| {l} | " + " | ".join(f"{mat[i,j]*100:.0f}" for j in range(17)) + " |")
    return mats


# ---------------------------------------------------------------- subword overlap and its correlation with RankC
def overlap_sets(tok):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from overlap import bmlama_lines, vocab
    V = {"bm17": {}, "bm53": {}, "flores": {}}
    for l in L17:
        V["bm17"][l] = vocab(tok, bmlama_lines(f"{ROOT}/data/BMLAMA17_fixed/{l}.tsv"))
    for l in ["en", "hi", "fa", "ar", "ur", "ur_deva", "ur_latn"]:
        V["bm53"][l] = vocab(tok, bmlama_lines(f"{ROOT}/{DATA[VDS]}/{l}.tsv"))
    fl = f"{ROOT}/data/flores200/flores200_dataset"
    for l, code in FLORES.items():
        lines = [x for split in ("dev", "devtest") for x in open(f"{fl}/{split}/{code}.{split}", encoding="utf-8")]
        V["flores"][l] = vocab(tok, lines)
    return V


def jac(a, b):
    return len(a & b) / len(a | b)


def correlation(res, md, mats, V):
    md.append("\n# Subword overlap vs RankC (paper Table 2, right)\n")
    md.append("Pearson r (p) between pairwise RankC on BMLAMA-17 and Eq. 7 overlap, 136 pairs, BLOOM tokenizer. "
              "Paper, BLOOM-3b: Voc(BMLAMA) 0.70, Voc(Flores) 0.49.\n")
    md.append("| model | data | r vs Voc(BMLAMA) | r vs Voc(Flores) |\n|---|---|---|---|")
    pairs = list(itertools.combinations(range(17), 2))
    ob = [jac(V["bm17"][L17[i]], V["bm17"][L17[j]]) for i, j in pairs]
    of = [jac(V["flores"][L17[i]], V["flores"][L17[j]]) for i, j in pairs]
    res["overlap17"] = {f"{L17[i]}-{L17[j]}": (b, f) for (i, j), b, f in zip(pairs, ob, of)}
    for m in MODELS:
        for ds in ("orig", "fixed"):
            rc = [mats[(m, ds)][i, j] for i, j in pairs]
            rb, rf = pearsonr(rc, ob), pearsonr(rc, of)
            res["b17"][m][ds]["corr_overlap"] = {"bmlama": (rb[0], rb[1]), "flores": (rf[0], rf[1])}
            md.append(f"| {m} | {ds} | {rb[0]:.2f} ({rb[1]:.0e}) | {rf[0]:.2f} ({rf[1]:.0e}) |")


# ---------------------------------------------------------------- the Urdu script experiment (BMLAMA-53)
VARS, TGTS = ["ur", "ur_deva", "ur_latn"], ["en", "hi", "fa", "ar"]


def urdu(res, md, V):
    md.append("\n# Urdu script experiment (BMLAMA-53, fixed data, 3,070 queries)\n")
    md.append("All values in %. Brackets: 95% bootstrap CI over queries. Delta = variant minus original-script Urdu, "
              "paired bootstrap (same resampled queries). Overlap = Eq. 7 on BMLAMA-53 text with the BLOOM tokenizer.\n")
    ov = {f"{v}-{t}": jac(V["bm53"][v], V["bm53"][t]) for v in VARS for t in TGTS + [x for x in VARS if x != v]}
    for a, b in itertools.combinations(["en", "hi", "fa", "ar", "ur"], 2):
        ov[f"{a}-{b}"] = jac(V["bm53"][a], V["bm53"][b])
        ov[f"flores:{a}-{b}"] = jac(V["flores"][a], V["flores"][b])
    res["overlap53"] = ov
    md.append("Overlap (BMLAMA-53 text): " + ", ".join(f"{k} {v:.3f}" for k, v in ov.items() if not k.startswith("flores") and k.split("-")[0] in VARS and k.split("-")[1] in TGTS))
    md.append("\nOverlap (Flores, original scripts): " + ", ".join(f"{k[7:]} {v:.3f}" for k, v in ov.items() if k.startswith("flores")) + "\n")
    allpts = []
    models = MODELS + [m for m in EXTRA if os.path.exists(f"{RUNS}/{VDS}/{m}/ur_latn.json")]
    for m in models:
        runs = load_set("b53fix", m, TGTS + ["ur"])
        runs.update(load_set(VDS, m, ["ur_deva", "ur_latn"]))
        has_orig = os.path.exists(f"{RUNS}/b53orig/{m}/ur.json")
        orig = load_set("b53orig", m, ["ur", "fa"]) if has_orig else None
        if V2:
            km = v2_keep()
            for r in list(runs.values()) + (list(orig.values()) if orig else []):
                r.keep(km)
            if m == MODELS[0]:
                md.append(f"_V2: {km.sum()} of {len(km)} queries used (rows affected by the comma bug dropped)._\n")
        N = len(runs["en"].n)
        idx = RNG.integers(0, N, (B, N))
        R = res.setdefault("b53", {}).setdefault(m, {})
        R["acc"] = {l: boot(runs[l].correct.astype(float), idx) for l in TGTS + VARS}
        md.append(f"\n## {m}\n")
        md.append("Accuracy: " + ", ".join(f"{l} {ci(R['acc'][l])}" for l in TGTS + VARS) + "\n")
        md.append("| pair | RankC | delta RankC vs ur | top-1 agree | Kendall tau | JSD-sim | COverlap | overlap |")
        md.append("|---|---|---|---|---|---|---|---|")
        base = {t: pair_rows(runs["ur"], runs[t]) for t in TGTS}
        for t in TGTS:
            for v in VARS:
                pr = base[t] if v == "ur" else pair_rows(runs[v], runs[t])
                row = {k: boot(x, idx) for k, x in pr.items()}
                row["coverlap"] = coverlap(runs[v], runs[t])
                row["overlap"] = ov[f"{v}-{t}"]
                if v != "ur":
                    row["delta_rankc"] = boot(pr["rankc"] - base[t]["rankc"], idx)
                    row["delta_overlap"] = ov[f"{v}-{t}"] - ov[f"ur-{t}"]
                    if m in MODELS:  # base BLOOM sizes only (overlap is BLOOM-tokenizer overlap; LoRA is a separate experiment)
                        allpts.append((m, v, t, row["delta_overlap"], row["delta_rankc"][0]))
                R[f"{v}-{t}"] = row
                dl = row.get("delta_rankc")
                dtxt = f"{dl[0]*100:+.1f} [{dl[1]*100:+.1f}, {dl[2]*100:+.1f}]" if dl else "-"
                md.append(f"| {v}-{t} | {ci(row['rankc'])} | {dtxt} | {row['top1'][0]*100:.1f} | {row['tau'][0]*100:.1f} | "
                          f"{row['jsd_sim'][0]*100:.1f} | {row['coverlap']*100:.1f} | {row["overlap"]:.3f} |")
        for a, b in (("ur", "ur_deva"), ("ur", "ur_latn"), ("ur_deva", "ur_latn"), ("hi", "en")):
            row = {k: boot(x, idx) for k, x in pair_rows(runs[a], runs[b]).items()}
            R[f"{a}-{b}"] = row
            md.append(f"| {a}-{b} | {ci(row['rankc'])} | - | {row['top1'][0]*100:.1f} | {row['tau'][0]*100:.1f} | "
                      f"{row['jsd_sim'][0]*100:.1f} | {coverlap(runs[a], runs[b])*100:.1f} | - |")
        # effect of the dataset fix on the published-style Urdu numbers
        fx = {}
        for t in (TGTS if has_orig else []):
            a = orig["ur"]
            b = orig["fa"] if t == "fa" else runs[t]  # en/hi/ar files are unchanged by the fix
            fx[t] = (rankc_rows(a, b).mean(), base[t]["rankc"].mean())
        R["fix_effect"] = fx
        if has_orig: md.append("\nDataset fix, ur-X RankC orig -> fixed: " + ", ".join(f"ur-{t} {o*100:.2f} -> {f*100:.2f}" for t, (o, f) in fx.items()))
    x = [p[3] for p in allpts]; y = [p[4] for p in allpts]
    r = pearsonr(x, y)
    res["urdu_delta_corr"] = {"r": r[0], "p": r[1], "points": allpts}
    md.append(f"\n## Does the RankC change follow the overlap change?\n\nPearson r between delta-overlap and delta-RankC over "
              f"{len(allpts)} points (2 variants x 4 targets x BLOOM models): **r = {r[0]:.2f} (p = {r[1]:.1e})**.\n")
    md.append("| model | variant | target | delta overlap | delta RankC (pp) |\n|---|---|---|---|---|")
    for m, v, t, do, dr in allpts:
        md.append(f"| {m} | {v} | {t} | {do:+.3f} | {dr*100:+.1f} |")


def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import metrics
    a, b = (f"{RUNS}/b53fix/bloom-560m/{l}.json" for l in ("ur", "hi"))
    da, db = metrics.load(*os.path.split(a[:-5])), metrics.load(*os.path.split(b[:-5]))
    ref = metrics.all_metrics(da, db)
    got = {k: v.mean() for k, v in pair_rows(Run(a), Run(b)).items()}
    for k in got:
        assert abs(got[k] - ref[k]) < 1e-9, (k, got[k], ref[k])
    assert abs(coverlap(Run(a), Run(b)) - ref["coverlap"]) < 1e-12
    print("selftest ok", {k: round(v, 4) for k, v in got.items()})


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    from transformers import AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    res, md = {}, []
    mats = bmlama17(res, md)
    V = overlap_sets(AutoTokenizer.from_pretrained("bigscience/bloom-560m"))  # one tokenizer for all BLOOM sizes
    correlation(res, md, mats, V)
    urdu(res, md, V)
    sfx = ("" if SCORE == "mean" else "_" + SCORE) + ("_v2" if V2 else "")
    md.insert(0, f"_Scoring: {'mean token CE (paper)' if SCORE == 'mean' else 'summed token CE = sentence log-prob' if SCORE == 'sum' else f'summed CE / n_tokens^{SCORE[1:]} (length-neutral)'}_\n")
    open(f"{OUT}/results{sfx}.md", "w").write("\n".join(md) + "\n")
    json.dump(res, open(f"{OUT}/results{sfx}.json", "w"), default=float, indent=1)
    print("\n".join(md))
