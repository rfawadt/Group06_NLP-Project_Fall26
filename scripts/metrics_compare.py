"""Proposal step 6: do the alternative consistency metrics agree with RankC across the 136 BMLAMA-17 pairs,
and does each of them also correlate with subword overlap?  -> outputs/results/metrics_compare.md

  python metrics_compare.py            # mean-CE (paper) and summed-CE rankings, BLOOM-560m and BLOOM-3b
"""
import itertools, json, os
import numpy as np
from scipy.stats import pearsonr, spearmanr
import analysis as A

res = json.load(open(f"{A.OUT}/results.json"))
pairs = list(itertools.combinations(A.L17, 2))
ov = np.array([res["overlap17"][f"{a}-{b}"][0] for a, b in pairs])
NAMES = ["rankc", "top1", "tau", "jsd_sim", "coverlap"]
md = ["# Alternative consistency metrics vs RankC (BMLAMA-17, fixed data, 136 pairs)\n",
      "Pearson r across language pairs. 'vs RankC' = does the metric order pairs like RankC; "
      "'vs overlap' = Pearson r with Voc(BMLAMA) overlap (paper Table 2).\n"]
for score in ("mean", "sum"):
    for m in ("bloom-560m", "bloom-3b"):
        runs = {l: A.Run(f"{A.RUNS}/b17fix/{m}/{l}.json", A.lengths("b17fix", l) if score == "sum" else None) for l in A.L17}
        vals = {k: [] for k in NAMES}
        for a, b in pairs:
            pr = A.pair_rows(runs[a], runs[b])
            for k in NAMES[:4]:
                vals[k].append(pr[k].mean())
            vals["coverlap"].append(A.coverlap(runs[a], runs[b]))
        md.append(f"\n## {m}, {'mean CE (paper)' if score == 'mean' else 'summed CE'}\n")
        md.append("| metric | mean over pairs | r vs RankC | Spearman vs RankC | r vs overlap (p) |\n|---|---|---|---|---|")
        for k in NAMES:
            v = np.array(vals[k])
            r_o = pearsonr(v, ov)
            md.append(f"| {k} | {v.mean()*100:.1f} | {pearsonr(v, vals['rankc'])[0]:.2f} | "
                      f"{spearmanr(v, vals['rankc'])[0]:.2f} | {r_o[0]:.2f} ({r_o[1]:.0e}) |")
open(f"{A.OUT}/metrics_compare.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
