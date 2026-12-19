"""LoRA (Urdu Wikipedia) vs base BLOOM-560m: accuracy and RankC of every Urdu version against en/hi/fa/ar, paired
bootstrap over queries. Reviewed (v2) variants, comma-affected rows dropped (v2_keep). SCORE=mean|sum|a0.35."""
import os, json
os.environ["V2"] = "1"
import numpy as np
import analysis as A

M0, M1 = "bloom-560m", "bloom-560m-lora-ur"
T, V = ["en", "hi", "fa", "ar"], ["ur", "ur_deva", "ur_latn"]
def runs(m):
    r = A.load_set("b53fix", m, T + ["ur"]); r.update(A.load_set("b53v2", m, ["ur_deva", "ur_latn"]))
    km = A.v2_keep()
    for x in r.values(): x.keep(km)
    return r
b, l = runs(M0), runs(M1)
N = len(b["en"].n); idx = np.random.default_rng(0).integers(0, N, (A.B, N))
def ci(x):
    m = x.mean(); s = x[idx].mean(1); return [m * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100]
out = {"score": A.SCORE, "n": int(N), "acc": {}, "rankc": {}}
lines = [f"# LoRA vs base BLOOM-560m ({A.SCORE} score, {N} queries, v2 variants)\n",
         "| | base | LoRA | Δ [95% CI] |", "|---|---|---|---|"]
for k in T + V:
    d = ci(l[k].correct.astype(float) - b[k].correct.astype(float))
    out["acc"][k] = {"base": b[k].correct.mean() * 100, "lora": l[k].correct.mean() * 100, "delta": d}
    lines.append(f"| acc {k} | {out['acc'][k]['base']:.1f} | {out['acc'][k]['lora']:.1f} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] |")
for v in V:
    for t in T:
        rb, rl = A.rankc_rows(b[v], b[t]), A.rankc_rows(l[v], l[t])
        d = ci(rl - rb)
        out["rankc"][f"{v}-{t}"] = {"base": rb.mean() * 100, "lora": rl.mean() * 100, "delta": d}
        lines.append(f"| RankC {v}–{t} | {rb.mean()*100:.1f} | {rl.mean()*100:.1f} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] |")
sfx = "" if A.SCORE == "mean" else "_" + A.SCORE
open(f"{A.ROOT}/outputs/results/lora_compare{sfx}.md", "w").write("\n".join(lines) + "\n")
json.dump(out, open(f"{A.ROOT}/outputs/results/lora_compare{sfx}.json", "w"), indent=1)
print("\n".join(lines))
