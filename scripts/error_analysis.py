"""Hand error analysis helper: where do the Urdu script variants change BLOOM's top-1 answer?

CPU only (saved probe outputs + tokenizer).   python scripts/error_analysis.py   (from the project root)
Prints overall stats for ALL disagreeing rows and (re)writes outputs/results/error_sample.tsv:
30 rows per variant, random.Random(0).sample over the sorted disagreeing row ids.
The hand-filled columns (cause, note) of an existing error_sample.tsv are kept.
"""
import csv, json, os, random, sys
from collections import Counter
import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from probe_fast import load

DATA, RUN, OUT = "data/BMLAMA53_fixed", "runs/b53fix/bloom-3b", "outputs/results/error_sample.tsv"
tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m")  # all BLOOM sizes share one tokenizer
R, S, T, L = {}, {}, {}, {}  # rows, scores, top-1 slot, token counts
for lang in ["ur", "ur_deva", "ur_latn", "hi", "en"]:
    R[lang] = load(f"{DATA}/{lang}.tsv")
    S[lang] = [np.array(s) for s in json.load(open(f"{RUN}/{lang}.json"))["scores"]]
    T[lang] = [int(s.argmin()) for s in S[lang]]
    ids = tok(["<s>" + p.replace("<mask>", c) for p, _, cs in R[lang] for c in cs])["input_ids"]
    it = iter(len(x) - 1 for x in ids)  # same count as length_bias.py
    L[lang] = [np.array([next(it) for _ in cs]) for _, _, cs in R[lang]]
gold = [cs.index(g[0]) for _, g, cs in R["ur"]]
longest = lambda lang, i, slot: bool(L[lang][i][slot] == L[lang][i].max())
gap = lambda lang, i: float(np.diff(np.sort(S[lang][i])[:2])[0])  # CE gap between rank 1 and rank 2

old = {}
if os.path.exists(OUT):
    old = {(r["variant"], r["row"]): r for r in csv.DictReader(open(OUT, encoding="utf-8"), delimiter="\t")}
out = []
for var, ref in [("ur_deva", "hi"), ("ur_latn", "en")]:
    D = [i for i in range(len(gold)) if T["ur"][i] != T[var][i]]
    n = len(D)
    pct = lambda f: f"{sum(map(f, D))}/{n} = {sum(map(f, D)) / n:.1%}"
    print(f"\n== ur vs {var}: top-1 slot differs in {n}/{len(gold)} rows ({n / len(gold):.1%})")
    print("  ur top-1 is (one of) the longest in ur     :", pct(lambda i: longest("ur", i, T["ur"][i])))
    print("  variant top-1 is longest in the variant    :", pct(lambda i: longest(var, i, T[var][i])))
    print("  ur top-1 slot is longest in the variant    :", pct(lambda i: longest(var, i, T["ur"][i])))
    print("  chance of longest (variant, these rows)    :", f"{np.mean([(L[var][i] == L[var][i].max()).mean() for i in D]):.1%}")
    print("  variant top-1 gained tokens rel. to ur top-1:", pct(lambda i: (L[var][i] - L["ur"][i])[T[var][i]] > (L[var][i] - L["ur"][i])[T["ur"][i]]))
    print(f"  variant top-1 == {ref} top-1                   :", pct(lambda i: T[var][i] == T[ref][i]))
    print(f"  ur top-1 == {ref} top-1                        :", pct(lambda i: T["ur"][i] == T[ref][i]))
    print(f"  chance of agreeing (1/#cands)              : {np.mean([1 / len(R['ur'][i][2]) for i in D]):.1%}")
    g, l = sum(T[var][i] == gold[i] for i in D), sum(T["ur"][i] == gold[i] for i in D)
    print(f"  correct gained {g}, lost {l}, net {g - l:+d}; neither correct in {n - g - l}")
    V = [i for i in D if L[var][i].min() < L[var][i].max()]  # rows where length can matter at all
    print(f"  rows with unequal token counts in variant: {len(V)}; there variant top-1 longest "
          f"{np.mean([longest(var, i, T[var][i]) for i in V]):.1%} vs chance {np.mean([(L[var][i] == L[var][i].max()).mean() for i in V]):.1%}")
    refset = {c for _, _, cs in R[ref] for c in cs}  # spellings that exist verbatim in the shared-script language
    inref = lambda i, slot: R[var][i][2][slot] in refset
    print(f"  spelled exactly as a {ref} candidate: variant top-1", pct(lambda i: inref(i, T[var][i])), "| ur top-1 slot", pct(lambda i: inref(i, T["ur"][i])),
          f"| all candidates {np.mean([inref(i, k) for i in D for k in range(len(R[var][i][2]))]):.1%}")
    B = [i for i in D if T[var][i] == T[ref][i]]
    print(f"  of the {len(B)} rows matching {ref}: top-1 is longest in both {np.mean([longest(var, i, T[var][i]) and longest(ref, i, T[ref][i]) for i in B]):.1%},"
          f" same string {np.mean([R[var][i][2][T[var][i]] == R[ref][i][2][T[ref][i]] for i in B]):.1%}, gold {np.mean([T[var][i] == gold[i] for i in B]):.1%}")
    win = Counter(R[var][i][2][T[var][i]] for i in D)
    lose, seen = Counter(R[var][i][2][T["ur"][i]] for i in D), Counter(c for i in D for c in R[var][i][2])
    print("  biggest winners (top-1 in variant - top-1 in ur / times offered):",
          ", ".join(f"{c} +{win[c] - lose[c]}/{seen[c]}" for c in sorted(win, key=lambda c: lose[c] - win[c])[:12]))
    print("  biggest losers:", ", ".join(f"{c} {win[c] - lose[c]}/{seen[c]}" for c in sorted(lose, key=lambda c: win[c] - lose[c])[:12]))
    print("  near-ties: variant gap<0.05", pct(lambda i: gap(var, i) < 0.05), "| ur gap<0.05", pct(lambda i: gap("ur", i) < 0.05))
    for i in sorted(random.Random(0).sample(D, 30)):
        a, b, c = T["ur"][i], T[var][i], T[ref][i]
        cell = lambda lang: " | ".join(f"{x} [{t}t {s:.2f}]" for x, t, s in zip(R[lang][i][2], L[lang][i], S[lang][i]))
        o = old.get((var, str(i)), {})
        out.append(dict(
            variant=var, row=i, n_cands=len(R["ur"][i][2]), prompt_ur=R["ur"][i][0], prompt_var=R[var][i][0],
            prompt_ref=R[ref][i][0], gold=f"{R['ur'][i][2][gold[i]]} / {R[var][i][2][gold[i]]}",
            ur_top1=R["ur"][i][2][a], var_top1=R[var][i][2][b], var_top1_in_ur=R["ur"][i][2][b],
            ref_lang=ref, ref_top1=R[ref][i][2][c], var_eq_ref=int(b == c),
            ur_top1_longest=int(longest("ur", i, a)), var_top1_longest=int(longest(var, i, b)),
            ur_gap=round(gap("ur", i), 3), var_gap=round(gap(var, i), 3),
            effect="correct" if b == gold[i] else "incorrect" if a == gold[i] else "neither",
            cause=o.get("cause", ""), note=o.get("note", ""),
            cands_ur=cell("ur"), cands_var=cell(var), cands_ref=cell(ref)))
with open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader()
    w.writerows(out)
print(f"\nwrote {OUT} ({len(out)} rows)")
