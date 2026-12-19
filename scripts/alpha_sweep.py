"""Pick a length-normalisation exponent from the saved scores: score_a = summed CE / n_tokens**a
(a=1 is the paper's mean CE, a=0 the summed CE). For each a, measure how often the top answer is the
longest / shortest candidate above chance, BLOOM-3b, BMLAMA-17 original. CPU only."""
import json, os
import numpy as np
from transformers import AutoTokenizer
from probe_fast import load
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m")
A = [0, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0]
acc = {a: [0.0, 0.0, 0.0] for a in A}  # longest-excess, shortest-excess, accuracy, summed over languages
L17 = "en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa".split()
for lang in L17:
    rows = load(f"{ROOT}/bundle/BMLAMA17_orig/{lang}.tsv"); d = json.load(open(f"{ROOT}/runs/b17orig/bloom-3b/{lang}.json"))
    lens = [len(x) - 1 for x in tok(["<s>" + p.replace("<mask>", c) for p, _, cs in rows for c in cs])["input_ids"]]
    k = 0; per = {a: [0, 0, 0, 0] for a in A}; m = 0; chl = chs = 0.0
    for (p, gold, cs), sc in zip(rows, d["scores"]):
        n = len(cs); L = np.array(lens[k:k + n], float); s = np.array(sc); k += n
        if gold[0] not in cs: continue
        m += 1; lo, sh = L == L.max(), L == L.min(); chl += lo.mean(); chs += sh.mean()
        for a in A:
            t = np.argmin(s * L ** (1 - a))
            per[a][0] += lo[t]; per[a][1] += sh[t]; per[a][2] += cs[t] == gold[0]
    for a in A:
        acc[a][0] += (per[a][0] - chl) / m / len(L17); acc[a][1] += (per[a][1] - chs) / m / len(L17); acc[a][2] += per[a][2] / m / len(L17)
print("a     top=longest-chance  top=shortest-chance  accuracy   (avg over 17 languages, BLOOM-3b)")
for a in A:
    print(f"{a:<5} {acc[a][0]*100:+8.1f}            {acc[a][1]*100:+8.1f}           {acc[a][2]*100:6.1f}")
