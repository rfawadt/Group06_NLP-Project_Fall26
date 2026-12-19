"""Length bias of BOTH scores, BLOOM-3b: the paper's mean CE (prefers long candidates) and the summed CE
(prefers short ones). CPU, saved outputs + tokenizer only. Mean-CE columns reproduce length_bias.py.
  python length_bias_sum.py b17 | b53   ->  outputs/results/length_bias_sum_bloom-3b.txt (concatenate both)
"""
import sys, json, os
import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer
from probe_fast import load
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m")
def run(data, rundir, langs):
    for lang in langs:
        rows = load(f"{data}/{lang}.tsv"); d = json.load(open(f"{rundir}/{lang}.json"))
        texts = ["<s>" + p.replace("<mask>", c) for p, _, cands in rows for c in cands]
        lens = [len(x) - 1 for x in tok(texts)["input_ids"]]
        k=0; tl=ch=ts=chs=0.0; m=0; rh=[]; rhm=[]
        for (p, gold, cands), sc in zip(rows, d["scores"]):
            n=len(cands); L=np.array(lens[k:k+n]); s=np.array(sc); k+=n
            if gold[0] not in cands: continue
            m+=1
            longest = L==L.max(); shortest = L==L.min()
            tl += longest[np.argmin(s)]; ch += longest.mean()
            ts += shortest[np.argmin(s*L)]; chs += shortest.mean()
            if L.std()>0: rh.append(spearmanr(L, s*L)[0]); rhm.append(spearmanr(L,s)[0])
        print(f"{lang:8} meanCE top=longest {tl/m:.3f} (chance {ch/m:.3f}) rho {np.mean(rhm):+.3f} | sumCE top=shortest {ts/m:.3f} (chance {chs/m:.3f}) rho {np.mean(rh):+.3f}", flush=True)
which=sys.argv[1]
if which=="b17":
    run(f"{ROOT}/bundle/BMLAMA17_orig", f"{ROOT}/runs/b17orig/bloom-3b", "en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa".split())
else:
    run(f"{ROOT}/data/BMLAMA53_fixed", f"{ROOT}/runs/b53fix/bloom-3b", "en hi ar fa ur".split())
    run(f"{ROOT}/data/BMLAMA53_v2", f"{ROOT}/runs/b53v2/bloom-3b", ["ur_latn", "ur_deva"])  # ur_deva re-scored on the final file
