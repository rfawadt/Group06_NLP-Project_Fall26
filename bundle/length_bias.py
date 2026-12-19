"""Does the paper's score (mean token CE over the whole filled sentence) just prefer long candidates?

Uses saved probe_fast.py outputs + the tokenizer only (CPU, no model).
  python length_bias.py DATA_DIR RUN_DIR lang [lang ...]
Per language:
  acc        accuracy of the saved ranking (sanity: must equal the probe log)
  top=long   share of queries whose top-ranked candidate is (one of) the longest in tokens
  chance     what top=long would be if the ranking ignored length
  rho        mean Spearman(sentence length, mean CE) per query; negative = longer gets lower CE = preferred
  acc_long   accuracy of a length-only baseline (pick the longest candidate)
  acc_sum    accuracy if the same CE is summed instead of averaged (opposite bias: favours short)
"""
import sys, json
import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer
from probe_fast import load


def main(data, run, langs, model="bigscience/bloom-560m"):  # all BLOOM sizes share one tokenizer
    tok = AutoTokenizer.from_pretrained(model)
    print(f"{'lang':8} {'acc':>6} {'top=long':>8} {'chance':>6} {'rho':>6} {'acc_long':>8} {'acc_sum':>7}")
    for lang in langs:
        rows = load(f"{data}/{lang}.tsv")
        d = json.load(open(f"{run}/{lang}.json"))
        texts = ["<s>" + p.replace("<mask>", c) for p, _, cands in rows for c in cands]
        lens = [len(x) - 1 for x in tok(texts)["input_ids"]]  # predicted tokens, same call as probe_fast
        k = 0
        acc = top_long = chance = acc_long = acc_sum = 0.0
        rhos, skipped = [], 0
        for (p, gold, cands), sc in zip(rows, d["scores"]):
            n = len(cands)
            L, s = np.array(lens[k : k + n]), np.array(sc)
            k += n
            if gold[0] not in cands:  # a few source rows (e.g. one in BMLAMA-17 he) have gold missing from the list
                skipped += 1
                continue
            g = cands.index(gold[0])
            longest = L == L.max()
            acc += np.argmin(s) == g
            top_long += longest[np.argmin(s)]
            chance += longest.mean()
            acc_long += longest[g] / longest.sum()
            acc_sum += np.argmin(s * L) == g
            if L.std() > 0:
                rhos.append(spearmanr(L, s)[0])
        m = len(rows) - skipped
        print(f"{lang:8} {acc/m:6.3f} {top_long/m:8.3f} {chance/m:6.3f} {np.mean(rhos):6.3f} {acc_long/m:8.3f} {acc_sum/m:7.3f}" + (f"  (skipped {skipped})" if skipped else ""), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
