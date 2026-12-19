"""Consistency metrics between two languages' probe outputs (probe_fast.py JSON: cands, ranks, scores, acc).

RankC is the paper's metric, computed exactly like 1_easyrun/RankC.py (softmax weights, slot-index matching).
The others are our alternatives (proposal step 6):
  top1     share of queries whose top-ranked candidate is the same slot in both languages
  tau      mean Kendall's tau between the two full rankings of slots
  jsd      1 - mean Jensen-Shannon divergence (base 2) between softmax(-score) over slots; uses scores, not just order
  coverlap the older metric the paper compares against (needs correctness only)

  python metrics.py RUN_DIR l1 l2 [l1 l2 ...]        prints all metrics for each pair
  python metrics.py --selftest
"""
import sys, json
import numpy as np


def load(run_dir, lang):
    with open(f"{run_dir}/{lang}.json", encoding="utf-8") as f:
        d = json.load(f)
    # rank of slots, best first: candidates are unique within a row, so index() is exact
    d["slot_ranks"] = [[c.index(x) for x in r] for c, r in zip(d["cands"], d["ranks"])]
    return d


def rankc(r1, r2):
    total = 0.0
    for a, b in zip(r1, r2):
        n = len(a)
        w = np.exp(np.arange(n, 0, -1, dtype=float))
        w /= w.sum()
        total += sum(w[j] * len(set(a[: j + 1]) & set(b[: j + 1])) / (j + 1) for j in range(n))
    return total / len(r1)


def top1(r1, r2):
    return float(np.mean([a[0] == b[0] for a, b in zip(r1, r2)]))


def kendall(a, b):
    """Kendall's tau-a between two rankings of the same slots."""
    pa = {s: i for i, s in enumerate(a)}
    pb = {s: i for i, s in enumerate(b)}
    s = list(pa)
    n, conc = len(s), 0
    for i in range(n):
        for j in range(i + 1, n):
            conc += np.sign(pa[s[i]] - pa[s[j]]) * np.sign(pb[s[i]] - pb[s[j]])
    return conc / (n * (n - 1) / 2) if n > 1 else 1.0


def tau(r1, r2):
    return float(np.mean([kendall(a, b) for a, b in zip(r1, r2)]))


def jsd_sim(s1, s2):
    out = []
    for a, b in zip(s1, s2):
        p, q = (np.exp(-np.array(x) - np.max(-np.array(x))) for x in (a, b))  # scores are mean CE: lower = better
        p, q = p / p.sum(), q / q.sum()
        m = (p + q) / 2
        kl = lambda x, y: np.sum(x * np.log2(np.where(x > 0, x / y, 1)))
        out.append(1 - (kl(p, m) + kl(q, m)) / 2)
    return float(np.mean(out))


def coverlap(d1, d2):
    # 1_easyrun/COverlap.py: gold is correct if it is ranked within the top len(gold); here every row has one gold
    c1 = [r[0] == g for r, g in zip(d1["ranks"], d1["gold"])]
    c2 = [r[0] == g for r, g in zip(d2["ranks"], d2["gold"])]
    both, either = sum(a and b for a, b in zip(c1, c2)), sum(a or b for a, b in zip(c1, c2))
    return both / either if either else 0.0


def all_metrics(d1, d2):
    r1, r2 = d1["slot_ranks"], d2["slot_ranks"]
    m = {"rankc": rankc(r1, r2), "top1": top1(r1, r2), "tau": tau(r1, r2), "jsd_sim": jsd_sim(d1["scores"], d2["scores"])}
    if "gold" in d1 and "gold" in d2:
        m["coverlap"] = coverlap(d1, d2)
    return m


def selftest():
    same = [[0, 1, 2], [2, 0, 1]]
    assert abs(rankc(same, same) - 1) < 1e-9 and top1(same, same) == 1 and tau(same, same) == 1
    assert tau([[0, 1, 2]], [[2, 1, 0]]) == -1
    # RankC for reversed 2-candidate ranking: w=softmax([2,1]); P@1=0, P@2=1 -> w[1]
    w = np.exp([2.0, 1.0]) / np.exp([2.0, 1.0]).sum()
    assert abs(rankc([[0, 1]], [[1, 0]]) - w[1]) < 1e-9
    assert abs(jsd_sim([[1.0, 2.0]], [[1.0, 2.0]]) - 1) < 1e-9
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
    else:
        run, langs = sys.argv[1], sys.argv[2:]
        for l1, l2 in zip(langs[::2], langs[1::2]):
            m = all_metrics(load(run, l1), load(run, l2))
            print(f"{l1}-{l2}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
