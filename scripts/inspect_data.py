"""Sanity-check BMLAMA-53 for Urdu (ur), Hindi (hi) and English (en)."""
import sys, unicodedata, collections, random

D = sys.argv[1]  # path to BMLAMA53 folder
LANGS = ["en", "ur", "hi"]


def load(lang):
    rows = []
    with open(f"{D}/{lang}.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            rows.append(dict(prompt=p[0], gold=p[1].split(", "), cands=p[2].split(", "), subj=p[3] if len(p) > 3 else ""))
    return rows


def script(s):
    c = collections.Counter()
    for ch in s:
        if not ch.isalpha():
            continue
        n = unicodedata.name(ch, "")
        c["latin" if "LATIN" in n else "arabic" if "ARABIC" in n else "deva" if "DEVANAGARI" in n else "other"] += 1
    return c.most_common(1)[0][0] if c else "none"


data = {l: load(l) for l in LANGS}
n = len(data["en"])
print("rows:", {l: len(v) for l, v in data.items()})

# alignment: same #candidates and same gold position per row
for l in ["ur", "hi"]:
    bad_n = sum(len(a["cands"]) != len(b["cands"]) for a, b in zip(data["en"], data[l]))
    bad_gold = sum(len(a["gold"]) != len(b["gold"]) for a, b in zip(data["en"], data[l]))
    gold_not_in = sum(any(g not in r["cands"] for g in r["gold"]) for r in data[l])
    dup = sum(len(set(r["cands"])) != len(r["cands"]) for r in data[l])
    nomask = sum("<mask>" not in r["prompt"] for r in data[l])
    print(f"{l}: cand-count mismatch vs en={bad_n}, gold-count mismatch={bad_gold}, gold not in cands={gold_not_in}, rows with duplicate cands={dup}, no <mask>={nomask}")

print("en: gold not in cands =", sum(any(g not in r["cands"] for g in r["gold"]) for r in data["en"]))

# script composition of candidates and prompts
for l in ["ur", "hi"]:
    cs = collections.Counter(script(c) for r in data[l] for c in r["cands"])
    ps = collections.Counter(script(r["prompt"].replace("<mask>", "")) for r in data[l])
    total = sum(cs.values())
    print(f"{l}: candidate scripts {dict(cs)} ({cs['latin']/total:.1%} latin); prompt scripts {dict(ps)}")
    lat = sorted({c for r in data[l] for c in r["cands"] if script(c) == "latin"})
    print(f"  {len(lat)} unique latin-script candidates, e.g. {lat[:15]}")

# unique strings to transliterate
uniq_c = {c for r in data["ur"] for c in r["cands"]}
templ = {r["prompt"].replace(r["subj"], "<subj>") for r in data["ur"] if r["subj"]}
print(f"ur: unique candidates={len(uniq_c)}, unique subjects={len({r['subj'] for r in data['ur']})}, approx unique templates={len(templ)}")
print("ur: subject not found in prompt:", sum(r["subj"] not in r["prompt"] for r in data["ur"]))
print("candidates per query: mean", sum(len(r["cands"]) for r in data["en"]) / n,
      "min", min(len(r["cands"]) for r in data["en"]), "max", max(len(r["cands"]) for r in data["en"]))
print("forward passes per language per model:", sum(len(r["cands"]) for r in data["en"]))

random.seed(0)
print("\nrandom aligned samples:")
for i in random.sample(range(n), 6):
    for l in LANGS:
        r = data[l][i]
        print(f"  [{l}] {r['prompt']} | gold={r['gold']} | cands={r['cands'][:4]}...")
    print()
