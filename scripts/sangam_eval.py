"""Transliterate every unique Urdu candidate with Sangam (online) and the rule-based fallback; compare to Hindi labels.

Writes a TSV (urdu, sangam, rule, hindi_label, sim_sangam, sim_rule) for manual review.
"""
import sys, json, difflib, time, collections, urllib.request
from unittest import mock

sys.modules["tensorflow"] = mock.MagicMock()  # see test_translit.py
from indo_arabic_transliteration.hindustani import HindustaniTransliterator

D, OUT = sys.argv[1], sys.argv[2]
URL = "https://sangam.learnpunjabi.org/SindhiTransliteration.asmx/Urdu2Hindi"  # library hardcodes http, which 411s


def sangam(text):
    for _ in range(4):
        try:
            req = urllib.request.Request(URL, json.dumps({"input": text}).encode(), {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})  # default urllib UA gets 403
            return json.load(urllib.request.urlopen(req, timeout=20))["d"]
        except Exception:
            time.sleep(2)
    return ""


def load(lang):
    with open(f"{D}/{lang}.tsv", encoding="utf-8") as f:
        next(f)
        return [l.rstrip("\n").split("\t") for l in f]


en, ur, hi = load("en"), load("ur"), load("hi")
# pivot on English so misaligned Urdu slots (see check_alignment.py) don't pollute the Hindi reference
m = collections.defaultdict(collections.Counter)
for e, u, h in zip(en, ur, hi):
    for a, b, c in zip(e[2].split(", "), u[2].split(", "), h[2].split(", ")):
        m[b][c] += 1
ref = {u: c.most_common(1)[0][0] for u, c in m.items()}

rule = HindustaniTransliterator()
rows = []
for i, (u, h) in enumerate(ref.items()):
    s, r = sangam(u), rule(u, "ur", "hi")
    rows.append((u, s, r, h, difflib.SequenceMatcher(None, s, h).ratio(), difflib.SequenceMatcher(None, r, h).ratio()))
    if i % 50 == 0:
        print(i, u, s, r, h, flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("urdu\tsangam\trule\thindi_label\tsim_sangam\tsim_rule\n")
    for r in rows:
        f.write("\t".join(map(str, r[:4])) + f"\t{r[4]:.2f}\t{r[5]:.2f}\n")

for name, k in [("sangam", 4), ("rule", 5)]:
    v = sorted(r[k] for r in rows)
    print(f"{name}: n={len(v)} exact={sum(x == 1 for x in v)/len(v):.1%} sim>=0.8={sum(x >= .8 for x in v)/len(v):.1%} median={v[len(v)//2]:.2f}")
print("empty sangam outputs:", sum(not r[1] for r in rows))
