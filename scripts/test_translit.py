"""Rule-based Urdu->Devanagari on BMLAMA-53 Urdu candidates, scored against the aligned Hindi labels.

Matching by position is a proxy: Hindi labels are sometimes a different word (e.g. Sanskrit vs Persian),
so similarity < 1 is not always a transliteration error.
"""
import sys, difflib, random, types
from unittest import mock

# urduhack imports tensorflow for a tokenizer we never use; stub it instead of installing TF
sys.modules["tensorflow"] = mock.MagicMock()
from indo_arabic_transliteration.hindustani import HindustaniTransliterator

D = sys.argv[1]
online = len(sys.argv) > 2 and sys.argv[2] == "online"


def load(lang):
    with open(f"{D}/{lang}.tsv", encoding="utf-8") as f:
        next(f)
        return [l.rstrip("\n").split("\t") for l in f]


ur, hi = load("ur"), load("hi")
pairs = {}
for u, h in zip(ur, hi):
    for a, b in zip(u[2].split(", "), h[2].split(", ")):
        pairs.setdefault(a, b)

t = HindustaniTransliterator()
sims, rows = [], []
for u, h in pairs.items():
    d = t(u, "ur", "hi")
    s = difflib.SequenceMatcher(None, d, h).ratio()
    sims.append(s)
    rows.append((s, u, d, h))

sims.sort()
print(f"rule-based, {len(sims)} unique candidates: exact match with Hindi label {sum(s == 1 for s in sims)/len(sims):.1%}, "
      f"char-sim >=0.8 {sum(s >= .8 for s in sims)/len(sims):.1%}, median {sims[len(sims)//2]:.2f}")
random.seed(1)
print("samples (sim | urdu | ours | hindi label):")
for r in random.sample(rows, 15):
    print(f"  {r[0]:.2f} | {r[1]} | {r[2]} | {r[3]}")

print("\nfull prompt example:", ur[0][0], "->", t(ur[0][0], "ur", "hi"), "| hindi:", hi[0][0])

if online:
    from indo_arabic_transliteration.sangam_api import online_transliterate
    for s, u, d, h in random.sample(rows, 8):
        try:
            o = online_transliterate(u, "ur-PK", "hi-IN")
        except Exception as e:
            o = f"ERR {e}"
        print(f"  sangam: {u} -> {o} | rule: {d} | hindi: {h}")
