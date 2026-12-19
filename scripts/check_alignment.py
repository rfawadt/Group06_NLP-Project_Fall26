"""Is candidate position k the same entity in every language? Uses English as the pivot.

For each English candidate string, collect every ur/hi string seen at the same (row, position).
A clean dataset maps each English entity to exactly one string per language.
"""
import sys, collections

D = sys.argv[1]


def load(lang):
    with open(f"{D}/{lang}.tsv", encoding="utf-8") as f:
        next(f)
        return [l.rstrip("\n").split("\t") for l in f]


en = load("en")
for lang in sys.argv[2:]:
    other = load(lang)
    m = collections.defaultdict(collections.Counter)
    for e, o in zip(en, other):
        for a, b in zip(e[2].split(", "), o[2].split(", ")):
            m[a][b] += 1
    multi = {k: v for k, v in m.items() if len(v) > 1}
    # rows where the gold answer sits at a different position than in English
    gold_pos_mismatch = sum(
        e[2].split(", ").index(e[1].split(", ")[0]) != o[2].split(", ").index(o[1].split(", ")[0]) for e, o in zip(en, other)
    )
    rev = collections.defaultdict(set)
    for k, v in m.items():
        for b in v:
            rev[b].add(k)
    collide = {b: ks for b, ks in rev.items() if len(ks) > 1}
    print(f"[{lang}] {len(m)} English candidates; {len(multi)} map to >1 {lang} string; "
          f"{len(collide)} {lang} strings shared by >1 English entity; gold position differs from en in {gold_pos_mismatch} rows")
    for k, v in list(multi.items())[:8]:
        print(f"   en '{k}' -> {dict(v)}")
    for b, ks in list(collide.items())[:8]:
        print(f"   {lang} '{b}' <- {sorted(ks)}")

# How many rows/slots are affected? "Correct" Urdu string for an English entity = its most frequent pairing.
if "ur" in sys.argv[2:]:
    ur = load("ur")
    m = collections.defaultdict(collections.Counter)
    for e, o in zip(en, ur):
        for a, b in zip(e[2].split(", "), o[2].split(", ")):
            m[a][b] += 1
    best = {k: v.most_common(1)[0][0] for k, v in m.items()}
    bad_rows, bad_slots, slots, bad_gold = set(), 0, 0, 0
    for i, (e, o) in enumerate(zip(en, ur)):
        for a, b in zip(e[2].split(", "), o[2].split(", ")):
            slots += 1
            if best[a] != b:
                bad_slots += 1
                bad_rows.add(i)
        if best[e[1].split(", ")[0]] != o[1].split(", ")[0]:
            bad_gold += 1
    print(f"\n[ur] misaligned slots: {bad_slots}/{slots} ({bad_slots/slots:.1%}); rows affected: {len(bad_rows)}/{len(en)} ({len(bad_rows)/len(en):.1%}); rows whose GOLD answer is a different entity: {bad_gold}")
    rel = collections.Counter(en[i][0].replace(en[i][3], "X") for i in bad_rows)
    print("   affected templates:", rel.most_common(6))
