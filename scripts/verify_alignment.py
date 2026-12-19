"""Verify BMLAMA candidate alignment: is candidate slot k the same entity in every language?

RankC compares candidates by position, so slot k must hold the same entity in all languages.
Ground truth for "the L label of English entity E" comes from GOLD slots only (gold is always the last
candidate and is aligned with English in every row we checked). A non-gold slot is flagged misaligned only if
its L string is the gold-derived label of a *different* English entity, i.e. it is provably another entity,
not a spelling variant.

  python verify_alignment.py DATA_DIR [--fix OUT_DIR [lang ...]]  (no langs = all)

--fix writes realigned TSVs: each flagged slot gets the L label of the English entity in that slot.
"""
import sys, os, collections


def load(d, lang):
    with open(f"{d}/{lang}.tsv", encoding="utf-8") as f:
        header = next(f)
        return header, [l.rstrip("\n").split("\t") for l in f]


def gold_dict(en, other):
    """en entity -> Counter of L strings, from gold slots only."""
    g = collections.defaultdict(collections.Counter)
    for e, o in zip(en, other):
        for a, b in zip(e[1].split(", "), o[1].split(", ")):
            g[a][b] += 1
    return g


def check(en, other):
    g = gold_dict(en, other)
    label = {a: c.most_common(1)[0][0] for a, c in g.items()}
    owner = collections.defaultdict(set)  # L string -> English entities it is the gold label of
    for a, c in g.items():
        for b in c:
            owner[b].add(a)
    bad = []  # (row, slot, en, L string, entity that L string actually is)
    for i, (e, o) in enumerate(zip(en, other)):
        ec, oc = e[2].split(", "), o[2].split(", ")
        assert len(ec) == len(oc), (i, ec, oc)
        for k, (a, b) in enumerate(zip(ec, oc)):
            if a in e[1].split(", "):
                continue
            others = owner.get(b, set()) - {a}
            if others and b not in g.get(a, {}):
                bad.append((i, k, a, b, sorted(others)[0]))
    return bad, label


def tmpl(r):
    return r[0].replace(r[3], "X")


def main():
    d = sys.argv[1]
    _, en = load(d, "en")
    langs = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".tsv") and f != "en.tsv")
    if "--fix" in sys.argv:
        out = sys.argv[sys.argv.index("--fix") + 1]
        langs = sys.argv[sys.argv.index("--fix") + 2:] or langs
        os.makedirs(out, exist_ok=True)
    print(f"{d}: {len(en)} rows, {sum(len(e[2].split(', ')) for e in en)} slots per language")
    print("lang  bad_slots  bad_rows  rows_by_relation")
    for lang in langs:
        header, other = load(d, lang)
        bad, label = check(en, other)
        rows = {b[0] for b in bad}
        rel = collections.Counter(tmpl(en[i]) for i in rows)
        print(f"{lang:5s} {len(bad):9d} {len(rows):9d}  {dict(rel.most_common(3))}")
        if "--fix" in sys.argv:
            fixed, unfixable = [list(r) for r in other], 0
            byrow = collections.defaultdict(list)
            for i, k, a, b, _ in bad:
                byrow[i].append((k, a))
            for i, slots in byrow.items():  # replace all slots of a row at once: shifted labels swap among themselves
                cands = fixed[i][2].split(", ")
                new = list(cands)
                for k, a in slots:
                    if a in label:
                        new[k] = label[a]
                if len(set(new)) == len(new):
                    fixed[i][2] = ", ".join(new)
                    unfixable += sum(a not in label for _, a in slots)
                else:
                    unfixable += len(slots)  # fix would duplicate a candidate; row left as is
            with open(f"{out}/{lang}.tsv", "w", encoding="utf-8") as f:
                f.write(header)
                f.writelines("\t".join(r) + "\n" for r in fixed)
            left, _ = check(en, fixed)
            print(f"      fixed -> {out}/{lang}.tsv ({len(bad) - unfixable} slots realigned, {unfixable} left, {len(left)} still flagged)")
        if lang in ("ur", "de") and "--fix" not in sys.argv:
            for i, k, a, b, real in bad[:3]:
                print(f"      row {i} slot {k}: en '{a}' but {lang} '{b}' (= '{real}')")


if __name__ == "__main__":
    main()
