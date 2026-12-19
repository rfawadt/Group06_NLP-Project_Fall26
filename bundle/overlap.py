"""Subword vocabulary overlap between languages (paper Eq. 7): |V(l) & V(l')| / |V(l) | V(l')|.

V(l) is the set of token ids the model's tokenizer produces on a parallel corpus in language l.
Corpus "bmlama": every query with every candidate filled in (what the model actually reads).
Corpus "flores": one sentence per line, file per language.
paper does not say exactly which BMLAMA text it segments; filled queries is our documented choice.

  python overlap.py MODEL bmlama DATA_DIR l1 l2 [l1 l2 ...]
  python overlap.py MODEL flores FILE1 FILE2
"""
import sys
from transformers import AutoTokenizer


def bmlama_lines(path):
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            d = line.rstrip("\r\n").split("\t")
            for c in d[2].split(", "):
                yield d[0].replace("<mask>", c)


def vocab(tok, lines):
    v = set()
    for line in lines:
        v.update(tok(line, add_special_tokens=False)["input_ids"])
    return v


def jaccard(a, b):
    return len(a & b) / len(a | b)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    if sys.argv[2] == "bmlama":
        d, langs = sys.argv[3], sys.argv[4:]
        cache = {}
        for l1, l2 in zip(langs[::2], langs[1::2]):
            for l in (l1, l2):
                cache.setdefault(l, vocab(tok, bmlama_lines(f"{d}/{l}.tsv")))
            print(f"{l1}-{l2}: overlap={jaccard(cache[l1], cache[l2]):.4f}")
    else:
        a, b = (vocab(tok, open(p, encoding="utf-8")) for p in sys.argv[3:5])
        print(f"{sys.argv[3]} vs {sys.argv[4]}: overlap={jaccard(a, b):.4f}")
