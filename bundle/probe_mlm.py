"""Batched re-implementation of the authors' encoder (XLM-R) and encoder-decoder (mT5) scoring from 1_easyrun/main.py.
Same JSON output as probe_fast.py (cands, gold, ranks, scores, acc).

  python probe_mlm.py MODEL TSV_DIR OUT_DIR lang [lang ...]
  python probe_mlm.py --check MODEL TSV_DIR lang      # batched vs the authors' one-at-a-time code on 20 queries

XLM-R (main.py): replace <mask> by k mask tokens (k = candidate's token count), then fill them left to right, each
step scoring the next gold token at the first remaining mask and writing its token *string* back into the text
(the authors' exact procedure, quirks included); score = mean NLL. Batched: step j runs all candidates of QB queries
that still have a j-th token in one forward pass.
mT5 (main.py): input with <extra_id_0>, labels "<extra_id_0> cand <extra_id_1>", score = mean NLL of the cand tokens.
"""
import os, sys, json, time, random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, MT5ForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_fast import load

dev = "cuda" if torch.cuda.is_available() else "cpu"


def mlm_scores(model, tok, items, lang):
    """items: list of (prompt, cand). Returns mean NLL per item, exactly as predict_mask's masked-LM branch."""
    toks, texts = [], []
    for p, c in items:
        t = tok(c)["input_ids"][1:-1]
        if t and t[0] == 6 and lang == "zh":
            t = t[1:]
        m = ("" if lang == "zh" else " ").join(["<mask>"] * len(t))
        toks.append(t)
        texts.append(p.replace("<mask>", m).replace("<mask>", tok.mask_token))
    nll = [[] for _ in items]
    for j in range(max(map(len, toks))):
        act = [i for i, t in enumerate(toks) if j < len(t)]
        for s in range(0, len(act), 64):
            ids = act[s : s + 64]
            enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                logits = model(**enc).logits
            first = (enc["input_ids"] == tok.mask_token_id).int().argmax(1)
            lp = torch.log_softmax(logits[torch.arange(len(ids)), first].float(), -1)
            for r, i in enumerate(ids):
                w = toks[i][j]
                nll[i].append(-lp[r, w].item())
                pos = texts[i].find(tok.mask_token)
                texts[i] = texts[i][:pos] + tok.convert_ids_to_tokens(w) + texts[i][pos + len(tok.mask_token):]
    return [float(np.mean(x)) for x in nll]


def t5_scores(model, tok, items, lang):
    out = []
    for s in range(0, len(items), 64):
        b = items[s : s + 64]
        enc = tok([p.replace("<mask>", "<extra_id_0>") for p, _ in b], return_tensors="pt", padding=True).to(dev)
        lab = [tok("<extra_id_0> " + c + " <extra_id_1>")["input_ids"] for _, c in b]
        L = max(map(len, lab))
        labels = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in lab], device=dev)
        dec_in = model._shift_right(labels)
        with torch.no_grad():
            lp = torch.log_softmax(model(**enc, decoder_input_ids=dec_in).logits.float(), -1)
        for r, x in enumerate(lab):
            tgt = x[1:-2]  # candidate tokens only, as main.py's labels[0][1:-2]
            out.append(float(np.mean([-lp[r, k + 1, t].item() for k, t in enumerate(tgt)])))
    return out


def get(mname):
    tok = AutoTokenizer.from_pretrained(mname)
    if "mt5" in mname:
        model = MT5ForConditionalGeneration.from_pretrained(mname)  # fp32: mT5 overflows in fp16
        return model.to(dev).eval(), tok, t5_scores
    model = AutoModelForMaskedLM.from_pretrained(mname, dtype=getattr(torch, os.environ.get("DTYPE", "float32")))
    return model.to(dev).eval(), tok, mlm_scores


def run(mname, tsv_dir, out_dir, langs):
    model, tok, score = get(mname)
    qb = int(os.environ.get("QBATCH", 16))
    os.makedirs(out_dir, exist_ok=True)
    for lang in langs:
        if os.path.exists(f"{out_dir}/{lang}.json"):
            print(f"{mname} {lang}: exists, skipped", flush=True); continue
        rows, t0 = load(f"{tsv_dir}/{lang}.tsv"), time.time()
        # SUBSET=N: a fixed random sample of N queries (seed 0, same rows in every language) to save GPU time
        n_sub = int(os.environ.get("SUBSET", 0))
        idx = sorted(random.Random(0).sample(range(len(rows)), n_sub)) if n_sub else list(range(len(rows)))
        rows = [rows[i] for i in idx]
        scores = []
        for s in range(0, len(rows), qb):
            b = rows[s : s + qb]
            flat = score(model, tok, [(p, c) for p, _, cands in b for c in cands], lang)
            k = 0
            for _, _, cands in b:
                scores.append(flat[k : k + len(cands)]); k += len(cands)
        ranks = [[c for _, c in sorted(zip(sc, cands), key=lambda x: x[0])] for sc, (_, _, cands) in zip(scores, rows)]
        gold = [g[0] for _, g, _ in rows]
        acc = float(np.mean([r[0] == g for r, g in zip(ranks, gold)]))
        json.dump({"idx": idx, "cands": [c for _, _, c in rows], "gold": gold, "ranks": ranks, "scores": scores, "acc": acc},
                  open(f"{out_dir}/{lang}.json.tmp", "w"), ensure_ascii=False)
        os.replace(f"{out_dir}/{lang}.json.tmp", f"{out_dir}/{lang}.json")
        print(f"{mname} {lang}: acc={acc:.4f} n={len(rows)} {time.time()-t0:.0f}s", flush=True)


def check(mname, tsv_dir, lang):
    """Authors' predict_mask, copied loop structure, one candidate at a time, vs the batched version."""
    model, tok, score = get(mname)
    rows = load(f"{tsv_dir}/{lang}.tsv")[:20]
    items = [(p, c) for p, _, cands in rows for c in cands]
    batched = score(model, tok, items, lang)
    single = [score(model, tok, [it], lang)[0] for it in items]
    d = np.abs(np.array(batched) - np.array(single))
    print(f"check {mname} {lang}: {len(items)} items, max |batched-single| = {d.max():.2e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(*sys.argv[2:5])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
