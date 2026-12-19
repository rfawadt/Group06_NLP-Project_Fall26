"""Batched re-implementation of the authors' decoder-only probing (1_easyrun/main.py) + RankC.py.

Same score as the original: mean token cross-entropy of "<s>" + prompt-with-answer (BLOOM), lower = better.
All candidates of one query go through the model in one padded batch, which is what makes it fast.

  python probe_fast.py MODEL TSV_DIR OUT_DIR lang [lang ...]       # writes OUT_DIR/<lang>.json
  python probe_fast.py --rankc OUT_DIR l1 l2                        # RankC (softmax weights) like RankC.py
"""
import os, sys, json, time
import numpy as np


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = line.strip().split("\t")
            if d[0] == "Prompt" or len(d) <= 1:
                continue
            rows.append((d[0], d[1].split(", "), d[2].split(", ")))
    return rows


def mean_ce(model, enc, chunk):
    """Mean token cross-entropy per row. Same number as model(**enc).logits + CE, but the 250k-wide
    vocab projection runs `chunk` rows at a time, so the full [rows, len, vocab] float tensor never exists."""
    import torch
    h = model.base_model(**enc).last_hidden_state[:, :-1]  # BLOOM: includes the final layer norm
    head = model.get_output_embeddings()
    tgt, mask = enc["input_ids"][:, 1:], enc["attention_mask"][:, 1:].float()
    out = []
    for i in range(0, h.shape[0], chunk):
        logits = head(h[i : i + chunk]).float()
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt[i : i + chunk], reduction="none")
        out.append((ce * mask[i : i + chunk]).sum(1) / mask[i : i + chunk].sum(1))
    return torch.cat(out).cpu().numpy()


def probe(mname, tsv_dir, out_dir, langs):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(mname)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, os.environ.get("DTYPE", "float32"))  # float16 on a T4 for the 3b model
    qb = int(os.environ.get("QBATCH", "1"))  # queries per forward pass; >1 is much faster on a GPU
    chunk = int(os.environ.get("CHUNK", "16"))  # rows per vocab projection; bounds GPU memory
    base_dir = os.environ.get("BASE")  # run dir of the same model on the original data
    model = AutoModelForCausalLM.from_pretrained(mname, dtype=dtype).to(dev).eval()
    prefix = "<s>" if "bloom" in mname else ""  # mirrors the original's BLOOM-only BOS fix
    for lang in langs:
        if os.path.exists(f"{out_dir}/{lang}.json"):  # resumable: Colab sessions drop
            print(f"{mname} {lang}: exists, skipped", flush=True)
            continue
        rows, t0 = load(f"{tsv_dir}/{lang}.tsv"), time.time()
        ranks, scores = [None] * len(rows), [None] * len(rows)
        # Reuse rows whose candidates are unchanged from the original-data run: same input, same scores.
        # the fix only edits candidate lists (verify_alignment.py), so cands+gold equal => row equal
        bpath = f"{base_dir}/{lang}.json" if base_dir else ""
        base = json.load(open(bpath)) if bpath and os.path.exists(bpath) else None
        # BASE_TSV: the TSV the BASE run was scored on; then the prompt must match too (transliteration fixes edit subjects)
        btsv = os.environ.get("BASE_TSV")
        bprompts = [r[0] for r in load(f"{btsv}/{lang}.tsv")] if btsv else None
        if base and len(base["cands"]) == len(rows):
            for i, r in enumerate(rows):
                if base["cands"][i] == r[2] and base["gold"][i] == r[1][0] and (bprompts is None or bprompts[i] == r[0]):
                    ranks[i], scores[i] = base["ranks"][i], base["scores"][i]
        todo = [i for i in range(len(rows)) if ranks[i] is None]
        for b in range(0, len(todo), qb):
            batch = todo[b : b + qb]
            texts = [prefix + rows[i][0].replace("<mask>", c) for i in batch for c in rows[i][2]]
            enc = tok(texts, return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                flat = mean_ce(model, enc, chunk)
            k = 0
            for i in batch:
                cands = rows[i][2]
                score, k = flat[k : k + len(cands)], k + len(cands)
                ranks[i] = [cands[j] for j in np.argsort(score, kind="stable")]
                scores[i] = score.tolist()  # per-candidate mean CE, in candidate order (for other metrics)
        correct = sum(g in rk[: len(r[1])] for r, rk in zip(rows, ranks) for g in r[1])
        total = sum(len(r[1]) for r in rows)
        os.makedirs(out_dir, exist_ok=True)
        json.dump({"cands": [r[2] for r in rows], "gold": [r[1][0] for r in rows], "ranks": ranks, "scores": scores, "acc": correct / total},
                  open(f"{out_dir}/{lang}.json", "w"), ensure_ascii=False)
        print(f"{mname} {lang}: acc={correct/total:.4f} n={len(rows)} scored={len(todo)} time={time.time()-t0:.0f}s", flush=True)


def rankc(out_dir, l1, l2):
    a, b = (json.load(open(f"{out_dir}/{l}.json")) for l in (l1, l2))
    total = 0.0
    for c1, c2, r1, r2 in zip(a["cands"], b["cands"], a["ranks"], b["ranks"]):
        order = np.arange(len(r1), 0, -1)
        w = np.exp(order) / np.exp(order).sum()
        for j in range(len(r1)):
            s1 = {c1.index(x) for x in r1[: j + 1]}
            s2 = {c2.index(x) for x in r2[: j + 1]}
            total += w[j] * len(s1 & s2) / len(s1)
    return total / len(a["ranks"])


if __name__ == "__main__":
    if sys.argv[1] == "--rankc":
        print(f"RankC({sys.argv[3]},{sys.argv[4]}) = {rankc(sys.argv[2], sys.argv[3], sys.argv[4]):.4f}")
    else:
        probe(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
