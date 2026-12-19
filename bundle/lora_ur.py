"""LoRA-adapt BLOOM-560m on Urdu Wikipedia (Nov 2023 dump), then save a merged model for probe_fast.py.

  python lora_ur.py OUT_DIR            # OUT_DIR must contain "bloom" (probe_fast adds <s> for BLOOM)
  env: STEPS (default 2000), BS (8), SEQ (512), LR (2e-4), R (16)
Prints Urdu and English held-out perplexity before and after, so the cost of adaptation is visible.
"""
import os, sys, math, time, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

out = sys.argv[1]
assert "bloom" in out
STEPS, BS, SEQ = int(os.environ.get("STEPS", 2000)), int(os.environ.get("BS", 8)), int(os.environ.get("SEQ", 512))
LR, R = float(os.environ.get("LR", 2e-4)), int(os.environ.get("R", 16))
torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m")


def chunks(texts, n_chunks):
    """Concatenate articles (EOS-separated) and cut into SEQ-token blocks."""
    buf, out_ = [], []
    for t in texts:
        buf += tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        while len(buf) >= SEQ and len(out_) < n_chunks:
            out_.append(buf[:SEQ]); buf = buf[SEQ:]
        if len(out_) >= n_chunks:
            break
    return torch.tensor(out_)


def wiki(lang):
    p = hf_hub_download("wikimedia/wikipedia", f"20231101.{lang}/train-00000-of-00001.parquet", repo_type="dataset") \
        if lang == "ur" else hf_hub_download("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", repo_type="dataset")
    texts = pq.read_table(p, columns=["text"]).column("text").to_pylist()
    random.Random(0).shuffle(texts)
    return texts


ur = wiki("ur")
dev_ur = chunks(ur[:300], 64)  # held-out articles, never trained on
train = chunks(ur[300:], STEPS * BS)
dev_en = chunks(wiki("en")[:300], 64)
print(f"train blocks {len(train)} x {SEQ} = {len(train)*SEQ/1e6:.1f}M tokens", flush=True)

model = AutoModelForCausalLM.from_pretrained("bigscience/bloom-560m", dtype=torch.float32).cuda()


@torch.no_grad()
def ppl(m, data):
    m.eval(); tot = 0.0
    for i in range(0, len(data), 8):
        x = data[i : i + 8].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            tot += m(input_ids=x, labels=x).loss.item() * len(x)
    m.train()
    return math.exp(tot / len(data))


print(f"before: ppl ur {ppl(model, dev_ur):.2f}  en {ppl(model, dev_en):.2f}", flush=True)
model = get_peft_model(model, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.0, 1 - s / STEPS))
scaler = torch.amp.GradScaler()
model.train(); t0 = time.time()
for step in range(len(train) // BS):
    x = train[step * BS : (step + 1) * BS].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(input_ids=x, labels=x).loss
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
    if step % 100 == 0:
        print(f"step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
model = model.merge_and_unload()
print(f"after: ppl ur {ppl(model, dev_ur):.2f}  en {ppl(model, dev_en):.2f}", flush=True)
model.save_pretrained(out); tok.save_pretrained(out)
print("saved", out, flush=True)
