# LoRA experiment (proposal step 5): adapt BLOOM-560m on Urdu Wikipedia, then probe BMLAMA-53 like the base 560m (fp32).
set -e
cd "$(dirname "$0")"
OUT=${OUT:-/content/rankc_runs}
M=/content/bloom-560m-lora-ur
pip -q install peft
[ -f $M/config.json ] || python lora_ur.py $M
DTYPE=float32 QBATCH=8 python probe_fast.py $M BMLAMA53_fixed $OUT/b53fix/bloom-560m-lora-ur en hi ar fa ur ur_deva ur_latn
DTYPE=float32 QBATCH=8 python probe_fast.py $M BMLAMA53_v2 $OUT/b53v2/bloom-560m-lora-ur ur_deva ur_latn
