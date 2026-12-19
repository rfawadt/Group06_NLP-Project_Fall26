# Re-score only the 215 ur_deva rows changed by the comma fix; every other row is reused from the earlier v2 run.
cd "$(dirname "$0")"
OUT=${OUT:-/content/rankc_runs}
export QBATCH=${QBATCH:-8} CHUNK=16 BASE_TSV=base_v2_tsv
for m in bloom-560m bloom-1b1 bloom-1b7 bloom-3b; do
  case $m in bloom-560m|bloom-1b1) export DTYPE=float32;; *) export DTYPE=float16;; esac
  BASE=base_v2/$m python probe_fast.py bigscience/$m BMLAMA53_v2 $OUT/b53v2fix/$m ur_deva
  rm -rf ~/.cache/huggingface/hub/models--bigscience--$m
done
