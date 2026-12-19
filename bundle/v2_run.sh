# Re-score the reviewed (v2) script variants. Precision as in the original runs: 560m and 1b1 fp32 on BMLAMA-53, 1b7 and 3b fp16.
cd "$(dirname "$0")"
OUT=${OUT:-/content/rankc_runs}
export QBATCH=${QBATCH:-8} CHUNK=16
for m in bloom-560m bloom-1b1 bloom-1b7 bloom-3b; do
  case $m in bloom-560m|bloom-1b1) export DTYPE=float32;; *) export DTYPE=float16;; esac
  python probe_fast.py bigscience/$m BMLAMA53_v2 $OUT/b53v2/$m ur_deva ur_latn
done
