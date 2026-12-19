# Runs every probing job the project needs, on a Colab GPU. Resumable: finished languages are skipped.
#   bash run_colab.sh            # everything, in priority order (default)
#   bash run_colab.sh urdu       # BMLAMA-53 en/hi/ar/fa/ur (+ ur_deva, ur_latn) only
#   bash run_colab.sh repro      # BMLAMA-17 reproduction only
#   MODELS="bloom-3b" bash run_colab.sh   # pick models
# Fixed-data runs reuse every row the fix did not change from the original-data run (BASE), so they are ~5x cheaper.
# Results go to $OUT (default /content/drive/MyDrive/rankc_runs) so they survive a disconnect.
set -e
cd "$(dirname "$0")"
[ -d BMLAMA17_fixed ] || { python verify_alignment.py BMLAMA17_orig --fix BMLAMA17_fixed > verify17.log && cp BMLAMA17_orig/en.tsv BMLAMA17_fixed/; }
OUT=${OUT:-/content/drive/MyDrive/rankc_runs}
MODE=${1:-all}
L17="en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa"
export QBATCH=${QBATCH:-16} CHUNK=${CHUNK:-16}
# priority: 560m (cheap, full picture early) and 3b (paper's main model) first; middle sizes only add the size trend
for m in ${MODELS:-bloom-560m bloom-3b bloom-1b1 bloom-1b7}; do
  [ "$m" = bloom-3b ] && export DTYPE=float16 || export DTYPE=${DTYPE32:-float32}
  if [ "$MODE" != repro ]; then
    BASE= python probe_fast.py bigscience/$m BMLAMA53_orig $OUT/b53orig/$m en hi ar fa ur
    BASE=$OUT/b53orig/$m python probe_fast.py bigscience/$m BMLAMA53_fixed $OUT/b53fix/$m en hi ar fa ur ur_deva ur_latn
  fi
  if [ "$MODE" != urdu ]; then
    BASE= python probe_fast.py bigscience/$m BMLAMA17_orig $OUT/b17orig/$m $L17
    BASE=$OUT/b17orig/$m python probe_fast.py bigscience/$m BMLAMA17_fixed $OUT/b17fix/$m $L17
  fi
done
