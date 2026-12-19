# Model-type ablation: XLM-R-large and mT5-large on the Urdu script sets (BMLAMA-53 fixed), then XLM-R on BMLAMA-17.
cd "$(dirname "$0")"
OUT=${OUT:-/content/rankc_runs}
L53="en hi ar fa ur ur_deva ur_latn"
python probe_mlm.py --check xlm-roberta-large BMLAMA53_v2 ur_deva
python probe_mlm.py xlm-roberta-large BMLAMA53_v2 $OUT/b53v2/xlm-roberta-large $L53
python probe_mlm.py --check google/mt5-large BMLAMA53_v2 ur_deva
python probe_mlm.py google/mt5-large BMLAMA53_v2 $OUT/b53v2/mt5-large $L53
python probe_mlm.py xlm-roberta-large BMLAMA17_orig $OUT/b17orig/xlm-roberta-large en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa
