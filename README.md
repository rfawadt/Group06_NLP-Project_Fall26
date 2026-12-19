# Group 6 - NLP Project (CS 5316)

Ali ul Quder, Rana Fawad Tahir, Ayaan Arif Aziz, Raffay Naseem

We reproduced the RankC paper by Qi et al. (EMNLP 2023) on BLOOM (560m, 1.1b, 1.7b, 3b) and then tested it with Urdu written in three scripts: the normal Urdu script, Devanagari and Roman Urdu.

## Running on free GPUs

Everything was run on free Google Colab T4 GPUs. The original code was too slow for that, so we rewrote the scoring to work in batches. It gives the same rankings and runs about 6 times faster. We also ran several free Colab accounts at the same time, so the whole thing took around 20 GPU hours in total instead of days.

## What's in here

- `notebook/` - the main notebook, start here. It runs the full pipeline in order.
- `bundle/` - the GPU scripts we ran on Colab (`probe_fast.py` is the faster scoring code).
- `scripts/` - analysis code (RankC, the dataset fix, the length-neutral score, figures).
- `data/` - the BMLAMA files, our fixed versions, and the Devanagari and Roman Urdu question sets.
- `outputs/` - results tables and figures.

## How to run

```
pip install -r requirements.txt
cd scripts
python analysis.py
```

The model outputs are too big for GitHub (135 MB zipped). They are in our Google Drive folder as `model_outputs_runs.zip`. Unzip it into a `runs/` folder here before running the analysis.

To redo the GPU part, upload the folder to Colab and run `bash bundle/run_colab.sh`.

## Credit

BMLAMA and the original code are from https://github.com/Betswish/Cross-Lingual-Consistency (Apache 2.0).
