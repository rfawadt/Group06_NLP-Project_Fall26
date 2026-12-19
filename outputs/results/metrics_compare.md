# Alternative consistency metrics vs RankC (BMLAMA-17, fixed data, 136 pairs)

Pearson r across language pairs. 'vs RankC' = does the metric order pairs like RankC; 'vs overlap' = Pearson r with Voc(BMLAMA) overlap (paper Table 2).


## bloom-560m, mean CE (paper)

| metric | mean over pairs | r vs RankC | Spearman vs RankC | r vs overlap (p) |
|---|---|---|---|---|
| rankc | 23.4 | 1.00 | 1.00 | 0.80 (1e-31) |
| top1 | 17.8 | 1.00 | 0.99 | 0.78 (9e-29) |
| tau | 8.5 | 0.96 | 0.92 | 0.85 (1e-39) |
| jsd_sim | 94.6 | 0.41 | 0.41 | 0.28 (9e-04) |
| coverlap | 18.4 | 0.87 | 0.78 | 0.59 (5e-14) |

## bloom-3b, mean CE (paper)

| metric | mean over pairs | r vs RankC | Spearman vs RankC | r vs overlap (p) |
|---|---|---|---|---|
| rankc | 25.5 | 1.00 | 1.00 | 0.72 (5e-23) |
| top1 | 19.9 | 1.00 | 0.99 | 0.70 (5e-21) |
| tau | 10.9 | 0.96 | 0.93 | 0.79 (2e-30) |
| jsd_sim | 95.5 | 0.40 | 0.40 | 0.26 (2e-03) |
| coverlap | 21.0 | 0.92 | 0.83 | 0.59 (4e-14) |

## bloom-560m, summed CE

| metric | mean over pairs | r vs RankC | Spearman vs RankC | r vs overlap (p) |
|---|---|---|---|---|
| rankc | 31.9 | 1.00 | 1.00 | 0.35 (2e-05) |
| top1 | 26.7 | 1.00 | 0.99 | 0.36 (2e-05) |
| tau | 19.4 | 0.94 | 0.92 | 0.29 (6e-04) |
| jsd_sim | 42.3 | 0.96 | 0.91 | 0.41 (9e-07) |
| coverlap | 28.1 | 0.97 | 0.92 | 0.33 (7e-05) |

## bloom-3b, summed CE

| metric | mean over pairs | r vs RankC | Spearman vs RankC | r vs overlap (p) |
|---|---|---|---|---|
| rankc | 34.6 | 1.00 | 1.00 | 0.40 (1e-06) |
| top1 | 29.7 | 1.00 | 0.99 | 0.40 (2e-06) |
| tau | 21.6 | 0.91 | 0.88 | 0.36 (2e-05) |
| jsd_sim | 45.2 | 0.99 | 0.96 | 0.43 (2e-07) |
| coverlap | 31.9 | 0.98 | 0.93 | 0.38 (5e-06) |
