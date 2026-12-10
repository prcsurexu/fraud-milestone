# Accounting-Fraud Detection Across Time (CS 4824 / ECE 4424 Capstone)

Does a fraud detector trained on one period still rank fraud years later? This repository holds the code for
the milestone and final report: financial-statement models evaluated across the 2002 Sarbanes-Oxley break,
a placebo break, and an extension with dictionary-based 10-K text features.

Author: Jiashuo Xu (sole author)

## Files

| File | What it does |
|---|---|
| `fraud_milestone.py` | Beneish M-score, Dechow-ratio logit, logit, random forest, gradient boosting; same-era vs. SOX out-of-time split; AUC with bootstrap CI, top-1% hits, firm-size terciles |
| `nlp_extension.py` | Placebo break (train 1991–95, test 1998–2000); merges Loughran–McDonald 10-K text features; financial vs. financial + text on matched firm-years with paired bootstrap ΔAUC; tech and firm-size subgroups |

## Data (not included; all public)

Place these files next to the scripts:

1. `data_FraudDetection_JAR2020.csv`: AAER-labeled panel of Bao et al. (2020), from https://github.com/JarFraud/FraudDetection
2. `gvkey_ciks.csv`: GVKEY–CIK links from the `farr` R package. In R:
   ```r
   install.packages("farr"); library(farr)
   write.csv(gvkey_ciks, "gvkey_ciks.csv", row.names = FALSE)
   ```
3. `Loughran-McDonald_10X_Summaries_1993-2025.csv`, from https://sraf.nd.edu/sec-edgar-data/lm_10x_summaries/

## Environment

Python 3 with pandas, numpy, scipy, scikit-learn, and matplotlib (Anaconda base environment works).

## Run

```bash
python fraud_milestone.py     # writes results/
python nlp_extension.py       # writes results_nlp/
```

Both scripts use fixed random seeds (42) and 500 bootstrap resamples, and finish in a few minutes on a laptop.

## Main outputs

- `results/`: `results.csv`, `size_subgroups.csv`, `confusion_matrices.txt`, `data_summary.txt`, `results_table.tex`, `fig_auc.png`
- `results_nlp/`: `placebo.csv`, `results_nlp.csv`, `delta_auc.csv`, `subgroups_sox.csv`, `text_coefficients.csv`,
  `coverage_by_year.csv`, `results_nlp_table.tex`, `fig_nlp.png`, `log.txt`

The outputs from the author's run are included in this repository, so the numbers in the report can be checked
without downloading the data.

## Where each result in the final report comes from

| Report item | Source file |
|---|---|
| Table 1 (full panel, same era vs. post-SOX, top 1%) | `results/results.csv`, `results/confusion_matrices.txt` |
| Figure 1 (SOX and placebo breaks) | SOX rows of `results/results.csv`; `results_nlp/placebo.csv` |
| Table 2 (financial vs. financial + text, paired ΔAUC) | `results_nlp/results_nlp.csv`, `results_nlp/delta_auc.csv` |
| Section 5.4 (large firms, tech firms) | `results/size_subgroups.csv`, `results_nlp/subgroups_sox.csv` |
| Text coefficients, match rate by year | `results_nlp/text_coefficients.csv`, `results_nlp/coverage_by_year.csv` |

## Notes on the method

- Splits: same era = 75/25 random split grouped by firm; SOX = train 1991–2000, test 2003–2008; placebo = train
  1991–1995, test 1998–2000. Training years of frauds that continue into the test period are dropped.
- Text features are word-category shares, length, lexical diversity, and year-over-year changes, each converted to its
  percentile among all 10-Ks of the same fiscal year. Amended 10-Ks are excluded. Only 51% of firm-years match a 10-K,
  so text comparisons use the matched rows only.
- The Beneish M-score is an adapted version: SG&A is not in the panel, so that component is held at its neutral value.
- Beneish was not scored in the placebo period. To score it there, run
  `python fraud_milestone.py --pre_end 1995 --post_start 1998 --post_end 2000 --out results_placebo`
  (the split is still labeled "SOX out-of-time" in that output).
- Models are not tuned; each design uses one split.

## Use of generative AI

Claude (Anthropic) helped scope the project, write and debug these scripts, and draft report text. The author
ran all experiments and checked reported numbers against the outputs.
