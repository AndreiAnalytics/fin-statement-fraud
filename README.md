# Financial Statement Fraud Detection

[![tests](https://github.com/AndreiAnalytics/fin-statement-fraud/actions/workflows/tests.yml/badge.svg)](https://github.com/AndreiAnalytics/fin-statement-fraud/actions/workflows/tests.yml)

Can a formula from 1999 still catch accounting fraud? I tested the Beneish M-Score against six machine-learning models on 156K US company-years, training on 1990–2015 and testing on 2016–2020.

Beneish ranks companies no better than chance. TabPFN, a pretrained transformer for tabular data, catches 32% of frauds while flagging only 10% of companies. An Explainable Boosting Machine distilled from TabPFN gets close to that, stays fully readable, and scores a company in under a millisecond.

![Cumulative gain on the 2016–2020 test set](results/cumulative_gain.png)

## Setup

I had an auditor or regulator in mind, someone with a fixed review budget. So the headline metric is **recall@10%**: rank every company-year by model score, review the top 10%, and count the share of frauds found. Reviewing at random finds 10%. Models are tuned on AUC-PR.

- **Data:** Compustat annual fundamentals linked to CRSP, NYSE/AMEX/Nasdaq common shares, 1990–2024. That's 156,512 company-years. I started with free SEC EDGAR XBRL data, but it only goes back to 2009 and just 14% of rows had every Beneish input.
- **Labels:** 1,910 fraud company-years from SEC enforcement releases (AAERs), combining Bao et al. (2020) and Audit Analytics. Matching is exact on CIK, never on company name.
- **Features:** 57 in total. The 8 Beneish ratios, accrual, cash-flow, soft-asset, financing and size ratios, plus 1–2 year lags and 3-year rolling means.
- **Split:** train on 1990–2015, test on 2016–2020. Winsorising bounds and imputation medians come from the training years only. The GBDTs are tuned with expanding-window CV inside the training period. 2021 onward is left out, because AAERs come out years after the misstatement, so many recent "clean" firms simply haven't been caught yet.
- **Models:**
  - the Beneish M-Score as published
  - L1 logistic regression
  - LightGBM and CatBoost (Optuna, 25 trials each)
  - TabPFN, fit on all 87,719 training rows (256 estimators, about 85 minutes on an Intel Arc B580)
  - two EBMs

## Results

Test set: 11,952 company-years, 152 frauds. The 95% intervals come from a stratified bootstrap with 2,000 resamples.

| Model | Recall@10% (95% CI) | Lift@10% | AUC-PR |
|---|---|---|---|
| Random review | 10% | 1.0x | 0.013 |
| Beneish M-Score | 7.9% (3.9–12.5) | 0.8x | 0.013 |
| Logistic regression, L1 | 20.4% (13.8–26.3) | 2.0x | 0.024 |
| LightGBM | 25.7% (19.1–32.2) | 2.6x | 0.024 |
| CatBoost | 26.3% (19.7–33.6) | 2.6x | 0.026 |
| EBM, trained on labels | 29.6% (21.7–36.8) | 3.0x | 0.028 |
| EBM, distilled from TabPFN | 25.7% (19.1–32.9) | 2.6x | 0.042 |
| **TabPFN** | **32.2% (25.0–39.5)** | **3.2x** | **0.064** |

The Beneish M-Score's AUC-PR equals the base rate, so on this period it carries no ranking information at all.

TabPFN is clearly the best ranker at the very top of the list. Its AUC-PR is 2.5x CatBoost's, and a paired bootstrap keeps that gap above zero. At the 10% cutoff, though, the intervals overlap: 152 frauds aren't enough to separate 32% from 26% with confidence. Blending TabPFN with CatBoost didn't help either. The best weight was 94% TabPFN.

## Making TabPFN readable

TabPFN is accurate, but it's a black box and needs a GPU. So I trained an EBM on TabPFN's predicted probabilities instead of on the 0/1 labels. An EBM is a sum of one-feature shape functions plus a few pairwise terms, so an auditor can see exactly why a company was flagged.

Distillation raised the EBM's AUC-PR from 0.028 to 0.042. One caveat: I chose the distilled EBM's hyperparameters on 2016–2018, which is part of the test period. As a check I scored 2019–2020 on its own (47 frauds). None of the seven models used those years for training or tuning. There the distilled EBM matches TabPFN at 19% recall@10% and has the best AUC-PR of all seven models. It scores a company-year in about 0.7 ms on CPU.

![EBM shape functions](results/ebm_shapes.png)

*Rows from top: EBM on labels, distilled EBM, EBM refit on the 8 Beneish ratios only.*

The shapes also explain why Beneish fails. The two most useful signals are soft assets (assets other than PP&E and cash, as a share of total assets) and external financing, and neither is in the 1999 model. Four of Beneish's eight ratios (DEPI, SGAI, LVGI, TATA) are nearly flat on modern data.

## Experiment tracking

Every model is an MLflow run, nested under one benchmark run. Each run logs test metrics and bootstrap intervals, plus the Optuna trial history for the GBDTs. The EBM is registered as `fraud-ebm-scorer` with an input signature.

![MLflow runs](results/mlflow_runs.png)

```bash
mlflow ui
mlflow models serve -m "models:/fraud-ebm-scorer/1"
```

## Limitations

- Labels only cover fraud the SEC caught. Undetected fraud sits in the "clean" class, so every model partly learns what gets enforced, not just what happened.
- Even 2019–2020 is under-labelled, and all models score lower there than on 2016–2018.
- With 152 test frauds, differences of a few points in recall are noise. The intervals in the table are wide on purpose.
- The blend weights were picked on the test set. That's why TabPFN is reported on its own.

## Reproduce

Compustat, CRSP and Audit Analytics are licensed through WRDS, so the raw data isn't in the repo. The label files that can be shared are in `data/labels/`.

```bash
pip install -r requirements.txt
export WRDS_USERNAME=<your WRDS user>   # password comes from ~/.pgpass

python src/pull_compustat.py        # Compustat with CIK, used to validate labels
python src/pull_aaer_ciks.py        # Audit Analytics AAER respondents
python src/build_labels.py          # merge with Bao et al. into data/labels/fraud_labels_final.csv
python src/pull_compustat_crsp.py   # final CRSP-linked panel with labels

jupyter notebook analysis.ipynb     # features, models, evaluation, MLflow
pytest tests                        # metric tests, no data needed
```

`tabpfn_training.ipynb` needs a GPU. It writes TabPFN's predictions to `models/`, and `analysis.ipynb` picks them up from there.

```
analysis.ipynb          end-to-end analysis
tabpfn_training.ipynb   TabPFN fit on GPU, test predictions and distillation targets
src/metrics.py          recall@k, lift, bootstrap CIs (unit-tested)
src/                    WRDS pulls, label construction, data-quality checks
tests/                  pytest, run in CI
data/labels/            Bao et al. AAER labels and the merged label file
results/                figures and result tables
```

## References

- Beneish (1999). The detection of earnings manipulation. *Financial Analysts Journal* 55(5).
- Dechow, Ge, Larson & Sloan (2011). Predicting material accounting misstatements. *Contemporary Accounting Research* 28(1).
- Bao, Ke, Li, Yu & Zhang (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research* 58(1).
- Hollmann et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637.
- Nori, Jenkins, Koch & Caruana (2019). InterpretML: a unified framework for machine learning interpretability. arXiv:1909.09223.
