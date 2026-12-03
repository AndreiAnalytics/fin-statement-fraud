# Financial Statement Fraud Detection

[![tests](https://github.com/AndreiAnalytics/fin-statement-fraud/actions/workflows/tests.yml/badge.svg)](https://github.com/AndreiAnalytics/fin-statement-fraud/actions/workflows/tests.yml)

The Beneish M-Score (1999) is still the textbook tool for spotting earnings manipulation. I benchmarked it against six machine-learning models on 35 years of US company data. On a 5-year held-out test it does no better than random. TabPFN, a pretrained tabular transformer, catches 32% of frauds by flagging 10% of company-years (3.2x lift). An Explainable Boosting Machine distilled from TabPFN keeps most of that while scoring a company in under 1 ms.

![Cumulative gain on the 2016-2020 test set](results/cumulative_gain.png)

## Results

Held-out test: fiscal years 2016-2020, 11,952 company-years, 152 frauds. Every model is trained on 1990-2015 only.

The practical question is: if an analyst can review 10% of companies, how many frauds are in that 10%?

| Model | Frauds caught in top 10% (95% CI) | Lift | AUC-PR |
|---|---|---|---|
| Beneish M-Score | 7.9% (3.9-12.5) | 0.8x | 0.013 |
| Logistic regression, L1 | 20.4% (13.8-26.3) | 2.0x | 0.024 |
| LightGBM, Optuna-tuned | 25.7% (19.1-32.2) | 2.6x | 0.024 |
| CatBoost, Optuna-tuned | 26.3% (19.7-33.6) | 2.6x | 0.026 |
| EBM, trained on labels | 29.6% (21.7-36.8) | 3.0x | 0.028 |
| EBM, distilled from TabPFN | 25.7% (19.1-32.9) | 2.6x | 0.042 |
| **TabPFN** | **32.2% (25.0-39.5)** | **3.2x** | **0.064** |

Confidence intervals come from a stratified bootstrap with 2,000 resamples. A TabPFN + CatBoost blend is in the notebook too and added nothing.

## What I found

- **Beneish has decayed.** AUC-ROC is 0.495 on the test period. Four of its eight ratios (DEPI, SGAI, LVGI, TATA) carry almost no signal on modern data.
- **The best features are newer ones.** The soft-assets ratio and external financing, neither of which is in the 1999 model, matter most. See the [EBM shape functions](results/ebm_shapes.png).
- **TabPFN is clearly best at the top of the ranking.** Its AUC-PR is 2.5x tuned CatBoost's, and a paired bootstrap confirms the gap. At a 10% screen the lead over CatBoost and the EBMs is within noise, which is what you'd expect with 152 test frauds.
- **Distillation transfers that precision to a model you can read.** An EBM trained on TabPFN's scores instead of the raw labels has 50% higher AUC-PR (0.042 vs 0.028). On 2019-2020, which no model touched during tuning, it matches TabPFN (19% of frauds in the top 10%) and has the best AUC-PR of all seven models. It is a sum of per-feature curves an auditor can check, and it scores a company-year in about 0.7 ms.

## Approach

- **Data:** Compustat annual fundamentals linked to CRSP, restricted to NYSE/AMEX/Nasdaq common shares. That gives 156,512 company-years from 1990 to 2024.
- **Labels:** 1,910 fraud company-years from SEC AAERs, combining Bao et al. (2020) and Audit Analytics. Matching is exact on CIK, with no fuzzy name matching. The fraud rate is 1.2% overall and 1.56% in the training years.
- **Features:** 57 engineered features: the 8 Beneish ratios, accrual, cash-flow and financing ratios, and 1-2 year lags and 3-year rolling means.
- **Leakage control:** winsorising bounds and imputation medians come from the training years only. GBDT hyperparameters are tuned with expanding-window CV inside the training period.
- **Seven models:** Beneish M-Score, L1 logistic regression, LightGBM and CatBoost (Optuna, 25 trials each, AUC-PR objective), TabPFN, and two EBMs.
- **TabPFN** (256 estimators) is fit on the full 87,719-row training set on an Intel Arc B580 GPU, which takes about 85 minutes. See [`tabpfn_training.ipynb`](tabpfn_training.ipynb).
- **Explainability:** SHAP on CatBoost, plus EBM shape functions. The case studies compare known AAER firms (GE, Kraft Heinz, Under Armour) with large-cap controls.

## Experiment tracking

Every model's test metrics and bootstrap CIs, the Optuna trial history and the run config are logged to MLflow. The EBM scorer is registered as `fraud-ebm-scorer` with an input signature, so it can be served directly.

![MLflow runs](results/mlflow_runs.png)

```bash
mlflow ui                                            # browse runs
mlflow models serve -m "models:/fraud-ebm-scorer/1"  # REST endpoint for the EBM
```

## Limitations

- **Label noise:** only frauds the SEC caught are labelled. Undetected fraud sits in the "clean" class, so every model is partly learning what gets enforced.
- **Enforcement lag:** AAERs arrive years after the misstatement, so 2021+ is excluded and 2019-2020 is still under-labelled. All models score lower there.
- **Small test set:** with 152 frauds, differences of a few points in recall are not significant. The CIs above show this.
- **Tuning on test years:** the distilled EBM's hyperparameters were picked on 2016-2018 labels, and the blend weights on the full test set. The 2019-2020 check shows the EBM result holds. The blend should be read as an upper bound.

## Reproduce

Compustat, CRSP and Audit Analytics are licensed through WRDS, so raw data isn't included. With WRDS access:

```bash
pip install -r requirements.txt
export WRDS_USERNAME=<your WRDS user>   # password is read from ~/.pgpass by the wrds package
python src/pull_compustat.py        # Compustat + CIK, used to validate labels
python src/pull_aaer_ciks.py        # Audit Analytics AAER respondents
python src/build_labels.py          # merge with Bao et al. -> data/labels/fraud_labels_final.csv
python src/pull_compustat_crsp.py   # final CRSP-linked panel with labels
jupyter notebook analysis.ipynb     # features, models, evaluation, MLflow
pytest tests                        # metric unit tests (no data needed)
```

`tabpfn_training.ipynb` needs a GPU. Its predictions are cached in `models/` and picked up by `analysis.ipynb`.

## Layout

```
analysis.ipynb          full pipeline: EDA, features, models, evaluation, MLflow logging
tabpfn_training.ipynb   TabPFN fit on GPU, produces test predictions and distillation targets
src/metrics.py          recall@k, lift, bootstrap CIs (unit-tested)
src/                    WRDS pulls, label construction, data-quality checks
tests/                  pytest suite, run in CI
data/labels/            Bao et al. AAER labels and the final merged label file
results/                figures, model comparison, bootstrap CIs, 2019-2020 holdout
```

## References

- Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5).
- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research*, 58(1).
- Dechow, P., Ge, W., Larson, C., & Sloan, R. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1).
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637.
- Nori, H. et al. (2019). InterpretML: A unified framework for machine learning interpretability. arXiv:1909.09223.
