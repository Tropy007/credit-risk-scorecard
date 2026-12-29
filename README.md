# Credit Risk Scorecard: Development, Monitoring, and Stress Testing

A points-based credit risk scorecard built the way banks build them: weight-of-evidence binning, information value, a logistic-regression model scaled to points, validation with Gini and KS, risk grades and a cutoff strategy, expected loss, stability monitoring, and scenario stress testing.

**Author:** Oluwatoyin Olawale Akadiri · [oluwatoyinakadiri.com](https://oluwatoyinakadiri.com)

**Notebook:** [`notebooks/credit_risk_scorecard.ipynb`](notebooks/credit_risk_scorecard.ipynb)

## Data
*Default of Credit Card Clients* (Yeh & Lien, 2009), UCI Machine Learning Repository, licensed CC BY 4.0. 30,000 credit card accounts from a Taiwanese bank (April to September 2005) with credit limit, six months of repayment status, bills, and payments. The target is default in the following month (22.1% of accounts). Amounts are in New Taiwan dollars (NT$).

**Sex, marital status, and age are excluded from the model** as protected characteristics under fair-lending rules; sex is used only to monitor approval rates.

## Results (hold-out sample of 9,000 accounts)
| Area | Result |
|---|---|
| Data validation | 7 checks; undocumented EDUCATION/MARRIAGE codes (399 rows) and 1,930 accounts with credit balances recorded and handled |
| Feature selection | 8 behavioral features scored by information value; 6 kept after dropping 2 whose effect flipped sign (overlap with delinquency features) |
| Discrimination | **Gini 0.49, KS 0.40**; gradient-boosting challenger on 20 raw fields: Gini 0.55 |
| Risk grades | Grade E (20% of accounts) defaults at **53.7%** vs about 10% for grades A and B |
| Cutoff strategy | Approving scores of 520+ accepts **71.8%** of accounts and cuts their default rate from 22.1% to **12.6%** |
| Expected loss | PD x LGD x EAD (LGD assumed 80%): **NT$75.8m expected vs NT$80.1m realized** |
| Stability | Score PSI 0.0006 between development and hold-out samples (stable) |
| Stress test | Expected loss **+18%** (adverse) and **+50%** (severe); severe scenario moves score PSI to 0.15 (monitor) |
| Fair lending | Approval rates at cutoff 520: 70.7% male vs 72.6% female (adverse impact ratio 0.97) |

![ROC and KS](images/roc_ks.png)
![Stress test](images/stress_test.png)
![Cutoff strategy](images/cutoff_strategy.png)

## The scorecard
Scaled so that 600 points equals 50:1 good:bad odds and every 20 points doubles the odds. Each feature bin gets integer points; an account's score is the sum. See the points table in the notebook (section 4).

| Feature | Information value |
|---|---|
| Latest repayment status | 0.89 |
| Months delinquent (6 months) | 0.89 |
| Maximum delinquency (6 months) | 0.78 |
| Credit limit | 0.17 |
| Balance trend (6 months) | 0.05 |
| Utilization | 0.04 |

## Interactive dashboard

[![Tableau dashboard](images/tableau_dashboard.jpg)](https://public.tableau.com/app/profile/oluwatoyin.akadiri6432/viz/Credit_Risk_Scorecard_Dashboard/CreditRiskScorecard)

**[Open the interactive dashboard on Tableau Public](https://public.tableau.com/app/profile/oluwatoyin.akadiri6432/viz/Credit_Risk_Scorecard_Dashboard/CreditRiskScorecard)**

The packaged workbook is [`dashboard/Credit_Risk_Scorecard_Dashboard.twbx`](dashboard/Credit_Risk_Scorecard_Dashboard.twbx). [`dashboard/export_dashboard_data.py`](dashboard/export_dashboard_data.py) rebuilds the dashboard tables in `dashboard/data/` from this project's data and code.

### Power BI version

![Power BI report](images/powerbi_report.jpg)

The same analysis rebuilt in the Power BI service on its own semantic model: DAX measures for the Grade E vs Grade A default ratio, total expected loss, and the severe-stress loss uplift, plus model-level formatting. The data workbook, theme, and DAX measures are in [`dashboard/powerbi/`](dashboard/powerbi/).

## R version

[`R/credit_risk_scorecard.R`](R/credit_risk_scorecard.R) rebuilds the main steps in R with dplyr, `glm`, and ggplot2: features, weight-of-evidence binning, logistic regression, points, risk grades, and the 520 cutoff. It uses the same 70/30 split as the notebook ([`data/train_ids.csv`](data/train_ids.csv)), so the results can be compared directly.

| Hold-out sample | Python | R |
|---|---|---|
| Gini | 0.492 | 0.492 |
| KS | 0.398 | 0.398 |
| Accounts approved at 520+ | 71.8% | 71.6% |
| Default rate of approved accounts | 12.6% | 12.6% |

The result depends somewhat on the split: over 20 random splits the Gini averaged 0.51 in both versions, ranging from about 0.48 to 0.55. In the R model summary, balance trend and utilization are not statistically significant once the delinquency features are included.

![Default rate by risk grade](images/r/default_rate_by_grade.png)

## Repository structure
```
├── data/credit_card_default.csv      # UCI data converted from .xls to .csv
├── notebooks/credit_risk_scorecard.ipynb
├── src/scorecard.py                  # binning, WoE/IV, scorecard, metrics, PSI, expected loss, stress scenarios
├── tests/test_scorecard.py           # 9 unit tests
├── R/credit_risk_scorecard.R          # R version (dplyr, glm, ggplot2)
└── images/
```

## How to run
```bash
pip install -r requirements.txt
pytest tests
jupyter notebook notebooks/credit_risk_scorecard.ipynb
Rscript R/credit_risk_scorecard.R      # R version; needs dplyr and ggplot2
```

## Limitations
- One bank, six months in 2005, and no application data: this is a behavioral scorecard for existing customers, not an origination model.
- LGD is assumed (80%), not estimated; the data has no recovery information.
- Stress scenarios are illustrative shocks, not calibrated to macroeconomic forecasts.
- A production model would add out-of-time validation, adverse-action reason codes, and formal model-risk documentation.

## Data citation
Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H

## License
Code: MIT. Data: CC BY 4.0 (UCI).
