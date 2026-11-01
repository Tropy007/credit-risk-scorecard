"""Export the small, pre-aggregated tables behind the Tableau and Power BI dashboards.

Run from the repository root:  python dashboard/export_dashboard_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorecard import (EXCLUDED, Scorecard, apply_scenario, cutoff_table, engineer_features,  # noqa: E402
                       expected_loss, gini, ks_statistic, psi)

OUT = ROOT / "dashboard" / "data"
OUT.mkdir(parents=True, exist_ok=True)
LGD = 0.80

raw = pd.read_csv(ROOT / "data" / "credit_card_default.csv")
X, y = engineer_features(raw), raw["DEFAULT"]
X_tr, X_te, y_tr, y_te, r_tr, r_te = train_test_split(X, y, raw, test_size=0.3, stratify=y, random_state=42)
sc = Scorecard().fit(X_tr, y_tr)
s_tr, s_te = sc.score(X_tr), sc.score(X_te)
cuts = list(np.quantile(s_tr, [0.2, 0.4, 0.6, 0.8]))
grade = pd.cut(s_te, [-np.inf] + cuts + [np.inf], labels=list("EDCBA"))
pd_te = sc.pd_from_score(s_te)
ead = r_te["BILL_AMT1"].clip(lower=0)

grades = pd.DataFrame({"Grade": list("ABCDE")})
grades["Accounts"] = grades["Grade"].map(grade.value_counts()).astype(int)
grades["Default rate"] = grades["Grade"].map(y_te.groupby(grade, observed=False).mean()).round(4)
grades["Average PD"] = grades["Grade"].map(pd_te.groupby(grade, observed=False).mean()).round(4)
grades["Expected loss (NT$ m)"] = grades["Grade"].map(expected_loss(pd_te, ead, LGD).groupby(grade, observed=False).sum() / 1e6).round(1)
grades["Grade"] = "Grade " + grades["Grade"]
grades.to_csv(OUT / "credit_grades.csv", index=False)

iv = sc.iv_table().reset_index().rename(columns={"index": "Feature", "information value": "Information value"})
iv["Feature"] = [f"{i}. {f.replace('_', ' ').replace(' 6m', '').capitalize()}" + ("" if st == "in scorecard" else " (dropped)")
                 for i, (f, st) in enumerate(zip(iv["Feature"], iv["status"]), 1)]
iv[["Feature", "Information value", "status"]].rename(columns={"status": "Status"}).to_csv(OUT / "credit_information_value.csv", index=False)

ct = cutoff_table(s_te, y_te, range(480, 556, 5))
ct = pd.DataFrame({"Cutoff score": ct["cutoff"].astype(str), "Approval rate": ct["approval rate"].round(4),
                   "Default rate of approved": ct["default rate (approved)"].round(4)})
ct.to_csv(OUT / "credit_cutoffs.csv", index=False)

rows = []
for i, (name, (roll, bal, pay)) in enumerate({"Baseline": (0, 0, 0), "Adverse": (0.10, 0.10, 0.15),
                                               "Severe": (0.25, 0.25, 0.35)}.items(), 1):
    st = apply_scenario(r_te, roll, bal, pay, seed=1)
    p = sc.pd_from_score(sc.score(engineer_features(st)))
    rows.append({"Scenario": f"{i}. {name}", "Expected loss (NT$ m)": round(expected_loss(p, st["BILL_AMT1"].clip(lower=0), LGD).sum() / 1e6, 1),
                 "Average PD": round(p.mean(), 4)})
stress = pd.DataFrame(rows)
stress.to_csv(OUT / "credit_stress.csv", index=False)

feats = [c for c in raw.columns if c not in ["ID", "DEFAULT"] + EXCLUDED]
chal = HistGradientBoostingClassifier(random_state=42).fit(r_tr[feats], y_tr)
el, real = expected_loss(pd_te, ead, LGD).sum() / 1e6, (y_te * LGD * ead).sum() / 1e6
kpis = pd.DataFrame({"metric": ["Accounts", "Default rate", "Gini (hold-out)", "KS", "Expected / realized loss (NT$m)", "Severe stress loss"],
                     "value": [f"{len(raw):,}", f"{y.mean():.1%}", f"{gini(y_te, -s_te):.2f}", f"{ks_statistic(y_te, s_te):.2f}",
                               f"{el:.1f} / {real:.1f}",
                               f"{stress.iloc[2, 1] / stress.iloc[0, 1] - 1:+.0%}"]})
kpis.to_csv(OUT / "credit_kpis.csv", index=False)
print(kpis.to_string(index=False)); print(grades.to_string(index=False)); print(stress.to_string(index=False))
print(f"Challenger Gini {gini(y_te, chal.predict_proba(r_te[feats])[:, 1]):.2f} | score PSI {psi(s_tr, s_te):.4f}")
