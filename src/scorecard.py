"""Credit risk scorecard toolkit.

Weight-of-evidence (WoE) binning, information value (IV), a logistic-regression
scorecard scaled to points, performance metrics (Gini, KS), stability (PSI),
risk grades, expected loss, and scenario stress testing.

Convention: target = 1 means default ("bad"). WoE = ln(%good / %bad), so a
positive WoE marks a safer-than-average bin and a higher score means lower risk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
# Not used in the scorecard: protected characteristics under fair-lending rules.
EXCLUDED = ["SEX", "MARRIAGE", "AGE"]


# --------------------------------------------------------------------------- data
def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Data quality checks on the raw file. Returns one row per check."""
    checks = [
        ("ID is unique", df["ID"].is_unique, int(df["ID"].duplicated().sum())),
        ("No missing values", not df.isna().any().any(), int(df.isna().sum().sum())),
        ("Target is 0/1", set(df["DEFAULT"].unique()) <= {0, 1}, int((~df["DEFAULT"].isin([0, 1])).sum())),
        ("Credit limit is positive", bool((df["LIMIT_BAL"] > 0).all()), int((df["LIMIT_BAL"] <= 0).sum())),
        ("EDUCATION uses documented codes 1-4", bool(df["EDUCATION"].isin([1, 2, 3, 4]).all()),
         int((~df["EDUCATION"].isin([1, 2, 3, 4])).sum())),
        ("MARRIAGE uses documented codes 1-3", bool(df["MARRIAGE"].isin([1, 2, 3]).all()),
         int((~df["MARRIAGE"].isin([1, 2, 3])).sum())),
        ("Bill amounts are non-negative", bool((df[BILL_COLS] >= 0).all().all()), int((df[BILL_COLS] < 0).any(axis=1).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "rows affected"])


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Behavioral features a credit analyst would use. Negative bills (credit balances) count as zero."""
    out = pd.DataFrame(index=df.index)
    bills = df[BILL_COLS].clip(lower=0)
    out["pay_status_latest"] = df["PAY_1"].clip(-2, 2)  # -2 no use, -1 paid in full, 0 revolving, 1, 2+ months late
    out["max_delinquency_6m"] = df[PAY_COLS].max(axis=1).clip(lower=0)
    out["months_delinquent_6m"] = (df[PAY_COLS] > 0).sum(axis=1)
    out["utilization"] = (bills["BILL_AMT1"] / df["LIMIT_BAL"]).clip(0, 1.5)
    out["avg_utilization_6m"] = (bills.mean(axis=1) / df["LIMIT_BAL"]).clip(0, 1.5)
    out["payment_ratio_6m"] = (df[PAYAMT_COLS].sum(axis=1) / bills.sum(axis=1).replace(0, np.nan)).fillna(1.0).clip(0, 2)
    out["balance_trend_6m"] = ((bills["BILL_AMT1"] - bills["BILL_AMT6"]) / df["LIMIT_BAL"]).clip(-1, 1)
    out["credit_limit"] = df["LIMIT_BAL"]
    return out


CATEGORICAL = {"pay_status_latest", "max_delinquency_6m", "months_delinquent_6m"}


# ------------------------------------------------------------------------ binning
def _bin_table(codes: pd.Series, y: pd.Series, labels: list[str]) -> pd.DataFrame:
    t = pd.DataFrame({"bin": codes, "y": y}).groupby("bin", observed=False)["y"].agg(["count", "sum"])
    t = t.reindex(range(len(labels)), fill_value=0)
    t.index = labels
    t.columns = ["accounts", "defaults"]
    t["goods"] = t["accounts"] - t["defaults"]
    t["default rate"] = t["defaults"] / t["accounts"].replace(0, np.nan)
    good_share = (t["goods"] + 0.5) / (t["goods"].sum() + 0.5)  # +0.5 avoids log(0) in empty cells
    bad_share = (t["defaults"] + 0.5) / (t["defaults"].sum() + 0.5)
    t["woe"] = np.log(good_share / bad_share)
    t["iv"] = (good_share - bad_share) * t["woe"]
    return t


def _is_monotonic(rates: pd.Series) -> bool:
    r = rates.dropna().values
    return bool(np.all(np.diff(r) >= 0) or np.all(np.diff(r) <= 0))


@dataclass
class FeatureBins:
    name: str
    kind: str                     # "numeric" or "categorical"
    edges: list[float] | None     # numeric: bin edges incl. -inf/inf
    categories: list | None       # categorical: sorted values
    table: pd.DataFrame

    @property
    def iv(self) -> float:
        return float(self.table["iv"].sum())

    def codes(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            return pd.Series(pd.cut(x, self.edges, labels=False, include_lowest=True), index=x.index).astype(int)
        # unseen categories map to the nearest known one
        cats = np.array(self.categories)
        return x.map(lambda v: int(np.abs(cats - v).argmin()))

    def woe(self, x: pd.Series) -> pd.Series:
        return self.codes(x).map(dict(enumerate(self.table["woe"].values)))


def fit_bins(x: pd.Series, y: pd.Series, name: str, max_bins: int = 6, min_share: float = 0.05) -> FeatureBins:
    """Categorical: one bin per value (small values merged into neighbors).
    Numeric: quantile bins, reduced until the default rate is monotonic."""
    if name in CATEGORICAL:
        cats = sorted(x.unique())
        # merge the top categories while they hold less than min_share of accounts
        while len(cats) > 2 and (x >= cats[-1]).mean() < min_share:
            cats = cats[:-1]
        labels = [str(c) if i < len(cats) - 1 else f"{c}+" for i, c in enumerate(cats)]
        fb = FeatureBins(name, "categorical", None, cats, pd.DataFrame())
        fb.table = _bin_table(x.clip(upper=cats[-1]).map({c: i for i, c in enumerate(cats)}), y, labels)
        return fb
    for n in range(max_bins, 1, -1):
        _, edges = pd.qcut(x, n, retbins=True, duplicates="drop")
        edges = [-np.inf] + list(edges[1:-1]) + [np.inf]
        labels = [f"({edges[i]:,.2f}, {edges[i + 1]:,.2f}]" for i in range(len(edges) - 1)]
        codes = pd.Series(pd.cut(x, edges, labels=False, include_lowest=True), index=x.index)
        table = _bin_table(codes, y, labels)
        if _is_monotonic(table["default rate"]) and (table["accounts"] / len(x)).min() >= min_share:
            return FeatureBins(name, "numeric", edges, None, table)
    return FeatureBins(name, "numeric", edges, None, table)


# ---------------------------------------------------------------------- scorecard
@dataclass
class Scorecard:
    """Logistic regression on WoE features, scaled so that `base_score` points
    means `base_odds`:1 good:bad odds and every `pdo` points doubles the odds."""
    base_score: float = 600
    base_odds: float = 50
    pdo: float = 20
    min_iv: float = 0.02
    bins: dict[str, FeatureBins] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    model: LogisticRegression | None = None
    dropped_wrong_sign: list[str] = field(default_factory=list)

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        self.bins = {c: fit_bins(X[c], y, c) for c in X.columns}
        self.features = [c for c, b in self.bins.items() if b.iv >= self.min_iv]
        self.dropped_wrong_sign = []
        while True:
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(self.woe(X), y)
            # With WoE = ln(good/bad), every coefficient should be negative. A positive one
            # means the feature's effect flipped because it overlaps with others, so drop it.
            coefs = pd.Series(self.model.coef_[0], index=self.features)
            if (coefs <= 0).all():
                return self
            worst = coefs.idxmax()
            self.dropped_wrong_sign.append(worst)
            self.features.remove(worst)

    def woe(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: self.bins[c].woe(X[c]) for c in self.features}, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        iv = pd.Series({c: b.iv for c, b in self.bins.items()}).sort_values(ascending=False)
        strength = pd.cut(iv, [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf], labels=["not useful", "weak", "medium", "strong", "very strong"])
        status = pd.Series("in scorecard", index=iv.index)
        status[iv < self.min_iv] = "dropped: low IV"
        status[iv.index.isin(self.dropped_wrong_sign)] = "dropped: overlaps other features (wrong sign)"
        return pd.DataFrame({"information value": iv.round(3), "strength": strength, "status": status})

    def points_table(self) -> pd.DataFrame:
        """Integer points for every bin of every feature: the scorecard itself."""
        b0, n = self.model.intercept_[0], len(self.features)
        rows = []
        for coef, c in zip(self.model.coef_[0], self.features):
            t = self.bins[c].table
            pts = -self.factor * coef * t["woe"] + (self.offset - self.factor * b0) / n
            rows += [{"feature": c, "bin": i, "accounts": int(t.loc[i, "accounts"]),
                      "default rate": t.loc[i, "default rate"], "woe": t.loc[i, "woe"], "points": int(round(p))}
                     for i, p in pts.items()]
        return pd.DataFrame(rows)

    def score(self, X: pd.DataFrame) -> pd.Series:
        pts = self.points_table()
        total = pd.Series(0, index=X.index, dtype=float)
        for c in self.features:
            lookup = dict(enumerate(pts.loc[pts.feature == c, "points"].values))
            total += self.bins[c].codes(X[c]).map(lookup)
        return total

    def pd_from_score(self, score: pd.Series) -> pd.Series:
        return 1 / (1 + np.exp((score - self.offset) / self.factor))

    def predict_pd(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict_proba(self.woe(X))[:, 1], index=X.index)


# ------------------------------------------------------------------------ metrics
def gini(y, risk) -> float:
    """Gini = 2*AUC - 1, with `risk` higher for riskier accounts."""
    return 2 * roc_auc_score(y, risk) - 1


def ks_statistic(y, score) -> float:
    """Maximum gap between the cumulative score distributions of goods and bads."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort_values("s")
    cum_bad = d["y"].cumsum() / d["y"].sum()
    cum_good = (1 - d["y"]).cumsum() / (1 - d["y"]).sum()
    return float((cum_bad - cum_good).abs().max())


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index. <0.10 stable, 0.10-0.25 monitor, >0.25 significant shift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


def risk_grades(score: pd.Series, y: pd.Series, cutoffs: list[float]) -> pd.DataFrame:
    """Grade A (safest) to E by score cutoffs (ascending list of 4 cutoffs)."""
    labels = ["E", "D", "C", "B", "A"]
    grade = pd.cut(score, [-np.inf] + list(cutoffs) + [np.inf], labels=labels)
    t = pd.DataFrame({"grade": grade, "y": y}).groupby("grade", observed=False)["y"].agg(["count", "mean"])
    t.columns = ["accounts", "default rate"]
    t["share of accounts"] = t["accounts"] / t["accounts"].sum()
    return t.loc[labels[::-1]]


def cutoff_table(score: pd.Series, y: pd.Series, cutoffs) -> pd.DataFrame:
    """Approve accounts scoring at or above each cutoff: approval rate vs default rate among approved."""
    rows = []
    for c in cutoffs:
        ok = score >= c
        rows.append({"cutoff": c, "approval rate": ok.mean(), "default rate (approved)": y[ok].mean(),
                     "defaults avoided": int(y[~ok].sum()), "goods declined": int((1 - y[~ok]).sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- loss and stress
def expected_loss(pd_: pd.Series, ead: pd.Series, lgd: float) -> pd.Series:
    """EL = PD x LGD x EAD per account."""
    return pd_ * lgd * ead


def apply_scenario(raw: pd.DataFrame, roll_rate: float, balance_shock: float, payment_shock: float,
                   seed: int = 0) -> pd.DataFrame:
    """Stress a raw portfolio: a share of current accounts rolls one month delinquent,
    balances grow, and repayments shrink. Returns a stressed copy."""
    rng = np.random.default_rng(seed)
    s = raw.copy()
    current = s["PAY_1"] <= 0
    roll = current & (rng.random(len(s)) < roll_rate)
    s.loc[roll, "PAY_1"] = 1
    s[BILL_COLS] = s[BILL_COLS] * (1 + balance_shock)
    s[PAYAMT_COLS] = s[PAYAMT_COLS] * (1 - payment_shock)
    return s
