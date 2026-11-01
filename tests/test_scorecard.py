import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scorecard import (Scorecard, apply_scenario, engineer_features, fit_bins, ks_statistic,  # noqa: E402
                       psi, validate_raw)


@pytest.fixture
def toy():
    """Synthetic portfolio where risk rises with x1 and falls with x2."""
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "noise": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-1.2 + 1.2 * X.x1 - 0.8 * X.x2)))
    return X, pd.Series((rng.random(n) < p).astype(int))


def test_woe_bins_are_monotonic_and_iv_positive(toy):
    X, y = toy
    b = fit_bins(X.x1, y, "x1")
    rates = b.table["default rate"].values
    assert np.all(np.diff(rates) >= 0)          # risk rises with x1
    assert b.iv > 0.3
    assert b.table["accounts"].sum() == len(X)


def test_noise_feature_is_dropped(toy):
    X, y = toy
    sc = Scorecard().fit(X, y)
    assert "noise" not in sc.features
    assert set(sc.features) == {"x1", "x2"}


def test_all_coefficients_have_expected_sign(toy):
    X, y = toy
    sc = Scorecard().fit(X, y)
    assert (sc.model.coef_[0] <= 0).all()


def test_higher_score_means_lower_risk(toy):
    X, y = toy
    sc = Scorecard().fit(X, y)
    s = sc.score(X)
    assert s[y == 0].mean() > s[y == 1].mean()
    # points-based PD stays close to the model's PD (gap comes only from rounding points)
    assert (sc.pd_from_score(s) - sc.predict_pd(X)).abs().max() < 0.05


def test_score_scaling_matches_pdo():
    sc = Scorecard(base_score=600, base_odds=50, pdo=20)
    # at the base score the PD is 1/(1+50); 20 points higher, the odds double
    assert sc.pd_from_score(pd.Series([600.0]))[0] == pytest.approx(1 / 51)
    assert sc.pd_from_score(pd.Series([620.0]))[0] == pytest.approx(1 / 101)


def test_ks_and_psi_edge_cases():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, [6, 5, 4, 3, 2, 1]) == pytest.approx(1.0)   # perfect separation
    x = np.random.default_rng(1).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)
    assert psi(x, x + 1) > 0.25                                       # a large shift is flagged


def _raw(n=50):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"ID": range(n), "LIMIT_BAL": rng.integers(1, 10, n) * 10000, "SEX": 1, "EDUCATION": 2,
                       "MARRIAGE": 1, "AGE": 30, "DEFAULT": rng.integers(0, 2, n)})
    for i in range(1, 7):
        df[f"PAY_{i}"] = rng.integers(-2, 3, n)
        df[f"BILL_AMT{i}"] = rng.integers(0, 50000, n)
        df[f"PAY_AMT{i}"] = rng.integers(0, 5000, n)
    return df


def test_validation_flags_bad_codes():
    df = _raw()
    df.loc[0, "EDUCATION"] = 0
    v = validate_raw(df).set_index("check")
    assert not v.loc["EDUCATION uses documented codes 1-4", "passed"]
    assert v.loc["ID is unique", "passed"]


def test_features_exclude_protected_characteristics():
    feats = engineer_features(_raw())
    assert not {"SEX", "MARRIAGE", "AGE"} & set(feats.columns)


def test_stress_scenario_worsens_portfolio():
    df = _raw(500)
    s = apply_scenario(df, roll_rate=0.5, balance_shock=0.2, payment_shock=0.3, seed=0)
    assert (s["PAY_1"] > 0).mean() > (df["PAY_1"] > 0).mean()
    assert s["BILL_AMT1"].sum() > df["BILL_AMT1"].sum()
    assert s["PAY_AMT1"].sum() < df["PAY_AMT1"].sum()
