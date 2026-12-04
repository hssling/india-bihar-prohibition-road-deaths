"""Synthetic difference-in-differences for Bihar's prohibition (April 2016), with in-space placebo inference.

Estimator (Arkhangelsky et al. 2021), Eq. (1): tau = argmin sum_{s,t} (y_st - mu - alpha_s - beta_t - W_st tau)^2 w_s l_t,
with unit weights w (comparison states matched to Bihar's pre-policy path) and time weights l (pre-policy months
matched to the post-policy period). Outcome: log(1 + monthly deaths) minus a state x calendar-month mean computed from
untreated months only (SEASON=untreated, primary): the treated unit's means use its months before April 2016, the
comparison states' means use January 2014 - December 2018. No treated month enters the seasonal adjustment, which
mirrors the imputation estimator. Sensitivity: SEASON=all (2014-2018 means for every state, as first specified) and
SEASON=pre (January 2014 - March 2016 means for every state).
Comparison states: the 25 used in the Bayesian model (averaging >= 10 deaths a month, January 2014 - August 2019,
excluding the five states with their own alcohol-policy regimes). DROP=neighbours removes the three states bordering
Bihar (Jharkhand, Uttar Pradesh, West Bengal) from donors and placebo pool, to check for cross-border spillover.
Inference: each of the 16 comparison states averaging >= 100 deaths a month is treated in turn (Bihar excluded);
rank p = (# |placebo| >= |Bihar| + 1) / 17; placebo standard error = SD of the placebo estimates (the placebo
variance estimator recommended by Arkhangelsky et al. for a single treated unit).
Pre-policy fit: RMSE between Bihar's pre-policy path and its weighted synthetic comparison (after the level shift),
compared with the same quantity for the placebo states.
Outputs: outputs/sdid_bihar{sfx}.csv, outputs/sdid_weights{sfx}.csv (primary window Apr-Dec 2016), outputs/sdid_fit{sfx}.csv
"""
import pathlib, sys
import numpy as np, pandas as pd

P = pathlib.Path(__file__).resolve().parents[1]
F = P
sys.path.insert(0, str(F / "src"))
from sdid import sdid                                              # noqa: E402  (estimator shared with the fines study)

import os
SEASON = os.environ.get("SEASON", "untreated")
DROP = os.environ.get("DROP", "") == "neighbours"
NEIGH = ["Jharkhand", "Uttar Pradesh", "West Bengal"]
raw = pd.read_csv(F / "data/rai_state_month_2014_2024.csv", parse_dates=["date"])
raw = raw[(raw.date >= "2014-01-01") & (raw.date <= "2018-12-01")].copy()
raw["y"] = np.log1p(raw.killed)
size = pd.read_csv(F / "data/rai_state_month_2014_2024.csv", parse_dates=["date"]).query("date <= '2019-08-01'").groupby("state").killed.mean()
L = raw.pivot(index="state", columns="date", values="y")
REAL = pd.Timestamp("2016-04-01")


def deseason(treated):
    """Subtract state x calendar-month means; the treated unit's from its untreated months only (SEASON=untreated)."""
    out = {}
    for s in L.index:
        v = L.loc[s]
        if SEASON == "pre" or (SEASON == "untreated" and s == treated):
            ref = v[v.index < REAL]
        else:
            ref = v
        mm = ref.groupby(ref.index.month).mean()
        out[s] = v - mm.reindex(v.index.month).values
    return pd.DataFrame(out).T


EXCL = ["Gujarat", "Nagaland", "Mizoram", "Manipur", "Kerala"]
SPECS = [("Apr-Dec 2016", "2016-04-01", "2014-01-01", "2016-12-01"),
         ("Apr 2016-Mar 2017", "2016-04-01", "2014-01-01", "2017-03-01"),
         ("Apr 2016-Dec 2017", "2016-04-01", "2014-01-01", "2017-12-01"),
         ("placebo date Apr 2015", "2015-04-01", "2014-01-01", "2016-03-01")]


def fit_rmse(M, n_co, npre, om):
    """RMSE of treated pre-path minus weighted control pre-path, after removing the mean gap (SDID's unit effect)."""
    gap = M[n_co:, :npre].mean(0) - om @ M[:n_co, :npre]
    return float(np.sqrt(((gap - gap.mean()) ** 2).mean()))


rows, wrows, frows = [], [], []
for lab, t0, a, b in SPECS:
    t0, a, b = map(pd.Timestamp, (t0, a, b))
    cols = [d for d in L.columns if a <= d <= b]
    donors = [s for s in L.index if s != "Bihar" and s not in EXCL and size[s] >= 10 and L.loc[s, cols].notna().all() and not (DROP and s in NEIGH)]
    assert len(donors) == (22 if DROP else 25), len(donors)
    npre = sum(d < t0 for d in cols)
    Y = deseason("Bihar")
    M = Y.loc[donors + ["Bihar"], cols].values
    tau, om, lam = sdid(M, len(donors), npre)
    pool = [s for s in donors if size[s] >= 100]
    plac, prm = [], []
    for s in pool:
        rest = [d for d in donors if d != s]
        Mp = deseason(s).loc[rest + [s], cols].values
        tp, omp, _ = sdid(Mp, len(rest), npre)
        plac.append(tp); prm.append(fit_rmse(Mp, len(rest), npre, omp))
    plac = np.array(plac); se = plac.std(ddof=1)
    rmse_b = fit_rmse(M, len(donors), npre, om)
    rows.append(dict(window=lab, tau_log=tau, pct=100 * np.expm1(tau), lo=100 * np.expm1(tau - 1.96 * se), hi=100 * np.expm1(tau + 1.96 * se),
                     placebo_se_log=se, n_donors=len(donors), n_placebo=len(pool),
                     p_rank=(np.sum(np.abs(plac) >= abs(tau)) + 1) / (len(pool) + 1)))
    frows.append(dict(window=lab, pre_rmse_bihar=rmse_b, pre_rmse_placebo_median=float(np.median(prm)),
                      pre_rmse_placebo_min=float(np.min(prm)), pre_rmse_placebo_max=float(np.max(prm)),
                      top_time_weights=";".join(f"{cols[i].strftime('%Y-%m')}:{lam[i]:.2f}" for i in np.argsort(-lam)[:4]),
                      n_time_weights_gt_0=int((lam > 1e-3).sum()), n_unit_weights_gt_0=int((om > 1e-3).sum()),
                      max_unit_weight=float(om.max())))
    if lab == "Apr-Dec 2016":
        wrows = pd.DataFrame({"state": donors, "weight": om, "mean_deaths": [size[s] for s in donors]})
out = pd.DataFrame(rows).assign(season=SEASON)
sfx = ("" if SEASON == "untreated" else f"_season_{SEASON}") + ("_no_neighbours" if DROP else "")
out.to_csv(P / f"outputs/sdid_bihar{sfx}.csv", index=False)
pd.DataFrame(frows).to_csv(P / f"outputs/sdid_fit{sfx}.csv", index=False)
wrows.sort_values("weight", ascending=False).to_csv(P / f"outputs/sdid_weights{sfx}.csv", index=False)
print(out.round(4).to_string(index=False))
print(pd.DataFrame(frows).round(4).to_string(index=False))
