"""Fixed-effects difference-in-differences for Bihar's prohibition: explicit models, assumption checks and
inference that does not rely on robust standard errors with a single treated state.

Sample: Bihar and the 16 comparison states averaging >= 100 road deaths a month (Gujarat, Kerala, Manipur, Mizoram
and Nagaland excluded), January 2014 to December 2017; outcome y_st = log(monthly deaths).

(A) Imputation estimator (Borusyak, Jaravel and Spiess 2024), Eq. (2):
      y_st = alpha_{s,m(t)} + delta_t + lambda * D_s * t + eps_st,
    fitted by OLS to untreated observations only (all comparison-state months, Bihar before April 2016).
    alpha_{s,m}: state x calendar-month effects; delta_t: month effects; lambda: Bihar-specific linear trend
    (omitted in the no-trend version). Bihar's post-ban counterfactual is predicted from the fitted model and the
    effect for a period is the mean of (y - y_hat) over its months, reported as 100*(exp(.)-1).
    Because the trend is estimated from untreated data only, post-ban dynamics cannot bend it, and with one adoption
    date and never-treated comparisons there are no comparisons between already-treated units.
(B) Seasonal-difference event study (Callaway-Sant'Anna-type group-time comparisons with a same-calendar-month base),
    Eq. (3): D_t = [y_Bt - y_B,t-12] - mean_c[y_ct - y_c,t-12], averaged by quarter. Leads (Jan 2015 - Mar 2016)
    test parallel trends and anticipation; their mean is Bihar's differential annual growth.
(C) Inference by in-space placebos: every comparison state is treated in turn (Bihar dropped) and the same estimator
    is applied. Placebo standard error = SD of the 16 placebo estimates (Arkhangelsky et al. 2021, placebo variance);
    rank p = (#|placebo| >= |Bihar| + 1)/17; Conley-Taber-type interval from placebo quantiles.
(D) Residual diagnostics of model (A): normality, heteroskedasticity, serial correlation, linearity of the trend.
Outputs: outputs/did/*.csv, outputs/did/residuals.csv
"""
import pathlib, json
import numpy as np, pandas as pd
from scipy import stats

P = pathlib.Path(__file__).resolve().parents[1]
F = P
O = P / "outputs/did"; O.mkdir(parents=True, exist_ok=True)
EXCL = ["Gujarat", "Kerala", "Mizoram", "Nagaland", "Manipur"]
T0 = pd.Timestamp("2016-04-01")
raw = pd.read_csv(F / "data/rai_state_month_2014_2024.csv", parse_dates=["date"])
size = raw.groupby("state").killed.mean()
units = [s for s in size.index if size[s] >= 100 and s not in EXCL]
assert "Bihar" in units and len(units) == 17
d = raw[raw.state.isin(units) & (raw.date >= "2014-01-01") & (raw.date <= "2017-12-01")].copy()
assert (d.killed > 0).all()
d["y"] = np.log(d.killed)
Y = d.pivot(index="state", columns="date", values="y")
dates = Y.columns
tt = np.array([(x.year - 2014) + (x.month - 1) / 12 for x in dates])            # years since Jan 2014
PERIODS = {"Apr-Dec 2016": ("2016-04-01", "2016-12-01"), "Apr 2016-Mar 2017": ("2016-04-01", "2017-03-01"),
           "Jan-Mar 2017": ("2017-01-01", "2017-03-01"), "Apr-Dec 2017": ("2017-04-01", "2017-12-01"),
           "2017": ("2017-01-01", "2017-12-01")}


def impute(Y, treated, t0=T0, trend=True, quad=False, end=None):
    """OLS on untreated cells of y = alpha_{s,month} + delta_t [+ lambda*D*t (+ kappa*D*t^2)]; returns tau_t, fit info."""
    cols = [c for c in Y.columns if end is None or c <= end]
    Yv = Y[cols]
    st, dt = list(Yv.index), list(cols)
    tr = st.index(treated)
    S, T = len(st), len(dt)
    tvec = np.array([(x.year - 2014) + (x.month - 1) / 12 for x in dt])
    mon = np.array([x.month - 1 for x in dt])
    untreated = np.ones((S, T), bool); untreated[tr] = np.array(dt) < t0
    rows = []
    for i in range(S):
        for j in range(T):
            rows.append((i, j))
    rows = np.array(rows)
    def X_of(r):
        i, j = r[:, 0], r[:, 1]
        Xa = np.zeros((len(r), S * 12)); Xa[np.arange(len(r)), i * 12 + mon[j]] = 1
        # month effects from the 13th month on: the first year's are absorbed by the state x calendar-month effects
        Xd = np.zeros((len(r), T - 12)); m_ = j >= 12; Xd[np.where(m_)[0], j[m_] - 12] = 1
        cols_ = [Xa, Xd]
        if trend:
            cols_.append(((i == tr) * tvec[j])[:, None])
        if quad:
            cols_.append(((i == tr) * tvec[j] ** 2)[:, None])
        return np.hstack(cols_)
    U = rows[untreated[rows[:, 0], rows[:, 1]]]
    yU = Yv.values[U[:, 0], U[:, 1]]
    XU = X_of(U)
    beta, *_ = np.linalg.lstsq(XU, yU, rcond=None)
    assert np.linalg.matrix_rank(XU) == XU.shape[1], "design not of full rank"
    resid = yU - XU @ beta
    TR = rows[(rows[:, 0] == tr) & ~untreated[rows[:, 0], rows[:, 1]]]
    tau = Yv.values[TR[:, 0], TR[:, 1]] - X_of(TR) @ beta
    tau_s = pd.Series(tau, index=[dt[j] for j in TR[:, 1]])
    info = dict(beta=beta, resid=resid, U=U, states=st, dates=dt, XU=XU, yU=yU,
                lam=beta[S * 12 + T - 12] if trend else np.nan, kap=beta[-1] if quad else np.nan)
    return tau_s, info


def period_effects(tau_s):
    return {k: float(tau_s[(tau_s.index >= a) & (tau_s.index <= b)].mean()) for k, (a, b) in PERIODS.items()}


rows, plac_all = [], {}
for trend in (True, False):
    tau_b, info_b = impute(Y, "Bihar", trend=trend)
    eb = period_effects(tau_b)
    plac = {}
    for c in [u for u in units if u != "Bihar"]:
        tc, _ = impute(Y.drop(index="Bihar"), c, trend=trend)
        plac[c] = period_effects(tc)
    plac = pd.DataFrame(plac).T
    plac_all[trend] = plac
    for k, v in eb.items():
        pv = plac[k].values
        se = pv.std(ddof=1)
        rows.append(dict(model="with Bihar trend" if trend else "no trend", period=k, tau_log=v, pct=100 * np.expm1(v),
                         lo=100 * np.expm1(v - 1.96 * se), hi=100 * np.expm1(v + 1.96 * se), placebo_se_log=se,
                         p_rank=(np.sum(np.abs(pv) >= abs(v)) + 1) / (len(pv) + 1),
                         ct_lo=100 * np.expm1(v - pv.max()), ct_hi=100 * np.expm1(v - pv.min()),
                         placebo_mean_pct=100 * np.expm1(pv.mean()), lam_pct_per_year=100 * np.expm1(info_b["lam"]) if trend else np.nan))
res = pd.DataFrame(rows)
res.to_csv(O / "imputation_estimates.csv", index=False)
pd.concat({("trend" if k else "notrend"): v for k, v in plac_all.items()}).to_csv(O / "imputation_placebos.csv")
print(res[["model", "period", "pct", "lo", "hi", "p_rank", "ct_lo", "ct_hi", "lam_pct_per_year"]].round(2).to_string(index=False))

# in-time placebo: policy moved to April 2015, data to March 2016 only
pt, _ = impute(Y, "Bihar", t0=pd.Timestamp("2015-04-01"), trend=False, end=pd.Timestamp("2016-03-01"))
pt_trend, _ = impute(Y, "Bihar", t0=pd.Timestamp("2015-04-01"), trend=True, end=pd.Timestamp("2016-03-01"))
pp = {}
for lab, tau_ in (("no trend", pt), ("with Bihar trend", pt_trend)):
    v = float(tau_[(tau_.index >= "2015-04-01") & (tau_.index <= "2015-12-01")].mean())
    pv = []
    for c in [u for u in units if u != "Bihar"]:
        tc, _ = impute(Y.drop(index="Bihar"), c, t0=pd.Timestamp("2015-04-01"), trend=(lab != "no trend"), end=pd.Timestamp("2016-03-01"))
        pv.append(float(tc[(tc.index >= "2015-04-01") & (tc.index <= "2015-12-01")].mean()))
    pv = np.array(pv)
    pp[lab] = dict(pct=100 * np.expm1(v), lo=100 * np.expm1(v - 1.96 * pv.std(ddof=1)), hi=100 * np.expm1(v + 1.96 * pv.std(ddof=1)),
                   p_rank=(np.sum(np.abs(pv) >= abs(v)) + 1) / (len(pv) + 1))
pd.DataFrame(pp).T.to_csv(O / "imputation_placebo_in_time.csv")
print("in-time placebo (Apr-Dec 2015):", {k: {a: round(b, 2) for a, b in v.items()} for k, v in pp.items()})

# ---------------- (B) seasonal-difference event study ----------------
D12 = Y - Y.shift(12, axis=1)
D12 = D12.loc[:, D12.columns >= "2015-01-01"]


def es(D12, treated, controls):
    diff = D12.loc[treated] - D12.loc[controls].mean()
    q = pd.PeriodIndex(diff.index, freq="Q")
    return diff.groupby(q).mean(), diff


ctrl = [u for u in units if u != "Bihar"]
es_b, diff_b = es(D12, "Bihar", ctrl)
es_p = pd.DataFrame({c: es(D12, c, [u for u in ctrl if u != c])[0] for c in ctrl})
se_q = es_p.std(axis=1, ddof=1)
esdf = pd.DataFrame({"quarter": es_b.index.astype(str), "diff_log": es_b.values, "pct": 100 * np.expm1(es_b.values),
                     "lo": 100 * np.expm1(es_b.values - 1.96 * se_q.values), "hi": 100 * np.expm1(es_b.values + 1.96 * se_q.values),
                     "placebo_se": se_q.values})
lead_q = [q for q in es_b.index if q.start_time < T0]
Q = lambda ser, se: float(((ser.loc[lead_q] / se.loc[lead_q]) ** 2).sum())
Qb = Q(es_b, se_q)
Qp = []
for c in ctrl:                                          # each placebo's statistic uses SEs from the other placebos
    others = es_p.drop(columns=c)
    Qp.append(Q(es_p[c], others.std(axis=1, ddof=1)))
Qp = np.array(Qp)
lead_mean = float(diff_b[diff_b.index < T0].mean())
lead_mean_p = np.array([float(es(D12, c, [u for u in ctrl if u != c])[1].loc[lambda s: s.index < T0].mean()) for c in ctrl])
# CS-type ATT with same-month base: post months Apr-Dec 2016 (base Apr-Dec 2015); trend-adjusted by the lead mean
att = float(diff_b[(diff_b.index >= "2016-04-01") & (diff_b.index <= "2016-12-01")].mean())
att_p = np.array([float(es(D12, c, [u for u in ctrl if u != c])[1].loc["2016-04-01":"2016-12-01"].mean()) for c in ctrl])
att_tr = att - lead_mean
att_tr_p = att_p - lead_mean_p
es_summary = dict(pre_quarters=len(lead_q), Q_bihar=Qb, Q_p_rank=float((np.sum(Qp >= Qb) + 1) / (len(Qp) + 1)),
                  lead_mean_pct=100 * np.expm1(lead_mean), lead_mean_p_rank=float((np.sum(np.abs(lead_mean_p) >= abs(lead_mean)) + 1) / 17),
                  lead_mean_lo=100 * np.expm1(lead_mean - 1.96 * lead_mean_p.std(ddof=1)), lead_mean_hi=100 * np.expm1(lead_mean + 1.96 * lead_mean_p.std(ddof=1)),
                  att_pct=100 * np.expm1(att), att_lo=100 * np.expm1(att - 1.96 * att_p.std(ddof=1)), att_hi=100 * np.expm1(att + 1.96 * att_p.std(ddof=1)),
                  att_p_rank=float((np.sum(np.abs(att_p) >= abs(att)) + 1) / 17),
                  att_trend_pct=100 * np.expm1(att_tr), att_trend_lo=100 * np.expm1(att_tr - 1.96 * att_tr_p.std(ddof=1)),
                  att_trend_hi=100 * np.expm1(att_tr + 1.96 * att_tr_p.std(ddof=1)),
                  att_trend_p_rank=float((np.sum(np.abs(att_tr_p) >= abs(att_tr)) + 1) / 17))
esdf.to_csv(O / "event_study_quarterly.csv", index=False)
print(esdf.round(2).to_string(index=False)); print({k: round(v, 3) for k, v in es_summary.items()})

# ---------------- (D) residual diagnostics of the imputation model with Bihar trend ----------------
_, info = impute(Y, "Bihar", trend=True)
r = info["resid"]; U = info["U"]
n, k = info["XU"].shape
dof = n - k
fitted = info["yU"] - r
r2 = 1 - (r ** 2).sum() / ((info["yU"] - info["yU"].mean()) ** 2).sum()
jb = stats.jarque_bera(r); sw = stats.shapiro(r)
stud = r / np.sqrt((r ** 2).sum() / dof)
# heteroskedasticity: Breusch-Pagan of squared residuals on log state size (Koenker studentised LM)
st_size = np.log(size.reindex(info["states"]).values)[U[:, 0]]
e2 = r ** 2
Z = np.column_stack([np.ones(n), st_size])
g, *_ = np.linalg.lstsq(Z, e2, rcond=None)
bp_r2 = 1 - ((e2 - Z @ g) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
bp_lm, bp_p = n * bp_r2, stats.chi2.sf(n * bp_r2, 1)
sd_by_state = pd.Series(r).groupby(U[:, 0]).std()
# serial correlation: within-state lag-1 autocorrelation and Ljung-Box tests
res_df = pd.DataFrame({"state": [info["states"][i] for i in U[:, 0]], "date": [info["dates"][j] for j in U[:, 1]], "resid": r, "fitted": fitted})
res_df.to_csv(O / "residuals.csv", index=False)
ac1 = []
for s, gdf in res_df.groupby("state"):
    e_ = gdf.sort_values("date").resid.values
    ac1.append(np.corrcoef(e_[1:], e_[:-1])[0, 1])
eB = res_df[res_df.state == "Bihar"].sort_values("date").resid.values
from statsmodels.stats.diagnostic import acorr_ljungbox
lb_b = acorr_ljungbox(eB, lags=[6], return_df=True)
lb_all = [float(acorr_ljungbox(g_.sort_values("date").resid.values, lags=[12], return_df=True).lb_pvalue.iloc[0]) for _, g_ in res_df.groupby("state")]
# linearity of Bihar's pre-trend: quadratic term, placebo-referenced
_, iq = impute(Y, "Bihar", trend=True, quad=True)
kq = [impute(Y.drop(index="Bihar"), c, trend=True, quad=True)[1]["kap"] for c in ctrl]
kq = np.array(kq)
diag = dict(n_obs=int(n), n_params=int(k), dof=int(dof), r2=float(r2), resid_sd=float(np.sqrt((r ** 2).sum() / dof)),
            bihar_pre_rmse=float(np.sqrt((eB ** 2).mean())), skew=float(stats.skew(r)), excess_kurtosis=float(stats.kurtosis(r)),
            jarque_bera=float(jb.statistic), jb_p=float(jb.pvalue), shapiro_w=float(sw.statistic), shapiro_p=float(sw.pvalue),
            share_abs_stud_gt3=float((np.abs(stud) > 3).mean()),
            bp_lm=float(bp_lm), bp_p=float(bp_p), bp_slope=float(g[1]), resid_sd_min=float(sd_by_state.min()), resid_sd_max=float(sd_by_state.max()),
            ac1_median=float(np.median(ac1)), ac1_min=float(np.min(ac1)), ac1_max=float(np.max(ac1)),
            lb_bihar_lag6_p=float(lb_b.lb_pvalue.iloc[0]), lb_states_p_lt_05=int(np.sum(np.array(lb_all) < 0.05)), lb_n_states=len(lb_all),
            quad_bihar=float(iq["kap"]), quad_p_rank=float((np.sum(np.abs(kq) >= abs(iq["kap"])) + 1) / (len(kq) + 1)),
            lam_pct_per_year=float(100 * np.expm1(info["lam"])))
json.dump(dict(diagnostics=diag, event_study=es_summary), open(O / "diagnostics.json", "w"), indent=1)
print(json.dumps(diag, indent=1))
