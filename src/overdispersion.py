"""Is there overdispersion relative to the Poisson? Frequentist check on the data used by the Bayesian model.

Poisson GLM for monthly deaths of the 26 units (Bihar + 25 comparison states), untreated state-months only
(Bihar before April 2016), January 2014 - August 2019, with state x calendar-month and month fixed effects
(the fixed part of Eq. 4, without the latent deviation). Reports the Pearson dispersion statistic (chi2/df; 1 under
the Poisson) and the Cameron-Trivedi (1990) auxiliary-regression test of H0: Var = mu against Var = mu + alpha*mu^2.
Output: outputs/overdispersion.json
"""
import pathlib, json
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

P = pathlib.Path(__file__).resolve().parents[1]
F = P
EXCL = ["Gujarat", "Kerala", "Mizoram", "Nagaland", "Manipur"]
p = pd.read_csv(F / "data/rai_state_month_2014_2024.csv", parse_dates=["date"])
p = p[(p.date >= "2014-01-01") & (p.date <= "2019-08-01")]
size = p.groupby("state").killed.mean()
keep = [s for s in size.index if size[s] >= 10 and s not in EXCL]
d = p[p.state.isin(keep) & ~((p.state == "Bihar") & (p.date >= "2016-04-01"))].copy()
d["sm"] = d.state + "_" + d.date.dt.month.astype(str)
d["t"] = d.date.dt.strftime("%Y-%m")
m = smf.glm("killed ~ C(sm) + C(t)", d, family=sm.families.Poisson()).fit()
mu = m.fittedvalues.values; y = d.killed.values
pearson = float(m.pearson_chi2 / m.df_resid)
# Cameron-Trivedi: regress ((y-mu)^2 - y)/mu on mu without intercept; t-test of the slope (alpha)
z = ((y - mu) ** 2 - y) / mu
aux = sm.OLS(z, mu).fit()
out = dict(n=int(len(d)), df_resid=float(m.df_resid), pearson_dispersion=pearson, ct_alpha=float(aux.params[0]),
           ct_t=float(aux.tvalues[0]), ct_p_one_sided=float(aux.pvalues[0] / 2 if aux.params[0] > 0 else 1 - aux.pvalues[0] / 2),
           implied_var_ratio_at_bihar_mean=float(1 + aux.params[0] * size["Bihar"]), bihar_mean=float(size["Bihar"]))
json.dump(out, open(P / "outputs/overdispersion.json", "w"), indent=1)
print(json.dumps(out, indent=1))
