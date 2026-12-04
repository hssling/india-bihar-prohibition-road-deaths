"""Bayesian counterfactual imputation of Bihar's monthly road deaths after total prohibition (1 April 2016).

Model (Eq. 1 of the paper):
  y_st ~ NegBin(mu_st, phi)   [Var = mu + mu^2/phi]
  log mu_st = a_s + seas_s[m(t)] + delta_t + u_st
  u_st = rho u_s,t-1 + sigma_u e_st,  e_st ~ N(0,1), stationary start
All untreated state-months enter the likelihood; Bihar's months from the policy date onward are masked, so their
expected counts are counterfactual predictions. Span Jan 2014 - Aug 2019. Units: Bihar plus all states averaging
>= 10 deaths/month except Gujarat, Kerala, Manipur, Mizoram and Nagaland (own alcohol-policy regimes).

Environment options (defaults reproduce the primary model):
  VARIANT  main     NB likelihood, AR(1), rho ~ U(0, 0.98)                       [primary]
           rho999   as main, rho ~ U(0, 0.999)                                  [prior bound check]
           poisson  Poisson likelihood, AR(1)                                   [overdispersion check]
           ar0      NB, no latent deviation (u = 0)                             [is a latent process needed?]
           ar2      NB, stationary AR(2) deviation (partial autocorrelations)   [is AR(1) enough?]
           wide     as main with every scale prior widened (x2-x10)             [prior sensitivity]
  PLACEBO  1 -> policy date moved to April 2015 (Bihar masked from then on)
  GROUP    k in 0..3 -> in-space placebo: also mask, from April 2016, the k-th quarter of the 16 comparison states
           averaging >= 100 deaths/month; their held-out months test calibration of the model's predictions.
Outputs (tag = variant[_placebo2015|_spaceK]): outputs/bayes/{tag}.npz, outputs/bayes/{tag}_diag.json,
  and for the primary runs outputs/bayes_bihar_periods_{main|placebo2015}.csv, bayes_bihar_monthly_*.csv.
"""
import os, sys, pathlib, time, json
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
numpyro.set_host_device_count(4)

P = pathlib.Path(__file__).resolve().parents[1]
F = P
OUT = P / "outputs/bayes"; OUT.mkdir(parents=True, exist_ok=True)
VARIANT = os.environ.get("VARIANT", "main")
PLACEBO = int(os.environ.get("PLACEBO", sys.argv[1] if len(sys.argv) > 1 else 0))
GROUP = os.environ.get("GROUP", "")
CFG = {"main": dict(lik="nb", ar=1, rhomax=0.98, wide=False), "rho999": dict(lik="nb", ar=1, rhomax=0.999, wide=False),
       "poisson": dict(lik="poisson", ar=1, rhomax=0.98, wide=False), "ar0": dict(lik="nb", ar=0, rhomax=0.98, wide=False),
       "ar2": dict(lik="nb", ar=2, rhomax=0.999, wide=False), "wide": dict(lik="nb", ar=1, rhomax=0.98, wide=True)}[VARIANT]
REAL, FAKE = pd.Timestamp("2016-04-01"), pd.Timestamp("2015-04-01")
EXCL = ["Gujarat", "Kerala", "Mizoram", "Nagaland", "Manipur"]

p = pd.read_csv(F / "data/rai_state_month_2014_2024.csv", parse_dates=["date"])
p = p[(p.date >= "2014-01-01") & (p.date <= "2019-08-01")]
size = p.groupby("state").killed.mean()
keep = [s for s in size.index if size[s] >= 10 and s not in EXCL]
Ydf = p[p.state.isin(keep)].pivot(index="state", columns="date", values="killed")
Ydf = Ydf.loc[["Bihar"] + [s for s in Ydf.index if s != "Bihar"]]          # Bihar is row 0
assert Ydf.notna().all().all(), "missing cells"
states, dates = list(Ydf.index), Ydf.columns
S, T = Ydf.shape
y = Ydf.values.astype(int)
t0 = FAKE if PLACEBO else REAL
obs = np.ones((S, T), bool)
obs[0] = dates < t0                                   # mask Bihar from the (fake) policy date onward
pool = sorted([s for s in states[1:] if size[s] >= 100], key=lambda s: -size[s])
held = [pool[i] for i in range(len(pool)) if GROUP != "" and i % 4 == int(GROUP)]
for s in held:
    obs[states.index(s)] = dates < REAL
tag = VARIANT + ("_placebo2015" if PLACEBO else "") + (f"_space{GROUP}" if GROUP != "" else "")
print(f"[{tag}] units {S} (Bihar + {S-1}), months {T}, masked cells {(~obs).sum()}, held-out states {held}")

mcal = jnp.array(dates.month.values - 1)
lag = np.arange(T)[:, None] - np.arange(T)[None, :]
lag_j, low = jnp.array(np.maximum(lag, 0)), jnp.array(lag >= 0)
ybar = np.array([y[i, obs[i]].mean() for i in range(S)])     # observed cells only (no leakage from masked months)
W = 4.0 if CFG["wide"] else 1.0                              # prior-scale multiplier for the sensitivity variant


def model(y, obs):
    a = numpyro.sample("a", dist.Normal(jnp.log(jnp.maximum(jnp.array(ybar), 1.0)), 1.0 * W))
    sig_seas = numpyro.sample("sig_seas", dist.HalfNormal(0.3 * W))
    z = numpyro.sample("z_seas", dist.Normal(0, 1).expand([S, 12]))
    seas = sig_seas * (z - z.mean(1, keepdims=True))
    dr = numpyro.sample("delta_raw", dist.Normal(0, 0.5 * (2 if CFG["wide"] else 1)).expand([T]))
    delta = numpyro.deterministic("delta", dr - dr.mean())   # identified; the common level of delta_raw is not
    log_mu = a[:, None] + seas[:, mcal] + delta[None, :]
    if CFG["ar"] == 1:
        rho = numpyro.sample("rho", dist.Uniform(0.0, CFG["rhomax"]))
        sig_u = numpyro.sample("sig_u", dist.HalfNormal(0.2 * W))
        e = numpyro.sample("e", dist.Normal(0, 1).expand([S, T]))
        L = jnp.where(low, rho ** lag_j, 0.0)
        L = L.at[:, 0].multiply(1 / jnp.sqrt(1 - rho ** 2))
        log_mu = log_mu + sig_u * e @ L.T
    elif CFG["ar"] == 2:                                     # stationary AR(2) via partial autocorrelations
        p1 = numpyro.sample("pacf1", dist.Uniform(0.0, CFG["rhomax"]))
        p2 = numpyro.sample("pacf2", dist.Uniform(-0.99, 0.99))
        r1, r2 = p1 * (1 - p2), p2
        numpyro.deterministic("ar_coef1", r1); numpyro.deterministic("ar_coef2", r2)
        sig_u = numpyro.sample("sig_u", dist.HalfNormal(0.2))
        e = numpyro.sample("e", dist.Normal(0, 1).expand([S, T]))
        g0 = sig_u ** 2 * (1 - r2) / ((1 + r2) * ((1 - r2) ** 2 - r1 ** 2))
        g1 = r1 * g0 / (1 - r2)
        l11 = jnp.sqrt(g0); l21 = g1 / l11; l22 = jnp.sqrt(g0 - l21 ** 2)
        u0, u1 = l11 * e[:, 0], l21 * e[:, 0] + l22 * e[:, 1]

        def step(c, et):
            um1, um2 = c
            un = r1 * um1 + r2 * um2 + sig_u * et
            return (un, um1), un
        _, rest = jax.lax.scan(step, (u1, u0), e[:, 2:].T)
        log_mu = log_mu + jnp.concatenate([u0[:, None], u1[:, None], rest.T], 1)
    if CFG["lik"] == "nb":                                   # outside the mask: the prior must stay in the density
        phi = numpyro.sample("phi", dist.Gamma(2.0, 0.01 / (10 if CFG["wide"] else 1)))
    numpyro.deterministic("log_mu", log_mu)
    mu = jnp.exp(log_mu)
    with numpyro.handlers.mask(mask=obs):
        if CFG["lik"] == "nb":
            numpyro.sample("y", dist.NegativeBinomial2(mu, phi), obs=y)
        else:
            numpyro.sample("y", dist.Poisson(mu), obs=y)


t_start = time.time()
NWARM, NDRAW = int(os.environ.get("NWARM", 1500)), int(os.environ.get("NDRAW", 1000))
mcmc = MCMC(NUTS(model, target_accept_prob=0.9, max_tree_depth=8), num_warmup=NWARM, num_samples=NDRAW, num_chains=4,
            progress_bar=False)
mcmc.run(jax.random.PRNGKey(20261109), jnp.array(y), jnp.array(obs), extra_fields=("diverging", "num_steps"))
g = jax.block_until_ready(mcmc.get_samples(group_by_chain=True))
secs = time.time() - t_start
print(f"sampled in {secs:.0f}s")
log_mu = np.asarray(g["log_mu"], dtype=np.float64)                         # chains x draws x S x T
C, D = log_mu.shape[:2]
mu_all = np.exp(log_mu.reshape(C * D, S, T))
phi = np.asarray(g["phi"]).reshape(-1) if "phi" in g else None

# ---------------- convergence: every sampled parameter, plus the derived Bihar expected counts ----------------
from numpyro.diagnostics import split_gelman_rubin, effective_sample_size


def rank_rhat_ess(x):
    """x: chains x draws x ... -> rank-normalised split-R-hat (Vehtari et al. 2021), bulk and tail ESS."""
    from scipy.stats import rankdata, norm
    c, d = x.shape[:2]
    flat = x.reshape(c, d, -1)
    out = []
    for k in range(flat.shape[2]):
        v = flat[:, :, k]
        def z(w):
            r = rankdata(w.reshape(-1)).reshape(w.shape)
            return norm.ppf((r - 3 / 8) / (w.size + 1 / 4))
        fold = np.abs(v - np.median(v))
        rh = max(float(split_gelman_rubin(z(v))), float(split_gelman_rubin(z(fold))))
        eb = float(effective_sample_size(z(v)))
        q05, q95 = np.quantile(v, [0.05, 0.95])
        et = min(float(effective_sample_size((v <= q05).astype(float))), float(effective_sample_size((v <= q95).astype(float))))
        out.append((rh, eb, et))
    return np.array(out)


SITES = [k for k in ("a", "sig_seas", "z_seas", "delta_raw", "delta", "rho", "pacf1", "pacf2", "sig_u", "phi", "e") if k in g]
diag = {}
for k in SITES:
    r = rank_rhat_ess(np.asarray(g[k], dtype=np.float64))
    diag[k] = dict(n=len(r), rhat_max=float(r[:, 0].max()), ess_bulk_min=float(r[:, 1].min()), ess_tail_min=float(np.nanmin(r[:, 2])))
masked_b = ~obs[0]
r = rank_rhat_ess(log_mu[:, :, 0, :][:, :, masked_b])
diag["bihar_expected_masked"] = dict(n=len(r), rhat_max=float(r[:, 0].max()), ess_bulk_min=float(r[:, 1].min()),
                                     ess_tail_min=float(np.nanmin(r[:, 2])))
allr = np.concatenate([[d_["rhat_max"]] for d_ in diag.values()])
ex = mcmc.get_extra_fields(group_by_chain=True)
div = int(np.asarray(ex["diverging"]).sum())
treedepth = float((np.asarray(ex["num_steps"]) >= 2 ** 8 - 1).mean())
n_par = sum(d_["n"] for k, d_ in diag.items() if k != "bihar_expected_masked")
print(f"parameters {n_par}: max R-hat {max(d_['rhat_max'] for d_ in diag.values()):.4f}, "
      f"min bulk ESS {min(d_['ess_bulk_min'] for d_ in diag.values()):.0f}, "
      f"min tail ESS {min(d_['ess_tail_min'] for d_ in diag.values()):.0f}; divergences {div}; at max tree depth {treedepth:.3f}")
hyper = {k: np.asarray(g[k], dtype=np.float64) for k in ("rho", "pacf1", "pacf2", "ar_coef1", "ar_coef2", "sig_u", "sig_seas", "phi") if k in g}
hsum = {k: dict(mean=float(v.mean()), lo=float(np.quantile(v, 0.025)), hi=float(np.quantile(v, 0.975))) for k, v in hyper.items()}
print("hyperparameters:", {k: (round(v["mean"], 4), round(v["lo"], 4), round(v["hi"], 4)) for k, v in hsum.items()})

# ---------------- posterior predictive checks on the observed (untreated) cells ----------------
rng = np.random.default_rng(20261204)
sub = rng.choice(C * D, size=min(1000, C * D), replace=False)
musub = mu_all[sub]
if phi is not None:
    lam = rng.gamma(phi[sub][:, None, None], musub / phi[sub][:, None, None])
    vfun = lambda m, j: m + m ** 2 / phi[sub][j]
else:
    lam = musub
    vfun = lambda m, j: m
yrep = rng.poisson(lam)
lo95, hi95 = np.percentile(yrep, [2.5, 97.5], 0)
lo50, hi50 = np.percentile(yrep, [25, 75], 0)
cov95 = float(((y >= lo95) & (y <= hi95))[obs].mean()); cov50 = float(((y >= lo50) & (y <= hi50))[obs].mean())
# Pearson discrepancy, observed vs replicated (posterior predictive p-value; ~0.5 = well calibrated dispersion)
T_obs = np.array([(((y - musub[j]) ** 2 / vfun(musub[j], j))[obs]).sum() for j in range(len(sub))])
T_rep = np.array([(((yrep[j] - musub[j]) ** 2 / vfun(musub[j], j))[obs]).sum() for j in range(len(sub))])
ppp_pearson = float((T_rep >= T_obs).mean())
# standardised innovations: posterior ACF (pooled across states, observed cells only) at lags 1, 2, 3, 6, 12
acf = {}
if CFG["ar"] >= 1:
    E = np.asarray(g["e"], dtype=np.float64).reshape(C * D, S, T)[sub]
    for L_ in (1, 2, 3, 6, 12):
        num = np.zeros(len(sub)); den = np.zeros(len(sub))
        for s in range(S):
            ok = obs[s]
            v = E[:, s, ok]; v = v - v.mean(1, keepdims=True)
            num += (v[:, L_:] * v[:, :-L_]).sum(1); den += (v ** 2).sum(1)
        a_ = num / den
        acf[L_] = dict(med=float(np.median(a_)), lo=float(np.quantile(a_, 0.025)), hi=float(np.quantile(a_, 0.975)))
# Pearson residual ACF of the counts given mu (lag 1, 12), posterior median
pr = np.stack([(y - musub[j]) / np.sqrt(vfun(musub[j], j)) for j in range(0, len(sub), 10)])
racf = {}
for L_ in (1, 12):
    vals = []
    for j in range(pr.shape[0]):
        num = den = 0.0
        for s in range(S):
            v = pr[j, s, obs[s]]; v = v - v.mean()
            num += (v[L_:] * v[:-L_]).sum(); den += (v ** 2).sum()
        vals.append(num / den)
    racf[L_] = float(np.median(vals))
mu_bar = musub.mean(0)
var_bar = mu_bar + (mu_bar ** 2 / np.median(phi) if phi is not None else 0)
pres = np.where(obs, (y - mu_bar) / np.sqrt(var_bar), np.nan)
order = np.argsort(-np.nan_to_num(np.abs(pres)).ravel())[:12]
outliers = [dict(state=states[i // T], date=str(dates[i % T].date()), y=int(y.ravel()[i]), mu=float(mu_bar.ravel()[i]),
                 pearson=float(pres.ravel()[i])) for i in order]
share_abs_gt3 = float((np.abs(pres[obs]) > 3).mean())
keepc = obs & (np.abs(np.nan_to_num(pres)) <= 4)
T_obs_r = np.array([(((y - musub[j]) ** 2 / vfun(musub[j], j))[keepc]).sum() for j in range(len(sub))])
T_rep_r = np.array([(((yrep[j] - musub[j]) ** 2 / vfun(musub[j], j))[keepc]).sum() for j in range(len(sub))])
ppp_pearson_trim = float((T_rep_r >= T_obs_r).mean())
print("largest Pearson residuals:", [(o["state"], o["date"], o["y"], round(o["mu"]), round(o["pearson"], 1)) for o in outliers[:8]])
print(f"share |Pearson| > 3: {share_abs_gt3:.4f}; ppp excluding |r| > 4 ({(obs & ~keepc).sum()} cells): {ppp_pearson_trim:.2f}")
print(f"PPC: 95% interval coverage {cov95:.3f}, 50% {cov50:.3f}; Pearson ppp {ppp_pearson:.2f}; innovation ACF "
      + ", ".join(f"lag{k} {v['med']:+.3f}" for k, v in acf.items()) + f"; Pearson-residual ACF {racf}")

# ---------------- effects ----------------
yb = y[0]; mu = mu_all[:, 0, :]
q = lambda v: np.percentile(v, [50, 2.5, 97.5])
if PLACEBO:
    periods = {"placebo Apr 2015-Dec 2015": ("2015-04-01", "2015-12-01"), "placebo Jan-Mar 2016": ("2016-01-01", "2016-03-01")}
else:
    periods = {"Apr-Dec 2016 (months 0-8)": ("2016-04-01", "2016-12-01"),
               "Jan-Mar 2017 (months 9-11)": ("2017-01-01", "2017-03-01"),
               "Apr 2016-Mar 2017 (first year)": ("2016-04-01", "2017-03-01"),
               "Apr-Dec 2017 (SC highway ban in donors)": ("2017-04-01", "2017-12-01"),
               "2018": ("2018-01-01", "2018-12-01"), "Jan-Aug 2019": ("2019-01-01", "2019-08-01")}
rows = []
for lab, (a_, b_) in periods.items():
    m = (dates >= a_) & (dates <= b_)
    r = yb[m].sum() / mu[:, m].sum(1)
    md, lo, hi = q(r)
    rows.append(dict(period=lab, observed=int(yb[m].sum()), expected=float(np.median(mu[:, m].sum(1))),
                     pct=100 * (md - 1), lo=100 * (lo - 1), hi=100 * (hi - 1), p_fall=float((r < 1).mean()),
                     deaths_averted=float(np.median(mu[:, m].sum(1) - yb[m].sum()))))
res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))
post = dates >= t0
traj = pd.DataFrame({"date": dates[post].astype(str), "observed": yb[post],
                     **{f"ratio_{k}": v for k, v in zip(("med", "lo", "hi"), np.percentile(yb[post] / mu[:, post], [50, 2.5, 97.5], 0))}})

# in-space placebo: held-out states, Apr-Dec 2016 and first year; predictive check on held-out monthly counts
space = []
for s in held:
    i = states.index(s)
    for lab, (a_, b_) in (("Apr-Dec 2016", ("2016-04-01", "2016-12-01")), ("Apr 2016-Mar 2017", ("2016-04-01", "2017-03-01"))):
        m = (dates >= a_) & (dates <= b_)
        mtot = mu_all[:, i, m].sum(1)
        r = y[i, m].sum() / mtot
        if phi is not None:                                   # predictive draws of the period total
            tot = rng.poisson(rng.gamma(phi[:, None], mu_all[:, i, m] / phi[:, None])).sum(1)
        else:
            tot = rng.poisson(mu_all[:, i, m]).sum(1)
        md, lo, hi = q(r)
        mon = (dates >= "2016-04-01") & (dates <= "2016-12-01")
        cover_m = float(np.mean([(y[i, t] >= np.percentile(yrep_, 2.5)) & (y[i, t] <= np.percentile(yrep_, 97.5))
                                 for t, yrep_ in zip(np.where(mon)[0],
                                                     (rng.poisson(rng.gamma(phi[:, None], mu_all[:, i, mon] / phi[:, None])) if phi is not None
                                                      else rng.poisson(mu_all[:, i, mon])).T)]))
        space.append(dict(state=s, period=lab, observed=int(y[i, m].sum()), expected=float(np.median(mtot)), pct=100 * (md - 1),
                          lo=100 * (lo - 1), hi=100 * (hi - 1), crI_covers_zero=bool(lo <= 1 <= hi),
                          pred_total_pit=float((tot < y[i, m].sum()).mean() + 0.5 * (tot == y[i, m].sum()).mean()),
                          monthly_95pi_coverage=cover_m))
if space:
    print(pd.DataFrame(space).round(3).to_string(index=False))

np.savez_compressed(OUT / f"{tag}.npz", mu=mu.astype(np.float32), y=yb, dates=np.array(dates.astype(str)),
                    **{f"chain_{k}": v.astype(np.float32) for k, v in hyper.items()})
json.dump(dict(tag=tag, variant=VARIANT, cfg=CFG, placebo=PLACEBO, held=held, seconds=secs, n_units=S, n_months=T,
               n_masked=int((~obs).sum()), n_params=n_par, divergences=div, share_max_treedepth=treedepth, diag=diag,
               hyper=hsum, ppc=dict(cov95=cov95, cov50=cov50, ppp_pearson=ppp_pearson, ppp_pearson_trim=ppp_pearson_trim, n_trim=int((obs & ~keepc).sum()), share_abs_gt3=share_abs_gt3, outliers=outliers, innov_acf=acf, pearson_resid_acf=racf),
               periods=res.to_dict("records"), monthly=traj.to_dict("records"), space=space),
          open(OUT / f"{tag}_diag.json", "w"), indent=1)
if VARIANT == "main" and GROUP == "":
    name = "placebo2015" if PLACEBO else "main"
    res.to_csv(P / f"outputs/bayes_bihar_periods_{name}.csv", index=False)
    traj.to_csv(P / f"outputs/bayes_bihar_monthly_{name}.csv", index=False)
    np.savez_compressed(P / f"outputs/bayes_bihar_{name}.npz", mu=mu.astype(np.float32), y=yb,
                        dates=np.array(dates.astype(str)), rho=hyper["rho"].reshape(-1))
print("saved", tag)
