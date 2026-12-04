"""Model-check figures (Traffic Injury Prevention style: Times New Roman, no grid lines, no titles, legends at top or
bottom, legible in greyscale; one column = 7.6 cm / 3 in wide for the main-text figure).
  outputs/tip_Figure3.tif   seasonal-difference event study (Eq. 3), quarterly, with placebo-based 95% intervals
  outputs/tip_FigureA1.png  residual diagnostics of the fixed-effects imputation model (Eq. 2)
  outputs/tip_FigureA2.png  MCMC trace and rank plots, Bayesian model (Eqs. 4-5)
  outputs/tip_FigureA3.png  held-out predictions for comparison states and innovation autocorrelation
"""
import pathlib, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import rankdata
from PIL import Image

P = pathlib.Path(__file__).resolve().parents[1]
O = P / "outputs"
K, DG, MG, LG = "#000000", "#4d4d4d", "#8c8c8c", "#cfcfcf"
CH = ["#000000", "#555555", "#8c8c8c", "#bdbdbd"]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "legend.frameon": False, "axes.grid": False})


def clean(a):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def save(fig, name, tif=False):
    fig.savefig(O / f"{name}.png", dpi=600)
    if tif:
        Image.open(O / f"{name}.png").convert("L").save(O / f"{name}.tif", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)


# ---- Figure 3: event study ----
es = pd.read_csv(O / "did/event_study_quarterly.csv")
x = np.arange(len(es))
q = pd.PeriodIndex(es.quarter, freq="Q")
fig, a = plt.subplots(figsize=(3.0, 2.5))
pre = q.start_time < pd.Timestamp("2016-04-01")
a.axhline(0, color=K, lw=0.6)
a.axvline(x[pre].max() + 0.5, color=K, lw=0.6, ls=(0, (2, 1.5)))
for msk, mk, lab in ((pre, "o", "Before prohibition"), (~pre, "s", "After prohibition")):
    a.errorbar(x[msk], es.pct[msk], yerr=[es.pct[msk] - es.lo[msk], es.hi[msk] - es.pct[msk]], fmt=mk, ms=3.2, color=K,
               mfc="white" if mk == "o" else K, ecolor=DG, elinewidth=0.7, capsize=1.5, label=lab)
a.set_xticks(x); a.set_xticklabels([f"{p.year % 100:02d}Q{p.quarter}" for p in q], rotation=90, fontsize=6.5)
a.set_ylabel("Bihar vs comparison states,\nchange from 12 months earlier (%)", fontsize=7.5)
a.text(x[pre].max() + 0.6, a.get_ylim()[1] * 0.97, "Prohibition", fontsize=6.5, va="top")
a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.5, handlelength=1.2)
clean(a); fig.tight_layout(pad=0.3); save(fig, "tip_Figure3", tif=True)

# ---- Figure A1: residual diagnostics ----
r = pd.read_csv(O / "did/residuals.csv", parse_dates=["date"])
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4))
(osm, osr), (sl, ic, _) = stats.probplot(r.resid, dist="norm")
ax[0].plot(osm, osr, "o", ms=1.4, color=DG); ax[0].plot(osm, sl * osm + ic, color=K, lw=0.7)
ax[0].set_xlabel("Normal quantiles"); ax[0].set_ylabel("Residual (log deaths)"); ax[0].text(0.02, 0.98, "A", transform=ax[0].transAxes, va="top", fontweight="bold")
ax[1].plot(r.fitted, r.resid, "o", ms=1.4, color=DG); ax[1].axhline(0, color=K, lw=0.6)
ax[1].set_xlabel("Fitted log deaths"); ax[1].set_ylabel("Residual"); ax[1].text(0.02, 0.98, "B", transform=ax[1].transAxes, va="top", fontweight="bold")
acf = []
for s, g in r.groupby("state"):
    e = g.sort_values("date").resid.values; e = e - e.mean()
    acf.append([np.sum(e[k:] * e[:-k]) / np.sum(e ** 2) for k in range(1, 13)])
acf = np.array(acf)
ax[2].boxplot(acf, positions=np.arange(1, 13), widths=0.6, showfliers=False, medianprops=dict(color=K),
              boxprops=dict(color=DG, lw=0.6), whiskerprops=dict(color=DG, lw=0.6), capprops=dict(color=DG, lw=0.6))
ax[2].axhline(0, color=K, lw=0.6); ax[2].set_xlabel("Lag (months)"); ax[2].set_ylabel("Residual autocorrelation (17 states)")
ax[2].set_xticks(range(1, 13)); ax[2].set_xticklabels([str(k) if k in (1, 3, 6, 9, 12) else "" for k in range(1, 13)])
ax[2].text(0.02, 0.98, "C", transform=ax[2].transAxes, va="top", fontweight="bold")
for a in ax: clean(a)
fig.tight_layout(pad=0.4); save(fig, "tip_FigureA1")

# ---- Figure A2: trace and rank plots ----
z = np.load(O / "bayes/main.npz", allow_pickle=True)    # own output (string array of dates)
dates = pd.to_datetime(z["dates"]); mu = z["mu"].astype(float); y = z["y"]
win = (dates >= "2016-04-01") & (dates <= "2016-12-01")
eff = 100 * (y[win].sum() / mu[:, win].sum(1) - 1)
pars = [("rho", r"$\rho$"), ("sig_u", r"$\sigma_u$"), ("sig_seas", r"$\sigma_{seas}$"), ("phi", r"$\phi$")]
series = [(z[f"chain_{k}"].astype(float), lab) for k, lab in pars] + [(eff.reshape(4, -1), "Change, Apr–Dec 2016 (%)")]
fig, ax = plt.subplots(len(series), 2, figsize=(7.0, 7.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
for i, (v, lab) in enumerate(series):
    for c in range(v.shape[0]):
        ax[i, 0].plot(v[c], color=CH[c], lw=0.3, alpha=0.9)
    ax[i, 0].set_ylabel(lab); ax[i, 0].set_xlim(0, v.shape[1])
    rk = rankdata(v.ravel()).reshape(v.shape)
    bins = np.linspace(0, v.size, 21)
    for c in range(v.shape[0]):
        h, _ = np.histogram(rk[c], bins=bins)
        ax[i, 1].step(np.arange(20), h, where="mid", color=CH[c], lw=0.8)
    ax[i, 1].axhline(v.shape[1] / 20, color=K, lw=0.5, ls=(0, (2, 1.5)))
    ax[i, 1].set_ylim(0, v.shape[1] / 20 * 2); ax[i, 1].set_yticks([])
    for a in ax[i]: clean(a)
ax[-1, 0].set_xlabel("Iteration (after warm-up), four chains"); ax[-1, 1].set_xlabel("Rank bin (20 bins)")
fig.tight_layout(pad=0.4); save(fig, "tip_FigureA2")

# ---- Figure A3: held-out comparison states and innovation ACF ----
rows = []
for g in range(4):
    f = O / f"bayes/main_space{g}_diag.json"
    if f.exists():
        rows += [s for s in json.load(open(f))["space"] if s["period"] == "Apr-Dec 2016"]
sp = pd.DataFrame(rows)
per = pd.read_csv(O / "bayes_bihar_periods_main.csv").iloc[0]
d = json.load(open(O / "bayes/main_diag.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
if len(sp):
    sp = pd.concat([sp, pd.DataFrame([dict(state="Bihar", pct=per.pct, lo=per.lo, hi=per.hi)])]).sort_values("pct")
    yy = np.arange(len(sp))
    isb = (sp.state == "Bihar").values
    ax[0].errorbar(sp.pct[~isb], yy[~isb], xerr=[sp.pct[~isb] - sp.lo[~isb], sp.hi[~isb] - sp.pct[~isb]], fmt="o", ms=2.8,
                   mfc="white", color=DG, elinewidth=0.7, capsize=1.2, label="Comparison state, withheld")
    ax[0].errorbar(sp.pct[isb], yy[isb], xerr=[sp.pct[isb] - sp.lo[isb], sp.hi[isb] - sp.pct[isb]], fmt="s", ms=3.2,
                   color=K, elinewidth=0.9, capsize=1.5, label="Bihar")
    ax[0].axvline(0, color=K, lw=0.6); ax[0].set_yticks(yy); ax[0].set_yticklabels(sp.state, fontsize=6.5)
    ax[0].set_xlabel("Observed vs predicted deaths, Apr–Dec 2016 (%, 95% CrI)")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.5)
ax[0].text(-0.02, 1.08, "A", transform=ax[0].transAxes, fontweight="bold")
acf = d["ppc"]["innov_acf"]
lags = [int(k) for k in acf]
md = [acf[k]["med"] for k in acf]; lo = [acf[k]["lo"] for k in acf]; hi = [acf[k]["hi"] for k in acf]
ax[1].errorbar(range(len(lags)), md, yerr=[np.subtract(md, lo), np.subtract(hi, md)], fmt="o", ms=3, color=K, capsize=1.5, elinewidth=0.7)
ax[1].axhline(0, color=K, lw=0.6); ax[1].set_xticks(range(len(lags))); ax[1].set_xticklabels(lags)
ax[1].set_xlabel("Lag (months)"); ax[1].set_ylabel("Autocorrelation of AR(1) innovations"); ax[1].set_ylim(-0.15, 0.15)
ax[1].text(-0.02, 1.08, "B", transform=ax[1].transAxes, fontweight="bold")
for a in ax: clean(a)
fig.tight_layout(pad=0.4); save(fig, "tip_FigureA3")
for n in ("tip_Figure3",):
    im = Image.open(O / f"{n}.tif"); print(n, im.size, round(im.size[0] / 600 * 2.54, 1), "cm wide")
print("figures written")
