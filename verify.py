"""Recompute the numbers reported in the paper from data/ and outputs/ and compare them with the manuscript values.
Exit code 1 on any failure. Tolerance 0.051 for one-decimal percentages, 0.0051 for p-values and 2-3 decimal statistics."""
import json, pathlib, sys
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent
E = json.loads((R / "results/expected_key_results.json").read_text())
fails, n = [], 0
def check(name, got, want, tol):
    global n; n += 1; ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:66s} got {got:+.4f}  expected {want:+.4f}")
    if not ok: fails.append(name)
panel = pd.read_csv(R / "data/rai_state_month_2014_2024.csv")
for y, v in E["panel_bihar_killed"].items():
    check(f"panel Bihar deaths {y}", panel[(panel.state == "Bihar") & (panel.year == int(y))].killed.sum(), v, 0)
sd = pd.read_csv(R / "outputs/sdid_bihar.csv").set_index("window")
for k, (m, lo, hi, p) in E["sdid"].items():
    check(f"SDID {k} %", sd.loc[k, "pct"], m, 0.051); check(f"SDID {k} rank p", sd.loc[k, "p_rank"], p, 0.0051)
    if lo is not None:
        check(f"SDID {k} lo", sd.loc[k, "lo"], lo, 0.051); check(f"SDID {k} hi", sd.loc[k, "hi"], hi, 0.051)
for s, v in E["sdid_season_alt"].items():
    alt = pd.read_csv(R / f"outputs/sdid_bihar_season_{s}.csv").set_index("window")
    check(f"SDID seasonal adjustment '{s}' Apr-Dec 2016 %", alt.loc["Apr-Dec 2016", "pct"], v, 0.051)
im = pd.read_csv(R / "outputs/did/imputation_estimates.csv"); im.index = im.model + "|" + im.period
for k, (m, lo, hi, p) in E["imputation"].items():
    check(f"FE imputation {k} %", im.loc[k, "pct"], m, 0.051)
    check(f"FE imputation {k} lo", im.loc[k, "lo"], lo, 0.051); check(f"FE imputation {k} hi", im.loc[k, "hi"], hi, 0.051)
    if p is not None:
        check(f"FE imputation {k} rank p", im.loc[k, "p_rank"], p, 0.0051)
for k, (lo, hi) in E["imputation_placebo_range_interval"].items():
    check(f"FE imputation {k} placebo-range interval lo", im.loc[k, "ct_lo"], lo, 0.051); check(f"FE imputation {k} placebo-range interval hi", im.loc[k, "ct_hi"], hi, 0.051)
nb = pd.read_csv(R / "outputs/sdid_bihar_no_neighbours.csv").set_index("window").loc["Apr-Dec 2016"]
for lab, v, tol in zip(("pct", "lo", "hi", "p_rank"), E["sdid_without_neighbours"], (0.051, 0.051, 0.051, 0.0051)):
    check(f"SDID without neighbouring states {lab}", nb[lab], v, tol)
check("FE Bihar trend %/year", im.loc["with Bihar trend|Apr-Dec 2016", "lam_pct_per_year"], E["imputation_trend_pct_per_year"], 0.051)
ptt = pd.read_csv(R / "outputs/did/imputation_placebo_in_time.csv", index_col=0)
for mod, key in (("no trend", "imputation_placebo_in_time_no_trend"), ("with Bihar trend", "imputation_placebo_in_time_trend")):
    for lab, v, tol in zip(("pct", "lo", "hi", "p_rank"), E[key], (0.051, 0.051, 0.051, 0.0051)):
        check(f"FE placebo in time ({mod}) {lab}", ptt.loc[mod, lab], v, tol)
dj = json.loads((R / "outputs/did/diagnostics.json").read_text())
for k, v in E["event_study"].items():
    check(f"event study {k}", dj["event_study"][k], v, 0.0051 if k == "Q_p_rank" else 0.051)
for k, v in E["fe_diagnostics"].items():
    check(f"FE residual diagnostics {k}", dj["diagnostics"][k], v, 0 if k == "lb_states_p_lt_05" else 0.0051)
od = json.loads((R / "outputs/overdispersion.json").read_text())
check("Poisson Pearson dispersion", od["pearson_dispersion"], E["overdispersion"]["pearson_dispersion"], 0.051)
check("Cameron-Trivedi t", od["ct_t"], E["overdispersion"]["ct_t"], 0.051)
SPAN = {"Apr-Dec 2016 (months 0-8)": ("2016-04", "2016-12"), "Apr 2016-Mar 2017 (first year)": ("2016-04", "2017-03"),
        "Jan-Mar 2017 (months 9-11)": ("2017-01", "2017-03"), "Apr-Dec 2017 (SC highway ban in donors)": ("2017-04", "2017-12"),
        "placebo Apr 2015-Dec 2015": ("2015-04", "2015-12")}
for tag, key in (("main", "bayes"), ("placebo2015", "bayes_placebo")):
    z = np.load(R / f"outputs/bayes_bihar_{tag}.npz", allow_pickle=True)   # our own output (string date array)
    d = pd.to_datetime(z["dates"]); mu = z["mu"].astype(float); y = z["y"]
    for k, (m, lo, hi) in E[key].items():
        a_, b_ = SPAN[k]
        msk = (d >= a_) & (d <= pd.Timestamp(b_) + pd.offsets.MonthEnd(0))
        r = y[msk].sum() / mu[:, msk].sum(1); q = 100 * (np.percentile(r, [50, 2.5, 97.5]) - 1)
        for lab, g, w in zip(("median", "lo", "hi"), q, (m, lo, hi)):
            check(f"Bayes {k} {lab} (from draws)", g, w, 0.051)
z = np.load(R / "outputs/bayes_bihar_main.npz", allow_pickle=True); d = pd.to_datetime(z["dates"])
msk = (d >= "2016-04-01") & (d <= "2016-12-01"); mu = z["mu"].astype(float)
check("Bayes Apr-Dec 2016 observed", z["y"][msk].sum(), E["bayes_counts"]["observed"], 0)
check("Bayes Apr-Dec 2016 expected (median)", np.median(mu[:, msk].sum(1)), E["bayes_counts"]["expected"], 0.5)
check("Bayes Apr-Dec 2016 deaths averted (median)", np.median(mu[:, msk].sum(1) - z["y"][msk].sum()), E["bayes_counts"]["averted"], 0.5)
bd = json.loads((R / "outputs/bayes/main_diag.json").read_text()); B = E["bayes_checks"]
sampled = ("a", "sig_seas", "z_seas", "delta_raw", "rho", "sig_u", "phi", "e")
check("Bayes sampled parameters", sum(bd["diag"][k]["n"] for k in sampled), B["n_sampled_params"], 0)
rmax = max(v["rhat_max"] for k, v in bd["diag"].items() if k != "delta_raw")
check("Bayes max R-hat over identified parameters is <= 1.01", 1.01 if rmax <= 1.01 else rmax, B["max_rhat_identified"], 0)
check("Bayes 95% predictive coverage", bd["ppc"]["cov95"], B["cov95"], 0.0051)
held = [s for g in range(4) for s in json.loads((R / f"outputs/bayes/main_space{g}_diag.json").read_text())["space"]
        if s["period"] == "Apr-Dec 2016"]
check("Bayes withheld states with CrI covering zero (of 16)", sum(s["crI_covers_zero"] for s in held), B["heldout_cover_zero"], 0)
rc = pd.read_csv(R / "outputs/recording_check.csv").set_index("outcome")
for k, v in E["recording_relative_pct"].items():
    check(f"recording {k} relative %", rc.loc[k, "relative_pct"], v, 0.051)
tod = pd.read_csv(R / "outputs/time_of_day_mechanism.csv").set_index("year")
check("night/day triple difference 2016 %", tod.loc[2016, "triple_diff_pct"], E["night_day_triple_diff_2016"], 0.051)
print(f"\n{n - len(fails)}/{n} checks passed"); sys.exit(1 if fails else 0)
