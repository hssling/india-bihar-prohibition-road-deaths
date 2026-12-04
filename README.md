# Road traffic deaths after total alcohol prohibition in Bihar, India

Data and code for a natural-experiment evaluation of Bihar's total alcohol prohibition (country liquor banned on 1 April 2016, all alcohol from 5 April 2016) on police-recorded road traffic deaths. Bihar is compared with Indian states that did not change alcohol policy. The study uses three designs with a comparison group, placebo tests, a time-of-day mechanism test, an under-recording check and a full set of model checks.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24060121.svg)](https://doi.org/10.5281/zenodo.24060121)
[![reproduce-and-verify](https://github.com/hssling/india-bihar-prohibition-road-deaths/actions/workflows/verify.yml/badge.svg)](https://github.com/hssling/india-bihar-prohibition-road-deaths/actions/workflows/verify.yml)

**Status.** The accompanying manuscript is under review. Until the article is published, please cite this archive: Siddalingaiah H S. *Road traffic deaths after total alcohol prohibition in Bihar, India: data and code* (v1.1.0). Zenodo; 2026. https://doi.org/10.5281/zenodo.24060121. This concept DOI always resolves to the latest version.

## Main findings (v1.1.0)

| Design | April–December 2016 | Placebo (date moved to April 2015) |
|---|---|---|
| Bayesian counterfactual imputation (negative binomial, AR(1) state deviations) | −14.2% (95% CrI −23.9 to −3.8); 3,548 observed vs 4,137 expected, ≈590 deaths averted | +9.5% (−3.6 to +24.2) |
| Synthetic difference-in-differences | −15.2% (95% CI −24.6 to −4.7); most extreme of 17 states, rank p = 0.059 | −1.3% (rank p = 0.71) |
| Fixed-effects imputation + Bihar trend (trend from pre-period only) | −17.1% (−26.6 to −6.3); rank p = 0.059; placebo-range interval −27.4 to −6.3 | +6.1% (−3.8 to +17.0) |
| Fixed-effects imputation, no trend | −12.7% (−22.4 to −1.8); rank p = 0.12; placebo-range interval −18.6 to +0.3 | +6.7% (−2.2 to +16.5) |
| Synthetic DiD without the three neighbouring states (Jharkhand, Uttar Pradesh, West Bengal) | −14.4% (−24.7 to −2.6); rank p = 0.071 (minimum with 13 placebos) | −0.9% |
| Seasonal-difference event study | −15.5% (−23.7 to −6.3); pre-policy leads jointly p = 0.53 | — |

Confidence intervals come from the placebo distribution: the 16 comparison states with at least 100 deaths a month, each treated in turn. With 17 states the smallest attainable rank p-value is 1/17 = 0.059.

**No fall was detectable after December 2016.** For January–March 2017, the last months before the Supreme Court's highway liquor restrictions began in the comparison states, the estimates were −1.5% (Bayesian, 95% CrI −16.8 to +16.7) and −6.0% (fixed effects with trend, 95% CI −20.8 to +11.6). These intervals are wide, so the duration of the effect is uncertain. Later comparisons are biased toward zero by those restrictions.

**It was not concentrated at night.** Night-time accidents did not fall more than daytime accidents: the night/day ratio rose by 4.8% relative to comparison states.

**Recording changes don't explain it.** Recorded accidents, injuries and deaths fell by similar proportions (−19.6%, −19.8% and −15.1%). Pure under-recording would have hit injuries hardest, which is not what the data show.

**Model checks.**
- Counts are overdispersed: Pearson dispersion 5.4; Cameron–Trivedi t = 24.1.
- Every Bayesian parameter that enters the likelihood has R̂ ≤ 1.008, with no divergences.
- 97.7% of state-months fall inside their 95% posterior predictive intervals.
- The AR(1) innovations show no residual autocorrelation.
- With the post-policy months withheld, 15 of the 16 comparison states had credible intervals that included zero.
- Persistence ρ sits at its prior bound of 0.98. Raising the bound to 0.999 gives −14.5% (−23.9 to −4.1).

## Reproduce

```bash
pip install -r requirements.txt
python verify.py          # recomputes 85 reported numbers from data/ and outputs/ (seconds)
python run_pipeline.py    # re-runs synthetic DiD, fixed-effects imputation, event study, diagnostics,
                          # overdispersion and recording checks, and figures, then verify (about 15 minutes)
```

Optional steps:
- **Refit the Bayesian models in NumPyro.** Run `pip install -r requirements-bayes.txt`, then `python run_pipeline.py --bayes`. This refits the primary model, the placebo, five alternative specifications and the 12 held-out calibration fits, and takes several hours on a laptop.
- **Rebuild the time-of-day table from the MoRTH reports.** Run `python scripts/fetch_raw_reports.py`, then `python run_pipeline.py --build`.

On every push, GitHub Actions re-runs the frequentist analyses on Linux and then runs `verify.py`.

## Contents

| Path | Contents |
|---|---|
| `data/rai_state_month_2014_2024.csv` | **State × month road deaths, accidents and injuries, 2014–2024.** Taken from the MoRTH *Road Accidents in India* annexures and reconciled to national totals. Built and archived with the MV Act fines study ([doi:10.5281/zenodo.24055110](https://doi.org/10.5281/zenodo.24055110)). |
| `data/time_of_day_state_year.csv` | State-wise annual accidents by day (06–18 h) and night (18–06 h), 2014–2017. Each row's eight 3-hour slots sum to the printed total. |
| `src/sdid_bihar.py` | Synthetic difference-in-differences with 25 comparison states. Inference uses the placebo standard error and rank p-values. Three seasonal adjustments are available (`SEASON=untreated\|all\|pre`), and `DROP=neighbours` removes the three states bordering Bihar. |
| `src/did_models.py` | Fixed-effects imputation estimator (with and without a Bihar trend), the in-time placebo, the seasonal-difference event study with a joint lead test, and residual diagnostics. |
| `src/overdispersion.py` | Poisson GLM dispersion and the Cameron–Trivedi test. |
| `src/bayes_bihar.py` | NumPyro negative-binomial model with stationary AR(1) state deviations. Bihar's post-ban months are masked, so the model predicts them as counterfactuals. Covers rank-normalized R̂ and bulk/tail ESS for every parameter, posterior predictive checks and innovation autocorrelation. Environment switches: `PLACEBO=1`, `VARIANT=poisson\|ar0\|ar2\|rho999\|wide`, `GROUP=0–3` (held-out calibration). |
| `src/recording_check.py`, `src/time_of_day_mechanism.py` | Under-recording check and night-time mechanism test. |
| `src/fig_bihar_tip.py`, `src/fig_diagnostics.py` | Figures 1–3 and Appendix Figures A1–A3. |
| `src/sdid.py` | Estimator and panel loader, shared with the fines study. |
| `outputs/` | Results tables, SDID weights and fits, and figures. |
| `outputs/did/` | Imputation estimates, placebos, event-study quarters, residuals and diagnostics. |
| `outputs/bayes/` | Bayesian diagnostics (`*_diag.json`), posterior draws (`.npz`) and sampling logs. |
| `results/expected_key_results.json` | Values reported in the manuscript, checked by `verify.py`. |

Five states with their own prohibition regimes or major alcohol-policy changes are excluded from every comparison group: Gujarat, Kerala, Manipur, Mizoram and Nagaland. Estimates after March 2017 are long-range model predictions and are not interpreted causally. From April 2017 the Supreme Court's highway liquor restrictions also applied in the comparison states.

## Changelog

**v1.1.0 (December 2026).** Revision prompted by peer review ([doi:10.5281/zenodo.24823986](https://doi.org/10.5281/zenodo.24823986)).
- **Fixed effects.** The two-way fixed-effects model with a Bihar trend is replaced by an imputation estimator. Both the trend and the fixed effects are now estimated from untreated state-months only, so post-policy months cannot bend the counterfactual.
- **Event study.** Added a seasonal-difference event study with a joint test of the pre-policy leads.
- **Inference.** All frequentist intervals now come from the placebo distribution. Robust standard errors were removed; they had understated uncertainty with a single treated state.
- **Spillover check.** Synthetic DiD was rerun without Bihar's three neighbouring states (`DROP=neighbours`).
- **Placebo-range intervals.** Added Conley–Taber-type intervals for the fixed-effects imputation estimates.
- **Synthetic DiD.** Now uses the same 25 comparison states as the Bayesian model (previously 23), and calendar-month means are computed from untreated months. The estimate moves from −16.4% to −15.2%. Unit weights in `sdid_weights.csv` are for the primary window, April–December 2016.
- **Bayesian model.** Added:
  - full convergence diagnostics;
  - posterior predictive checks;
  - innovation autocorrelation;
  - five alternative specifications;
  - held-out calibration on the 16 comparison states.
- **Rounding.** Corrected the Bayesian April–December 2017 lower bound from −13.1 to −13.0.
- **Removed files.** `src/trend_did.py` and the v1.0.0 logs are gone. A misapplied Wooldridge serial-correlation test was also dropped. The sampling logs for the AR(2) and widened-prior variants are not included because those files were overwritten during the run. Their diagnostics JSON files are complete and are the record for those fits.

**v1.0.0 (November 2026).** Initial release ([doi:10.5281/zenodo.24060122](https://doi.org/10.5281/zenodo.24060122)).

## Licences

- **Code:** MIT.
- **Derived data:** CC BY 4.0.
- **Raw reports:** the MoRTH reports are Government of India publications, redistributed unmodified through the fines study's archive.

## Author

Siddalingaiah H S, Department of Community Medicine, Shridevi Institute of Medical Sciences and Research Hospital, Tumakuru, Karnataka, India. ORCID [0000-0002-4771-8285](https://orcid.org/0000-0002-4771-8285).
