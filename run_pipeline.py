"""Re-run the analysis: python run_pipeline.py [--bayes] [--build]
  default : synthetic DiD (three seasonal adjustments; without neighbouring states), fixed-effects imputation and event study with diagnostics,
            overdispersion test, recording check, figures, then verify.py (about 15 minutes)
  --bayes : refit the Bayesian models: primary, placebo, five variants and the held-out calibration runs
            (NumPyro; pip install -r requirements-bayes.txt; several hours on a laptop)
  --build : rebuild the time-of-day table from the raw reports (python scripts/fetch_raw_reports.py first)"""
import os, pathlib, subprocess, sys
R = pathlib.Path(__file__).resolve().parent
def run(script, *args, **env):
    subprocess.run([sys.executable, script, *map(str, args)], cwd=R, check=True, env={**os.environ, **env})
if "--build" in sys.argv: run("src/time_of_day_mechanism.py")
for season in ("untreated", "all", "pre"): run("src/sdid_bihar.py", SEASON=season)
run("src/sdid_bihar.py", DROP="neighbours")
for s in ("did_models", "overdispersion", "recording_check"): run(f"src/{s}.py")
if "--bayes" in sys.argv:
    run("src/bayes_bihar.py"); run("src/bayes_bihar.py", PLACEBO="1")
    for v in ("poisson", "ar0", "ar2", "rho999", "wide"): run("src/bayes_bihar.py", VARIANT=v)
    for v in ("main", "poisson", "ar0"):
        for g in range(4): run("src/bayes_bihar.py", VARIANT=v, GROUP=str(g))
run("src/fig_bihar_tip.py"); run("src/fig_diagnostics.py"); run("verify.py")
