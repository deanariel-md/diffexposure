"""Run every analysis script in dependency order.

    python run_all.py                 # everything the data on disk allows
    python run_all.py --quick         # leave out the steps that take minutes
    python run_all.py --only egfr     # scripts whose path contains "egfr"

Run it from the repository root after `python download_data.py data`. Each script writes
results/<script name>.json. A script whose data are missing is skipped with a message, and so is
any script that reads the output of a skipped or failed one. The occult hypoxaemia scripts need
BOLD at data/BOLD/bold_dataset.csv (see data/README.md); without it they are skipped.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

# (script, data it needs, scripts whose results it reads, minutes if long (-1: the longest))
STEPS = [
    ("theory/two_rung_identity.py", [], [], 0),
    ("theory/two_rung_estimator.py", [], [], 0),
    ("theory/two_rung_variance.py", [], [], 17),
    ("theory/bracket_failure.py", [], [], 0),
    ("theory/cox_bracket_limits.py", [], [], 0),
    ("theory/omega_sensitivity.py", [], [], 0),
    ("theory/recover_second_rung.py", [], [], 0),

    ("placebo/bp_placebo_ladder.py", ["NHANES"], [], 0),
    ("placebo/bp_placebo_design_variance.py", ["NHANES"], [], 0),
    ("theory/two_rung_analytic_se.py", ["NHANES"], [], 0),
    ("theory/two_rung_bootstrap.py", ["NHANES"], [], 0),
    ("placebo/bp_error_structure.py", ["NHANES"], [], 0),
    ("placebo/bp_drift_model.py", [], ["placebo/bp_error_structure.py"], 0),
    ("placebo/error_model_weights.py", [], [], 0),
    ("placebo/bp_identity_residualised.py", ["NHANES"], [], 0),
    ("placebo/nhanes3_placebo.py", ["NHANES3"], [], 0),
    ("placebo/nhanes3_identity_residualised.py", ["NHANES3"], [], 0),
    ("placebo/nhanes3_design_variance.py", ["NHANES3"], [], 0),
    ("placebo/random_reading_order.py", ["NHANES", "NHANES3"], [], 3),
    ("placebo/placebo_error_models.py", ["NHANES", "NHANES3", "SIMS"], [], -1),

    ("egfr/egfr_discordance_definitions.py", ["NHANES"], [], 0),
    ("egfr/egfr_two_rung.py", ["NHANES"], [], 0),
    ("egfr/egfr_decomposition.py", ["NHANES"], [], 0),
    ("theory/regression_calibration.py", ["NHANES"], [], 0),
    ("egfr/egfr_lean_mass.py", ["NHANES"], [], 0),
    ("egfr/egfr_weighted_sensitivity.py", ["NHANES"],
     ["egfr/egfr_two_rung.py", "egfr/egfr_decomposition.py", "egfr/egfr_lean_mass.py"], 8),
    ("egfr/egfr_ratio_sweep.py", [], ["egfr/egfr_two_rung.py"], 0),
    ("egfr/egfr_naive_vs_two_rung.py", ["NHANES"], [], 0),
    ("egfr/egfr_combined_vs_unadjusted.py", ["NHANES"], [], 0),
    ("egfr/egfr_reference_ratio.py", ["NHANES"], [], 0),
    ("robustness/weights_and_follow_up.py", ["NHANES", "NHANES3"], [], 0),
    ("theory/cox_attenuation.py", [], [], 13),
    ("placebo/gap_and_error_models.py", ["NHANES", "NHANES3"], [], 0),
    ("theory/induced_coefficient.py", [], ["placebo/gap_and_error_models.py"], 0),

    ("oximetry/occult_hypoxaemia_ladder.py", ["BOLD"], [], 0),
    ("oximetry/occult_hypoxaemia_error_variances.py", ["BOLD"], [], 0),
    ("oximetry/occult_hypoxaemia_noncollapsibility.py", [], [], 0),
    ("oximetry/occult_hypoxaemia_band_pooled.py", [], ["oximetry/occult_hypoxaemia_ladder.py"], 0),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder made by download_data.py (default: data)")
    ap.add_argument("--quick", action="store_true", help="leave out the steps that take minutes")
    ap.add_argument("--only", nargs="*", default=[], help="run only scripts whose path contains one of these")
    ap.add_argument("--sims", default="1000", help="surveys per setting in placebo_error_models.py (default 1000)")
    ap.add_argument("--keep-going", action="store_true", help="carry on after a script fails")
    a = ap.parse_args()

    os.chdir(ROOT)
    os.makedirs("results", exist_ok=True)
    data = {
        "NHANES": os.path.join(a.data, "NHANES"),
        "NHANES3": os.path.join(a.data, "NHANES3"),
        "BOLD": os.path.join(a.data, "BOLD", "bold_dataset.csv"),
    }
    present = {
        "NHANES": os.path.exists(os.path.join(data["NHANES"], "DEMO.xpt")),
        "NHANES3": os.path.exists(os.path.join(data["NHANES3"], "exam.dat")),
        "BOLD": os.path.isfile(data["BOLD"]),
        "SIMS": True,
    }
    if not present["BOLD"]:
        print("BOLD not found at %s: the occult hypoxaemia scripts that read it will be skipped. "
              "BOLD needs PhysioNet credentials; see data/README.md." % data["BOLD"])
    for k in ("NHANES", "NHANES3"):
        if not present[k]:
            print("%s not found in %s: run `python download_data.py %s` first. Scripts that need it "
                  "will be skipped." % (k, data[k], a.data))

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done, skipped, failed = set(), [], []
    t_all = time.time()
    for script, needs, reads, minutes in STEPS:
        if a.only and not any(s in script for s in a.only):
            continue
        why = None
        missing = [n for n in needs if not present[n]]
        if missing:
            why = "needs " + ", ".join(missing)
        elif a.quick and minutes:
            why = ("--quick (the longest simulation)" if minutes < 0
                   else "--quick (takes about %d minutes)" % minutes)
        else:
            # a prerequisite counts if it ran now or its result is already on disk
            lacking = [r for r in reads if r not in done and not os.path.exists(
                os.path.join("results", os.path.basename(r).replace(".py", ".json")))]
            if lacking:
                why = "reads the results of " + ", ".join(lacking)
        if why:
            print("SKIP  %-50s %s" % (script, why))
            skipped.append(script)
            continue
        args = [data[n] for n in needs if n in data]
        if "SIMS" in needs:
            args.append(a.sims)
        print("RUN   %-50s %s" % (script, " ".join(args)), flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.join("scripts", script), *args], env=env)
        if rc == 0:
            done.add(script)
            print("OK    %-50s %.0f s" % (script, time.time() - t0), flush=True)
        else:
            failed.append(script)
            print("FAIL  %-50s exit code %d" % (script, rc), flush=True)
            if not a.keep_going:
                break

    print("\n%d ran, %d skipped, %d failed in %.0f s." % (len(done), len(skipped), len(failed),
                                                         time.time() - t_all))
    for s in failed:
        print("failed:", s)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
