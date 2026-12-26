<h1 align="center">When two measurements disagree</h1>
<p align="center">An R package and the analysis code for studies that use the difference between two measurements as an exposure.</p>
<p align="center"><img alt="R 4.1 or later" src="https://img.shields.io/badge/R-4.1%2B-2450c4"> <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-2450c4"> <img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2450c4"></p>

## What this is

Two tests of the same quantity often disagree: kidney function from creatinine and from cystatin C,
or a pulse oximeter and a blood gas. Studies ask whether that difference predicts harm, and many
adjust for one of the two measurements. The answer then depends on which one.

The `diffexposure` package takes the two adjusted models and returns both estimates, the range
between them (the bracket) and one combined estimate with its interval. The scripts reproduce the
analyses in the paper.

```mermaid
flowchart LR
  A["Model adjusted for<br>measurement 1"] --> C["Both estimates,<br>reported as a bracket"]
  B["Model adjusted for<br>measurement 2"] --> C
  C --> D["Combined estimate, when the<br>error-variance ratio is known"]
```

## Use it on your own data

```r
install.packages("remotes")
remotes::install_github("deanariel-md/diffexposure")
```

Compute the difference, fit the model once for each measurement on the same rows, and pass both fits:

```r
library(diffexposure)
library(survival)

dat$d <- dat$m2 - dat$m1
fit1 <- coxph(Surv(time, event) ~ d + age + sex + m1, data = dat)
fit2 <- coxph(Surv(time, event) ~ d + age + sex + m2, data = dat)

two_rung(fit1, fit2, term = "d", m1 = dat$m1, m2 = dat$m2,
         z = dat[, c("age", "sex")], exponentiate = TRUE)
```

`two_rung()` accepts `coxph`, `glm` and `lm` fits. Without a `ratio` it estimates the ratio of the two
error variances from the pair of measurements, and the combined estimate is then close to the one
adjusted for neither measurement. To add information, pass a ratio from repeat readings or from a study
that compared both tests with a reference standard:

| Function | Use it when you have |
|---|---|
| `two_rung_ratio_replicates()` | two measurements per person by each instrument |
| `two_rung_ratio_three_readings()` | three readings per person by one instrument |
| `two_rung_ratio_validation()` | published spreads of the differences from a reference standard |
| `two_rung_ratio_identity()` | one pair per person |

If the exposure takes two values, or the check on the error variances fails, the function returns the
two estimates and computes no correction. `example(two_rung)` runs it on simulated data.

## Reproduce the analyses

```
pip install -r requirements.txt
python download_data.py data
python run_all.py
```

Run these from the repository root with Python 3.12 or later. The download is about 340 MB. Each
script writes `results/<script name>.json`. `python run_all.py --quick` leaves out the five steps
that take minutes: three simulations of 8 to 17 minutes each on a desktop computer,
`random_reading_order.py` (3 minutes) and `placebo_error_models.py`, which takes longest.

`Rscript inst/examples/nhanes_example.R data/NHANES` runs the R package on the kidney and blood
pressure examples.

## Data

The blood pressure and kidney analyses use public NHANES files, which `download_data.py` fetches from
the CDC. The occult hypoxaemia analysis uses BOLD, which needs PhysioNet credentials and cannot be
shared here. `data/README.md` says how to get it. Without it, `run_all.py` skips those scripts.

## What reproduces what

In file names and output, `placebo` is the blood pressure negative control, `rung` is the estimate
adjusted for one measurement, and `two_rung` is the combined estimate.

| Result | Script in `scripts/` |
|---|---|
| Blood pressure, NHANES III | `placebo/nhanes3_placebo.py` |
| Blood pressure, NHANES 1999-2004 | `placebo/bp_placebo_ladder.py`, `placebo/bp_error_structure.py` |
| Gap between the two estimates, clustered intervals, other error models | `placebo/gap_and_error_models.py`, `placebo/bp_placebo_design_variance.py`, `placebo/nhanes3_design_variance.py`, `placebo/bp_drift_model.py`, `placebo/error_model_weights.py` |
| Check on the error variances | `placebo/bp_identity_residualised.py`, `placebo/nhanes3_identity_residualised.py` |
| Order of the two readings assigned at random | `placebo/random_reading_order.py` |
| Simulated surveys with no true effect | `placebo/placebo_error_models.py` |
| Kidney function discordance | `egfr/egfr_two_rung.py`, `egfr/egfr_discordance_definitions.py`, `egfr/egfr_ratio_sweep.py` |
| Kidney estimate with weights from studies against measured GFR | `egfr/egfr_reference_ratio.py` |
| Other determinants, lean mass, survey weights | `egfr/egfr_decomposition.py`, `egfr/egfr_lean_mass.py`, `egfr/egfr_weighted_sensitivity.py` |
| Survey weights and follow-up periods, kidney and blood pressure | `robustness/weights_and_follow_up.py` |
| Combined estimate against the one adjusted for neither measurement | `egfr/egfr_naive_vs_two_rung.py`, `egfr/egfr_combined_vs_unadjusted.py` |
| Occult hypoxaemia, by cut-offs and as a continuous difference | `oximetry/occult_hypoxaemia_ladder.py`, `oximetry/occult_hypoxaemia_band_pooled.py` |
| Oximeter and blood gas error, non-collapsibility | `oximetry/occult_hypoxaemia_error_variances.py`, `oximetry/occult_hypoxaemia_noncollapsibility.py` |
| Induced coefficient, bracket, correlated errors | `theory/induced_coefficient.py`, `theory/bracket_failure.py`, `theory/cox_bracket_limits.py`, `theory/omega_sensitivity.py` |
| Combined estimate: equivalence, simulation, unreported estimate | `theory/two_rung_identity.py`, `theory/regression_calibration.py`, `theory/two_rung_estimator.py`, `theory/recover_second_rung.py` |
| Its variance and its bias in Cox models | `theory/two_rung_variance.py`, `theory/two_rung_analytic_se.py`, `theory/two_rung_bootstrap.py`, `theory/cox_attenuation.py` |
| What published kidney studies adjust for | `literature/liu2025_adjustment_count.csv` |

## Credits and licence

MIT licence. To cite the software, use `CITATION.cff`. Data sources and software are credited in
`CREDITS.md`.
