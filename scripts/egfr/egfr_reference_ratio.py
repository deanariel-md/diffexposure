"""The combined eGFR estimate when validation studies against measured GFR supply the weights.

    python scripts/egfr/egfr_reference_ratio.py <nhanes_dir>

Two published sources, each independent of NHANES, say how much weight each test deserves:

1. Precision against measured GFR (Inker 2012, table 3, external validation, 1119 people). The study
   gives the interquartile range of measured minus estimated GFR for the creatinine equation, the
   cystatin C equation and the average of the two. With V1, V2 and VA the corresponding variances, the
   covariance of the first two differences is C = (4 VA - V1 - V2) / 2 and the error-variance ratio is
   (V1 - C) / (V2 - C). Error shared by the two equations, and error in measured GFR, are part of C and
   cancel. The interval is a parametric bootstrap of the three interquartile ranges.
2. The equation that uses both tests (Inker 2021), which was fitted to predict measured GFR. Adjusting
   for its value is regression calibration with published weights. The ratio that corresponds to it is
   the ratio of the two tests' coefficients when its values are regressed on the two eGFRs.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "lib"), HERE]

import two_rung_lib as L  # noqa: E402
from egfr_combined_vs_unadjusted import cohort  # noqa: E402

PEOPLE, IQR_CR, IQR_CYS, IQR_AVERAGE = 1119, 15.4, 16.4, 13.9  # Inker 2012, table 3, all participants
HIGH_GFR = (25.0, 22.6, 18.6)  # the same three numbers where estimated GFR is 90 or more
IQR_PER_SD = 1.3489795
BASE = ["age", "age2", "female"]
NHANES = sys.argv[1] if len(sys.argv) > 1 else "data/NHANES"


def ratio_from_precision(iqr1, iqr2, iqr_average):
    v1, v2, va = iqr1**2, iqr2**2, iqr_average**2
    shared = (4 * va - v1 - v2) / 2
    return (v1 - shared) / (v2 - shared)


def simulated_ratios(shape, reps=20000, seed=20261222):
    """Ratios from studies of the same size and precision, with normal or heavier-tailed errors."""
    rng = np.random.default_rng(seed)
    v1, v2, va = ((q / IQR_PER_SD) ** 2 for q in (IQR_CR, IQR_CYS, IQR_AVERAGE))
    shared = (4 * va - v1 - v2) / 2
    root = np.linalg.cholesky([[v1, shared], [shared, v2]])
    out = np.empty(reps)
    for i in range(reps):
        e = rng.standard_normal((PEOPLE, 2)) @ root.T
        if shape == "t5":
            e /= np.sqrt(rng.chisquare(5, PEOPLE) / 5)[:, None]
        q = np.percentile(np.column_stack([e, e.mean(axis=1)]), [25, 75], axis=0)
        out[i] = ratio_from_precision(*(q[1] - q[0]))
    return out


def equation_both(scr, scys, age, female):
    k, a = np.where(female, 0.7, 0.9), np.where(female, -0.219, -0.144)
    return (135 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -0.544
            * np.minimum(scys / 0.8, 1) ** -0.323 * np.maximum(scys / 0.8, 1) ** -0.778
            * 0.9961**age * np.where(female, 0.963, 1.0))


def hr(b, se):
    return [round(float(np.exp(b + s * 1.96 * se)), 3) for s in (0, -1, 1)]


def estimates(d, covariates, r, r_lo, r_hi, r_var):
    b1, p1, _ = L.rung(d, ["expo"] + covariates + ["egfr_cr"])
    b2, p2, _ = L.rung(d, ["expo"] + covariates + ["egfr_cys"])
    b3, p3, _ = L.rung(d, ["expo"] + covariates + ["egfr_both"])
    c = L.combine(b1, p1, b2, p2, r, None)
    se = float(np.sqrt(c["se"] ** 2 + c["wr"] ** 2 * r_var))
    at = lambda q: round(float(np.exp((b1 + q * b2) / (1 + q))), 3)  # noqa: E731
    return dict(n=int(len(d)), deaths=int(d.event.sum()),
                adjusted_creatinine=round(float(np.exp(b1)), 3), adjusted_cystatin=round(float(np.exp(b2)), 3),
                precision_ratio=hr(c["theta"], se), over_ratio_interval=[at(r_hi), at(r_lo)],
                published_equation=hr(b3, float(np.sqrt(np.sum(p3**2)))),
                ratio_giving_same_estimate=round(float((b1 - b3) / (b3 - b2)), 2))


def other_forms(d, r_high):
    """The published equation entered as a restricted cubic spline and as a logarithm, and the ratio
    from the validation participants with an estimated GFR of 90 or more."""
    s = d[["time", "event", "expo", "female"]].copy()
    age, v = d.age.to_numpy(float), d.egfr_both.to_numpy(float)
    s["a1"] = (age - age.mean()) / age.std()
    s["a2"] = s.a1**2
    s["v"] = x = (v - v.mean()) / v.std()
    s["log_v"] = np.log(v) - np.log(v).mean()
    k = np.percentile(x, [5, 35, 65, 95])
    cube = lambda t: np.maximum(x - t, 0) ** 3  # noqa: E731
    for j in (0, 1):
        s[f"s{j}"] = (cube(k[j]) - cube(k[2]) * (k[3] - k[j]) / (k[3] - k[2])
                      + cube(k[3]) * (k[2] - k[j]) / (k[3] - k[2])) / (k[3] - k[0]) ** 2
    out = {}
    for name, cols in (("spline", ["v", "s0", "s1"]), ("logarithm", ["log_v"])):
        b, p, _ = L.rung(s, ["expo", "a1", "a2", "female"] + cols)
        out[name] = hr(b, float(np.sqrt(np.sum(p**2))))
    b1, p1, _ = L.rung(d, ["expo"] + BASE + ["egfr_cr"])
    b2, p2, _ = L.rung(d, ["expo"] + BASE + ["egfr_cys"])
    c = L.combine(b1, p1, b2, p2, r_high, None)
    out["ratio_high_gfr"] = round(float(r_high), 2)
    out["combined_high_gfr"] = hr(c["theta"], c["se"])
    return out


def main():
    L.D = NHANES
    r = ratio_from_precision(IQR_CR, IQR_CYS, IQR_AVERAGE)
    sims = {s: simulated_ratios(s) for s in ("normal", "t5")}
    lo, hi = np.percentile(sims["normal"], [2.5, 97.5])
    v1, v2, va = IQR_CR**2, IQR_CYS**2, IQR_AVERAGE**2
    out = dict(
        precision=dict(
            ratio=round(float(r), 3), interval=[round(float(lo), 2), round(float(hi), 2)],
            interval_heavier_tails=[round(float(q), 2) for q in np.percentile(sims["t5"], [2.5, 97.5])],
            simulated_median=round(float(np.median(sims["normal"])), 3),
            error_correlation=round(float((4 * va - v1 - v2) / 2 / np.sqrt(v1 * v2)), 2),
            ratio_ignoring_shared_error=round(float(v1 / v2), 2)))
    d = cohort()
    age, female = d.age.to_numpy(float), d.female.to_numpy(float) == 1
    d["egfr_both"] = equation_both(d.SCR.to_numpy(float), d.SSCYST.to_numpy(float), age, female)
    X = np.column_stack([np.ones(len(d)), d.egfr_cr, d.egfr_cys] + [d[c] for c in BASE])
    coef, *_ = np.linalg.lstsq(X, d.egfr_both.to_numpy(float), rcond=None)
    fit = X @ coef
    out["published_equation"] = dict(
        weights=[round(float(c), 3) for c in coef[1:3]], ratio=round(float(coef[2] / coef[1]), 2),
        r_squared=round(float(np.corrcoef(fit, d.egfr_both)[0, 1] ** 2), 4))
    r_var = float(np.var(sims["normal"]))
    out["age_and_sex"] = estimates(d, BASE, r, lo, hi, r_var)
    out["other_forms"] = other_forms(d, ratio_from_precision(*HIGH_GFR))
    out["share_with_egfr_90_or_more"] = round(float(np.mean(d.egfr_both >= 90)), 2)
    out["share_with_egfr_below_60"] = round(float(np.mean(d.egfr_both < 60)), 3)

    def add(files, cols):
        return d.merge(L.stack(files, ["SEQN"] + cols), on="SEQN", how="left")

    d = add(("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["BMXBMI", "BMXWAIST"])
    d = add(("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["LBXCRP"])
    d = add(("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SMQ020", "SMQ040"])
    d = add(("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["DIQ010"])
    d["log_crp"] = np.log(d.LBXCRP.clip(lower=0.01))
    d["ever_smoke"] = (d.SMQ020 == 1).astype(float)
    d["now_smoke"] = d.SMQ040.isin([1, 2]).astype(float)
    d["diabetes_dx"] = (d.DIQ010 == 1).astype(float)
    other = ["BMXBMI", "BMXWAIST", "log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
    out["other_determinants_added"] = estimates(d.dropna(subset=other).copy(), BASE + other, r, lo, hi, r_var)
    os.makedirs("results", exist_ok=True)
    with open("results/egfr_reference_ratio.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
