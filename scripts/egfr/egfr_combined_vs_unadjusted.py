"""Why the combined eGFR estimate differs from the estimate adjusted for neither measurement.

    python scripts/egfr/egfr_combined_vs_unadjusted.py <nhanes_dir>

At the cross-sectional error-variance ratio the weighted mean of the two eGFRs is uncorrelated with
discordance over the whole cohort, so the two estimates are equal in a linear model. The script checks
that, gives the correlation by age and by vital status, and repeats the Cox comparison within two age
groups. It also checks that, with linear adjustment, the gap between the two adjusted estimates is the
sum of the coefficients of the two tests in one joint model."""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "lib"), os.path.join(HERE, "..", "placebo")]
NHANES = sys.argv[1] if len(sys.argv) > 1 else "data/NHANES"

import two_rung_lib as L  # noqa: E402
from random_reading_order import Cox, z  # noqa: E402


def cohort():
    cr = []
    for f, var in (("LAB18.xpt", "LBXSCR"), ("L40_B.xpt", "LBDSCR"), ("L40_C.xpt", "LBXSCR")):
        a = L.read_xpt(f, ["SEQN", "LBXSCR", "LBDSCR"])
        a = a.rename(columns={var if var in a.columns else a.columns[-1]: "SCR"})[["SEQN", "SCR"]]
        if f == "LAB18.xpt":
            a["SCR"] = 1.013 * a["SCR"] + 0.147  # calibration of the 1999-2000 creatinine assay
        cr.append(a)
    demo = L.stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR"])
    mort = pd.concat([L.read_mort(f"NHANES_{y}_MORT_2019_PUBLIC.dat")
                      for y in ("1999_2000", "2001_2002", "2003_2004")], ignore_index=True)
    d = demo.merge(pd.concat(cr, ignore_index=True), on="SEQN").merge(
        L.read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST"]), on="SEQN").merge(mort, on="SEQN")
    for c in ("eligstat", "mortstat", "permth_exm"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.eligstat == 1].dropna(subset=["mortstat", "permth_exm", "SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
    d = d[(d.RIDAGEYR >= 18) & (d.SCR > 0.1) & (d.SSCYST > 0.1) & (d.permth_exm > 0)].reset_index(drop=True)
    age, female = d.RIDAGEYR.to_numpy(float), (d.RIAGENDR == 2).to_numpy()
    d["egfr_cr"] = L.egfr_cr(d.SCR.to_numpy(float), age, female)
    d["egfr_cys"] = L.egfr_cys(d.SSCYST.to_numpy(float), age, female)
    d["age"], d["age2"], d["female"] = age, age**2, female.astype(float)
    d["time"], d["event"] = d.permth_exm.astype(float), d.mortstat.astype(int)
    d["expo"] = z(d.egfr_cr - d.egfr_cys)
    return d


def residual(v, C):
    return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]


def cross_sectional_ratio(cr, cys, C):
    a, b = residual(cr, C), residual(cys, C)
    shared = np.mean(a * b)
    return (a.var() - shared) / (b.var() - shared)


def compare(d):
    """Cox estimates per standard deviation of discordance: adjusted for neither test, and combined."""
    cov = [z(d[c].to_numpy(float)) for c in ("age", "age2", "female")]
    C = np.column_stack([np.ones(len(d))] + cov)
    cr, cys, x = (d[c].to_numpy(float) for c in ("egfr_cr", "egfr_cys", "expo"))
    r = cross_sectional_ratio(cr, cys, C)
    level = (cr + r * cys) / (1 + r)
    cox = Cox(d.time, d.event)

    def first(*cols):
        return float(cox.fit(np.column_stack(cols))[0][0])

    return dict(n=int(len(d)), deaths=int(d.event.sum()), ratio=float(r),
                HR_neither=float(np.exp(first(x, *cov))), HR_combined=float(np.exp(first(x, *cov, z(level))))), level


def partial_correlation(d, level, m):
    C = np.column_stack([np.ones(m.sum())] + [z(d.loc[m, c].to_numpy(float)) for c in ("age", "age2")]
                        + [d.loc[m, "female"].to_numpy(float)])
    return float(np.corrcoef(residual(d.expo.to_numpy(float)[m], C), residual(level[m], C))[0, 1])


def main():
    L.D = NHANES
    d = cohort()
    out, level = compare(d)
    age, died = d.age.to_numpy(float), d.event.to_numpy() == 1
    groups = {"all": age > 0, "died": died, "survived": ~died, "age_18_39": age < 40,
              "age_40_59": (age >= 40) & (age < 60), "age_60_74": (age >= 60) & (age < 75), "age_75_up": age >= 75}
    out["correlation_of_discordance_with_level"] = {k: partial_correlation(d, level, m) for k, m in groups.items()}
    cov = [z(d[c].to_numpy(float)) for c in ("age", "age2", "female")]
    X = np.column_stack([np.ones(len(d)), d.expo.to_numpy(float)] + cov)
    y = died.astype(float)

    def ols(M):
        return float(np.linalg.lstsq(M, y, rcond=None)[0][1])

    out["linear_model"] = dict(neither=ols(X), combined=ols(np.column_stack([X, level])))
    for name, m in (("under_60", age < 60), ("60_and_over", age >= 60)):
        out[name] = compare(d[m].reset_index(drop=True))[0]
    cox, x = Cox(d.time, d.event), d.expo.to_numpy(float)
    cr, cys = d.egfr_cr.to_numpy(float), d.egfr_cys.to_numpy(float)
    b1, b2 = (cox.fit(np.column_stack([x] + cov + [z(v)]))[0][0] for v in (cr, cys))
    joint = cox.fit(np.column_stack([cr, cys] + cov))[0]
    out["gap"] = dict(log_scale=float(b1 - b2),
                      sum_of_joint_coefficients=float(-(joint[0] + joint[1]) * (cys - cr).std(ddof=1)))
    os.makedirs("results", exist_ok=True)
    with open("results/egfr_combined_vs_unadjusted.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
