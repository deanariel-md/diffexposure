"""Survey weights and follow-up periods: the kidney and blood pressure estimates refitted with each.

    python scripts/robustness/weights_and_follow_up.py <NHANES dir> <NHANES III dir>

Hazard ratios are per standard deviation of the difference. In the weighted fits the standard deviation
is the weighted one. Each follow-up period is a separate Cox model of the people still under observation
when it starts, with the standard deviation of the whole cohort. Blood pressure models hold a reading
fixed with a linear term. Intervals use the robust variance.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", d) for d in ("egfr", "placebo", "lib")]

import egfr_weighted_sensitivity as W  # noqa: E402  (reads the NHANES folder from sys.argv[1])
import egfr_reference_ratio as V  # noqa: E402
import nhanes3_placebo as N3  # noqa: E402

NHANES3 = sys.argv[2]


def estimates(d, x, held, covariates, w=None, r=None, r_var=0.0, period=None):
    """x is the difference; held names the two measurements. r is measurement 1 over measurement 2."""
    t, ev = d.time.to_numpy(float), d.event.to_numpy(float)
    w = np.ones(len(d)) if w is None else np.asarray(w, float) / np.mean(w)
    centre = np.average(x, weights=w)
    sd = float(np.sqrt(np.average((x - centre) ** 2, weights=w)))
    keep = np.ones(len(d), bool)
    if period:
        keep = t > period[0]
        ev = ev * (t <= period[1])
        t = np.minimum(t, period[1])
    z = (x - centre) / sd

    def cox(extra):
        X = np.column_stack([z] + [d[c].to_numpy(float) for c in covariates + extra])
        b, phi, _ = W.cox(t[keep], ev[keep], X[keep], w[keep], phi=True)
        return b, phi

    b1, p1 = cox([held[0]])
    b2, p2 = cox([held[1]])
    fits = {"adjusted for neither": cox([]), "adjusted for measurement 1": (b1, p1),
            "adjusted for measurement 2": (b2, p2), "gap": (b1 - b2, p1 - p2),
            "adjusted for the mean of the two": ((b1 + b2) / 2, (p1 + p2) / 2)}
    if r is not None:
        fits["combined, ratio from validation"] = ((b1 + r * b2) / (1 + r), (p1 + r * p2) / (1 + r))
    if "egfr_both" in d:
        fits["adjusted for the equation that uses both tests"] = cox(["egfr_both"])
    out = {"n": int(keep.sum()), "deaths": int(ev[keep].sum()), "sd_of_difference": round(sd, 2)}
    for name, (b, phi) in fits.items():
        extra = (b2 - b1) ** 2 / (1 + r) ** 4 * r_var if name.startswith("combined") else 0.0
        se = float(np.sqrt(np.sum(phi**2) + extra))
        out[name] = [round(float(np.exp(b + k * 1.96 * se)), 3) for k in (0, -1, 1)]
    return out


def kidney():
    d, _ = W.build()
    x = (d.egfr_cr - d.egfr_cys).to_numpy(float)
    r = V.ratio_from_precision(V.IQR_CR, V.IQR_CYS, V.IQR_AVERAGE)
    k = dict(held=("egfr_cr", "egfr_cys"), r=r, r_var=float(np.var(V.simulated_ratios("normal"))))
    full = d.dropna(subset=W.EXTRA)
    xf = (full.egfr_cr - full.egfr_cys).to_numpy(float)
    return {
        "age and sex": estimates(d, x, covariates=W.BASE, **k),
        "age and sex, weighted": estimates(d, x, covariates=W.BASE, w=d.w_cys, **k),
        "other determinants": estimates(full, xf, covariates=W.BASE + W.EXTRA, **k),
        "other determinants, weighted": estimates(full, xf, covariates=W.BASE + W.EXTRA, w=full.w_cys, **k),
        **{f"years {a} to {b}": estimates(d, x, covariates=W.BASE, period=(12 * a, 12 * b), **k)
           for a, b in ((0, 5), (5, 10), (10, 30))},
    }


def pressure_1999():
    bp = W.stack(("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"), ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3"])
    demo = W.stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"),
                   ["SEQN", "RIDAGEYR", "RIAGENDR", "WTMEC2YR", "WTMEC4YR"])
    mort = pd.concat([W.read_mort(f"NHANES_{y}_MORT_2019_PUBLIC.dat")
                      for y in ("1999_2000", "2001_2002", "2003_2004")], ignore_index=True)
    d = demo.merge(bp, on="SEQN").merge(mort, on="SEQN").apply(pd.to_numeric, errors="coerce")
    d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.RIDAGEYR >= 18) & (d.permth_exm > 0)]
    d = d[(d.BPXSY1 > 50) & (d.BPXSY2 > 50) & (d.BPXSY3 > 50)].reset_index(drop=True)
    four_year = d.WTMEC4YR.where(d.WTMEC4YR.notna(), d.WTMEC2YR / 2)
    d["w"] = np.where(d.SEQN <= 21004, four_year * 2 / 3, d.WTMEC2YR / 3)
    d["age"], d["female"], d["m1"], d["m2"] = d.RIDAGEYR, (d.RIAGENDR == 2) * 1.0, d.BPXSY1, d.BPXSY2
    return d


def pressure_nhanes3():
    exam = os.path.join(NHANES3, "exam.dat")
    weight = pd.read_fwf(exam, colspecs=[(0, 5), (58, 67)], names=["SEQN", "w"], dtype=str)
    weight = weight.apply(pd.to_numeric, errors="coerce")
    d = N3.load_exam(exam).merge(N3.load_mortality(os.path.join(NHANES3, "NHANES_III_MORT_2019_PUBLIC.dat")),
                                 on="SEQN").merge(weight, on="SEQN", how="left")
    d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)]
    d = d.dropna(subset=N3.BP_VARS + ["permth_exm"])
    d = d[d.permth_exm > 0].reset_index(drop=True)
    d["age"], d["female"], d["m1"], d["m2"] = d.HSAGEIR, (d.HSSEX == 2) * 1.0, d.PEP6G1, d.PEP6H1
    return d


def pressure(d, periods):
    d["age2"], d["time"], d["event"] = d.age**2, d.permth_exm.astype(float), d.mortstat.astype(int)
    x = (d.m2 - d.m1).to_numpy(float)
    k = dict(held=("m1", "m2"), covariates=["age", "age2", "female"])
    return {"unweighted": estimates(d, x, **k), "weighted": estimates(d, x, w=d.w, **k),
            **{f"years {a} to {b}": estimates(d, x, period=(12 * a, 12 * b), **k) for a, b in periods}}


def main():
    out = {"kidney function discordance": kidney(),
           "blood pressure, NHANES III": pressure(pressure_nhanes3(), ((0, 10), (10, 20), (20, 35))),
           "blood pressure, NHANES 1999-2004": pressure(pressure_1999(), ((0, 5), (5, 10), (10, 30)))}
    os.makedirs("results", exist_ok=True)
    with open("results/weights_and_follow_up.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
