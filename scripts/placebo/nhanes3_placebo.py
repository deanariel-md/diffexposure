"""NHANES III replication of the blood pressure negative control.

    python scripts/placebo/nhanes3_placebo.py <dir containing the files below>

Files (public, no data use agreement):
  exam.dat   examination file, with exam.sas for the fixed-width layout
  NHANES_III_MORT_2019_PUBLIC.dat   public-use mortality linkage to 31 December 2019
(download_data.py fetches them.) Three seated systolic readings are taken in one sitting at the
examination centre (PEP6G1, PEP6H1, PEP6I1). Only that triplet is a within-sitting replicate set; the
household-interview readings are a different occasion and are not used.

The layout self-check refuses to run unless the parsed readings reproduce the stored
average on the records where it used the examination readings only.

Aggregate output only. Writes results/nhanes3_placebo.json."""

import sys, json, os
import numpy as np, pandas as pd

try:
    from lifelines import CoxPHFitter

    BACKEND = "lifelines"
except ImportError:
    from statsmodels.duration.hazard_regression import PHReg

    BACKEND = "statsmodels"
DIR = sys.argv[1] if len(sys.argv) > 1 else "."
MORT_WIDTHS = [
    (0, 14),
    (14, 15),
    (15, 16),
    (16, 19),
    (19, 20),
    (20, 21),
    (21, 22),
    (22, 26),
    (26, 34),
    (34, 42),
    (42, 45),
    (45, 48),
]
MORT_NAMES = [
    "SEQN",
    "eligstat",
    "mortstat",
    "ucod_leading",
    "diabetes",
    "hyperten",
    "dodqtr",
    "dodyear",
    "wgt_new",
    "sa_wgt_new",
    "permth_int",
    "permth_exm",
]
EXAM_COLS = {
    "SEQN": (0, 5),
    "HSSEX": (14, 15),
    "HSAGEIR": (15, 17),
    "PEP6G1": (1392, 1395),
    "PEP6H1": (1402, 1405),
    "PEP6I1": (1412, 1415),
    "PEPMNK1R": (1422, 1425),
    "PEPNOK1R": (1425, 1427),
}
BP_VARS = ["PEP6G1", "PEP6H1", "PEP6I1"]


def load_mortality(path):
    d = pd.read_fwf(path, colspecs=MORT_WIDTHS, names=MORT_NAMES, dtype=str)
    d["SEQN"] = pd.to_numeric(d.SEQN.str.strip(), errors="coerce")
    for c in ["mortstat", "permth_exm", "eligstat"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


def load_exam(path):
    d = pd.read_fwf(path, colspecs=list(EXAM_COLS.values()), names=list(EXAM_COLS), dtype=str)
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in BP_VARS + ["PEPMNK1R"]:
        d.loc[(d[c] < 50) | (d[c] > 300), c] = np.nan
    return d


def layout_selfcheck(d):
    problems = []
    sexes = sorted((int(v) for v in d.HSSEX.dropna().unique()))
    if sexes != [1, 2]:
        problems.append("HSSEX values %s, expected [1, 2]" % sexes)
    if not (d.HSAGEIR.min() >= 0 and d.HSAGEIR.max() <= 90):
        problems.append("HSAGEIR range %s-%s, expected 0-90" % (d.HSAGEIR.min(), d.HSAGEIR.max()))
    ad = d[d.HSAGEIR >= 18].dropna(subset=BP_VARS)
    m = ad[BP_VARS].mean()
    if not all((100 <= v <= 145 for v in m)):
        problems.append("reading means %s implausible for adult systolic BP" % m.round(1).tolist())
    mec = d[d.PEPNOK1R == 3].dropna(subset=BP_VARS + ["PEPMNK1R"])
    if len(mec) < 100:
        problems.append(
            "only %d records with PEPNOK1R == 3; cannot cross-check the average" % len(mec)
        )
    else:
        resid = (mec[BP_VARS].mean(axis=1) - mec.PEPMNK1R).abs()
        agree = float((resid <= 1.0).mean())
        if agree < 0.95:
            problems.append(
                "MEC triplet reproduces PEPMNK1R only %.1f%% of the time" % (100 * agree)
            )
    if problems:
        sys.exit(
            "LAYOUT SELF-CHECK FAILED - do not trust any output:\n  - " + "\n  - ".join(problems)
        )


def cox(df, dur, evt, cols):
    if BACKEND == "lifelines":
        f = CoxPHFitter().fit(df[cols + [dur, evt]], duration_col=dur, event_col=evt)
        s = f.summary.loc[cols[0]]
        return (
            float(s["exp(coef)"]),
            float(s["exp(coef) lower 95%"]),
            float(s["exp(coef) upper 95%"]),
            float(s["p"]),
        )
    m = PHReg(df[dur], df[cols], status=df[evt]).fit(disp=0)
    b, se = (m.params[0], m.bse[0])
    from scipy.stats import norm

    return (
        float(np.exp(b)),
        float(np.exp(b - 1.96 * se)),
        float(np.exp(b + 1.96 * se)),
        float(2 * (1 - norm.cdf(abs(b / se)))),
    )


def cubic(df, col):
    o = df.copy()
    names = []
    c = o[col] - o[col].mean()
    for i in (1, 2, 3):
        o["%s_p%d" % (col, i)] = c**i
        names.append("%s_p%d" % (col, i))
    return (o, names)


def main():
    ex = load_exam(os.path.join(DIR, "exam.dat"))
    layout_selfcheck(ex)
    mort = load_mortality(os.path.join(DIR, "NHANES_III_MORT_2019_PUBLIC.dat"))
    d = ex.merge(mort, on="SEQN", how="inner")
    d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)]
    d = d.dropna(subset=BP_VARS + ["permth_exm"])
    d = d[d.permth_exm > 0].reset_index(drop=True)
    if len(d) < 2000:
        sys.exit(
            "Only %d usable records. Check the column positions against your copy of the layout before trusting anything below."
            % len(d)
        )
    r1, r2, r3 = (d.PEP6G1.values, d.PEP6H1.values, d.PEP6I1.values)
    out = {
        "cohort": "NHANES III 1988-1994",
        "n": int(len(d)),
        "deaths": int(d.mortstat.sum()),
        "median_follow_up_years": float(np.median(d.permth_exm) / 12),
        "reading_means": [float(np.mean(x)) for x in (r1, r2, r3)],
        "reading_variances": [float(np.var(x, ddof=1)) for x in (r1, r2, r3)],
    }
    V12, V13, V23 = (float(np.var(a - b, ddof=1)) for a, b in ((r1, r2), (r1, r3), (r2, r3)))
    s1 = (V12 + V13 - V23) / 2
    s2 = (V12 + V23 - V13) / 2
    s3 = (V13 + V23 - V12) / 2
    out["difference_variances"] = {"12": V12, "13": V13, "23": V23}
    out["error_variances"] = {"s1_2": s1, "s2_2": s2, "s3_2": s3}
    out["r_hat"] = s1 / s2 if s2 > 0 else None
    ci = {
        "s1_2": float(np.var(r1, ddof=1) - np.cov(r1, r2)[0, 1]),
        "s2_2": float(np.var(r2, ddof=1) - np.cov(r1, r2)[0, 1]),
    }
    out["classical_identity_readings_1_2"] = ci
    SDD = float(np.std(r2 - r1, ddof=1))
    df = pd.DataFrame(
        {
            "D": (r2 - r1) / SDD,
            "age": d.HSAGEIR.values.astype(float),
            "age2": d.HSAGEIR.values.astype(float) ** 2,
            "male": (d.HSSEX.values == 1).astype(float),
            "r1": r1,
            "r2": r2,
            "rbar": (r1 + r2 + r3) / 3.0,
            "t": np.maximum(d.permth_exm.values / 12.0, 1e-06),
            "e": d.mortstat.values.astype(int),
        }
    )
    base = ["D", "age", "age2", "male"]
    res = {}
    for label, cols in [
        ("no adjustment", base),
        ("adjust reading 1", base + ["r1"]),
        ("adjust reading 2", base + ["r2"]),
        ("adjust mean of all three", base + ["rbar"]),
    ]:
        hr, lo, hi, p = cox(df, "t", "e", cols)
        res[label] = {"HR": round(hr, 4), "ci": [round(lo, 4), round(hi, 4)], "p": round(p, 6)}
    out["ladder"] = res
    res_c = {}
    for label, col in [
        ("adjust reading 1 (cubic)", "r1"),
        ("adjust reading 2 (cubic)", "r2"),
        ("adjust mean of three (cubic)", "rbar"),
    ]:
        dd, pc = cubic(df, col)
        hr, lo, hi, p = cox(dd, "t", "e", base + pc)
        res_c[label] = {"HR": round(hr, 4), "ci": [round(lo, 4), round(hi, 4)], "p": round(p, 6)}
    out["ladder_cubic"] = res_c
    b1 = np.log(res["adjust reading 1"]["HR"])
    b2 = np.log(res["adjust reading 2"]["HR"])
    out["observed_gap_logHR"] = float(b1 - b2)
    if out["r_hat"] and out["r_hat"] > 0:
        r = out["r_hat"]
        out["two_rung_HR"] = float(np.exp((b1 + r * b2) / (1 + r)))
    out["bracket"] = [
        min(res["adjust reading 1"]["HR"], res["adjust reading 2"]["HR"]),
        max(res["adjust reading 1"]["HR"], res["adjust reading 2"]["HR"]),
    ]
    out["flip_across_0.05"] = bool(
        (res["adjust reading 1"]["p"] < 0.05) != (res["adjust reading 2"]["p"] < 0.05)
    )
    out["flip_across_0.05_cubic"] = bool(
        (res_c["adjust reading 1 (cubic)"]["p"] < 0.05)
        != (res_c["adjust reading 2 (cubic)"]["p"] < 0.05)
    )
    rng = np.random.default_rng(20260826)
    B = int(os.environ.get("N3_BOOT", 400))
    n = len(df)
    b1s, b2s, ths = ([], [], [])
    for _ in range(B):
        idx = rng.integers(0, n, n)
        s_ = df.iloc[idx]
        try:
            h1, _, _, _ = cox(s_, "t", "e", base + ["r1"])
            h2, _, _, _ = cox(s_, "t", "e", base + ["r2"])
        except Exception:
            continue
        l1, l2 = (np.log(h1), np.log(h2))
        b1s.append(l1)
        b2s.append(l2)
        ths.append((l1 + out["r_hat"] * l2) / (1 + out["r_hat"]))
    b1s, b2s, ths = (np.asarray(x) for x in (b1s, b2s, ths))
    lo, hi = np.percentile(np.exp(ths), [2.5, 97.5])
    corr = float(np.corrcoef(b1s, b2s)[0, 1])
    se_joint = float(np.std(ths, ddof=1))
    se_indep = float(
        np.sqrt(
            (np.var(b1s, ddof=1) + out["r_hat"] ** 2 * np.var(b2s, ddof=1))
            / (1 + out["r_hat"]) ** 2
        )
    )
    out["bootstrap"] = {
        "B": int(len(ths)),
        "two_rung_ci": [float(lo), float(hi)],
        "corr_rungs": corr,
        "se_joint": se_joint,
        "se_if_independent": se_indep,
        "width_factor": se_joint / se_indep if se_indep else None,
    }
    R = np.c_[r1, r2, r3]
    Rc = R - R.mean(0)
    within = float(np.mean(np.var(Rc, axis=1, ddof=1)))
    total = float(np.var(Rc.ravel(), ddof=1))
    between = max(total - within, 1e-09)
    lam = between * within / (between * within + between * within + within * within)
    hr_bp, _, _, _ = cox(df, "t", "e", ["rbar", "age", "age2", "male"])
    b_bp = float(np.log(hr_bp))
    pred = b_bp * lam * SDD
    theta = float(np.log(out.get("two_rung_HR", np.exp((b1 + b2) / 2))))
    out["theory"] = {
        "within_var": within,
        "between_var": between,
        "icc": between / total,
        "lambda": float(lam),
        "b_per_mmHg": b_bp,
        "predicted_displacement": float(pred),
        "observed_disp_r1": float(b1 - theta),
        "observed_disp_r2": float(b2 - theta),
    }
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/nhanes3_placebo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
