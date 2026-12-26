"""The blood pressure negative control in NHANES 1999-2004, by the reading adjusted for."""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg

D = sys.argv[1] if len(sys.argv) > 1 else "."


def P(f):
    return os.path.join(D, f)


MORT_COLS = [
    ("publicid", 0, 14),
    ("eligstat", 14, 15),
    ("mortstat", 15, 16),
    ("ucod_leading", 16, 19),
    ("diabetes", 19, 20),
    ("hyperten", 20, 21),
    ("dodqtr", 21, 22),
    ("dodyear", 22, 26),
    ("wgt_new", 26, 34),
    ("sa_wgt_new", 34, 42),
    ("permth_int", 42, 45),
    ("permth_exm", 45, 48),
]


def read_xpt(f, cols=None):
    try:
        d = pd.read_sas(P(f), format="xport")
    except Exception:
        import pyreadstat

        d, _ = pyreadstat.read_xport(P(f))
    d.columns = [str(c).upper() for c in d.columns]
    return d[[c for c in cols if c in d.columns]] if cols else d


def stack(files, cols):
    return pd.concat([read_xpt(f, cols) for f in files], ignore_index=True)


def read_mort(f):
    d = pd.read_fwf(
        P(f), colspecs=[(a, b) for _, a, b in MORT_COLS], names=[n for n, _, _ in MORT_COLS]
    )
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


bp = stack(
    ("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"),
    ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXSY4"],
)
demo = stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1"])
mort = pd.concat(
    [
        read_mort(f)
        for f in (
            "NHANES_1999_2000_MORT_2019_PUBLIC.dat",
            "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
            "NHANES_2003_2004_MORT_2019_PUBLIC.dat",
        )
    ],
    ignore_index=True,
)
d = demo.merge(bp, on="SEQN", how="inner").merge(mort, on="SEQN", how="inner")
d = d[(d.eligstat == 1) & d.mortstat.notna() & d.permth_exm.notna()]
d = d.dropna(subset=["BPXSY1", "BPXSY2", "BPXSY3", "RIDAGEYR", "RIAGENDR"])
d = d[(d.RIDAGEYR >= 18) & (d.BPXSY1 > 50) & (d.BPXSY2 > 50) & (d.BPXSY3 > 50)]
d["age"] = d.RIDAGEYR.astype(float)
d["age2"] = d.age**2
d["female"] = (d.RIAGENDR == 2).astype(float)
d["time"] = d.permth_exm.astype(float)
d["event"] = d.mortstat.astype(int)
d = d[d.time > 0].reset_index(drop=True)
out = {
    "n": int(len(d)),
    "deaths": int(d.event.sum()),
    "median_follow_up_years": round(float(d.time.median() / 12), 2),
}
R = d[["BPXSY1", "BPXSY2", "BPXSY3"]].to_numpy(float)
Rc = R - R.mean(0)
person = Rc.mean(1)
within_var = float(np.mean(np.var(Rc, axis=1, ddof=1)))
total_var = float(np.var(Rc.ravel(), ddof=1))
between_var = max(total_var - within_var, 1e-09)
icc = between_var / total_var
v1, v2 = (float(np.var(Rc[:, 0], ddof=1)), float(np.var(Rc[:, 1], ddof=1)))
out["variance"] = dict(
    within_var=round(within_var, 3),
    between_var=round(between_var, 3),
    icc=round(float(icc), 4),
    r_empirical=round(v1 / v2, 4),
)
d["M1"], d["M2"], d["M3"] = (R[:, 0], R[:, 1], R[:, 2])
d["Mbar"] = R.mean(1)
SDD = float((d.M2 - d.M1).std())
d["expo"] = ((d.M2 - d.M1) / SDD).to_numpy(float)


def hr(df, cols):
    mod = PHReg(df["time"].to_numpy(), df[cols].to_numpy(float), status=df["event"].to_numpy())
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    return (float(m.params[0]), float(m.bse[0]))


def spl(df, col, k=3):
    o = df.copy()
    for i in range(1, k + 1):
        o[f"{col}_p{i}"] = o[col] ** i
    return (o, [f"{col}_p{i}" for i in range(1, k + 1)])


BASE = ["age", "age2", "female"]
lad = {}
for label, col, key in (
    ("no adjustment", None, "naive"),
    ("+ reading 1  (cubic)", "M1", "adj_M1"),
    ("+ reading 2  (cubic)", "M2", "adj_M2"),
    ("+ mean of all three (cubic)", "Mbar", "adj_mean"),
):
    if col is None:
        b, se = hr(d, ["expo"] + BASE)
    else:
        dd, pc = spl(d, col)
        b, se = hr(dd, ["expo"] + BASE + pc)
    lo, hi = (np.exp(b - 1.96 * se), np.exp(b + 1.96 * se))
    lad[key] = dict(
        HR=round(float(np.exp(b)), 3),
        ci=[round(float(lo), 3), round(float(hi), 3)],
        logHR=round(b, 4),
        se=round(se, 4),
    )
out["ladder"] = lad
b1, b2 = (lad["adj_M1"]["logHR"], lad["adj_M2"]["logHR"])
th = (b1 + 1.0 * b2) / 2.0
out["theta_hat"] = dict(logHR=round(float(th), 4), HR=round(float(np.exp(th)), 3))
lam = (
    between_var
    * within_var
    / (between_var * within_var + between_var * within_var + within_var * within_var)
)
dd, pc = spl(d, "Mbar")
b_bp, se_bp = hr(dd.assign(_x=dd.Mbar), ["Mbar"] + BASE)
pred_disp = b_bp * lam * SDD
obs_disp1 = b1 - th
obs_disp2 = b2 - th
out["theory"] = dict(
    lam=round(float(lam), 4),
    b_per_mmHg=round(float(b_bp), 5),
    predicted_displacement=round(float(pred_disp), 4),
    observed_disp_M1=round(float(obs_disp1), 4),
    observed_disp_M2=round(float(obs_disp2), 4),
)
rob = {}
alt = [("readings 3 vs 2", "M3", "M2"), ("readings 3 vs 1", "M3", "M1")]
for label, hi_c, lo_c in alt:
    dz = d.copy()
    s_ = float((dz[hi_c] - dz[lo_c]).std())
    dz["expo"] = ((dz[hi_c] - dz[lo_c]) / s_).to_numpy(float)
    da, pa = spl(dz, lo_c)
    ba, _ = hr(da, ["expo"] + BASE + pa)
    db, pb = spl(dz, hi_c)
    bb, _ = hr(db, ["expo"] + BASE + pb)
    rob[label] = dict(
        adj_lower=round(float(np.exp(ba)), 3),
        adj_upper=round(float(np.exp(bb)), 3),
        theta=round(float(np.exp((ba + bb) / 2)), 3),
    )
sub = d[d.age >= 60]
dd1, p1 = spl(sub, "M1")
dd2, p2 = spl(sub, "M2")
ba, _ = hr(dd1, ["expo"] + BASE + p1)
bb, _ = hr(dd2, ["expo"] + BASE + p2)
rob["age60plus"] = dict(
    adj_M1=round(float(np.exp(ba)), 3),
    adj_M2=round(float(np.exp(bb)), 3),
    theta=round(float(np.exp((ba + bb) / 2)), 3),
    n=int(len(sub)),
)
out["robustness"] = rob
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/bp_placebo_ladder.json", "w"), indent=1)
