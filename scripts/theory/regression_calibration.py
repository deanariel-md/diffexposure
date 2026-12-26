"""The combined estimate against regression calibration on simulated and real data."""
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


def egfr_cr(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    return (
        142
        * np.minimum(scr / k, 1) ** a
        * np.maximum(scr / k, 1) ** (-1.2)
        * 0.9938**age
        * np.where(female, 1.012, 1.0)
    )


def egfr_cys(scys, age, female):
    return (
        133
        * np.minimum(scys / 0.8, 1) ** (-0.499)
        * np.maximum(scys / 0.8, 1) ** (-1.328)
        * 0.996**age
        * np.where(female, 0.932, 1.0)
    )


def coef(df, X):
    mod = PHReg(
        df["time"].to_numpy(float), np.asarray(X, float), status=df["event"].to_numpy(float)
    )
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")
    return (float(res.params[0]), float(np.sqrt(np.asarray(res.cov_params())[0, 0])))


def blup(m1, m2, tau2, s1_2, s2_2):
    mu = 0.5 * (m1.mean() + m2.mean())
    w = np.array([1 / s1_2, 1 / s2_2, 1 / tau2])
    return (m1 * w[0] + m2 * w[1] + mu * w[2]) / w.sum()


out = {}
demo = stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR"])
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
cys = read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST"])
cr_parts = []
for f, var, calib in (
    ("LAB18.xpt", "LBXSCR", True),
    ("L40_B.xpt", "LBDSCR", False),
    ("L40_C.xpt", "LBXSCR", False),
):
    dd = read_xpt(f, ["SEQN", var])
    if var not in dd.columns:
        var = "LBDSCR" if var == "LBXSCR" else "LBXSCR"
        dd = read_xpt(f, ["SEQN", var])
    dd = dd.rename(columns={var: "SCR"})
    if calib:
        dd["SCR"] = 1.013 * dd["SCR"] + 0.147
    cr_parts.append(dd)
cr = pd.concat(cr_parts, ignore_index=True)
g = (
    demo.merge(cr, on="SEQN", how="inner")
    .merge(cys, on="SEQN", how="inner")
    .merge(mort, on="SEQN", how="inner")
)
g = g[(g.eligstat == 1) & g.mortstat.notna() & g.permth_exm.notna()]
g = g.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
g = g[(g.RIDAGEYR >= 18) & (g.SCR > 0.1) & (g.SSCYST > 0.1)]
fem = (g.RIAGENDR == 2).to_numpy()
ag = g.RIDAGEYR.to_numpy(float)
g["egfr_cr"] = egfr_cr(g.SCR.to_numpy(float), ag, fem)
g["egfr_cys"] = egfr_cys(g.SSCYST.to_numpy(float), ag, fem)
g["age"] = ag
g["age2"] = ag**2
g["female"] = fem.astype(float)
g["time"] = g.permth_exm.astype(float)
g["event"] = g.mortstat.astype(int)
g = g[g.time > 0].reset_index(drop=True)
disc = g.egfr_cys - g.egfr_cr
g["expo"] = (-(disc - disc.mean()) / disc.std()).to_numpy(float)
COV = [g.age.to_numpy(float), g.age2.to_numpy(float), g.female.to_numpy(float)]
M1 = g.egfr_cr.to_numpy(float)
M2 = g.egfr_cys.to_numpy(float)
E = g.expo.to_numpy(float)


def _resid(cols, y):
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


_M1r, _M2r = (_resid(COV, M1), _resid(COV, M2))
cov12 = float(np.cov(_M1r, _M2r, ddof=1)[0, 1])
tau2 = cov12
s1_2 = float(_M1r.var(ddof=1)) - tau2
s2_2 = float(_M2r.var(ddof=1)) - tau2
r_hat = s1_2 / s2_2
b_cr, se_cr = coef(g, np.column_stack([E] + COV + [M1]))
b_cys, se_cys = coef(g, np.column_stack([E] + COV + [M2]))
th_two = (b_cr + r_hat * b_cys) / (1 + r_hat)
Lh = blup(M1, M2, tau2, s1_2, s2_2)
b_rc, se_rc = coef(g, np.column_stack([E] + COV + [Lh]))
out["egfr"] = dict(
    n=int(len(g)),
    deaths=int(g.event.sum()),
    tau2=round(tau2, 1),
    s_cr2=round(s1_2, 1),
    s_cys2=round(s2_2, 1),
    r_hat=round(r_hat, 3),
    adj_cr_HR=round(float(np.exp(b_cr)), 3),
    adj_cys_HR=round(float(np.exp(b_cys)), 3),
    two_rung_HR=round(float(np.exp(th_two)), 3),
    calibrated_HR=round(float(np.exp(b_rc)), 3),
    agreement_pct=round(100 * float((b_rc - th_two) / th_two), 2),
)
sweep = []
for mult in (0.25, 0.5, 1.0, 2.0, 4.0, 10.0):
    t2 = tau2 * mult
    lh = blup(M1, M2, t2, s1_2, s2_2)
    bb, _ = coef(g, np.column_stack([E] + COV + [lh]))
    sweep.append(
        dict(
            tau2=round(t2, 1),
            multiple=mult,
            calibrated_HR=round(float(np.exp(bb)), 3),
            two_rung_HR=round(float(np.exp(th_two)), 3),
        )
    )
out["egfr_tau_sweep"] = sweep
lo, hi = sorted([np.exp(b_cr), np.exp(b_cys)])
out["egfr"]["bracket"] = [round(float(lo), 3), round(float(hi), 3)]
bp = stack(("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"), ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3"])
b = demo.merge(bp, on="SEQN", how="inner").merge(mort, on="SEQN", how="inner")
b = b[(b.eligstat == 1) & b.mortstat.notna() & b.permth_exm.notna()]
b = b.dropna(subset=["BPXSY1", "BPXSY2", "BPXSY3", "RIDAGEYR", "RIAGENDR"])
b = b[(b.RIDAGEYR >= 18) & (b.BPXSY1 > 50) & (b.BPXSY2 > 50) & (b.BPXSY3 > 50)]
b["age"] = b.RIDAGEYR.astype(float)
b["age2"] = b.age**2
b["female"] = (b.RIAGENDR == 2).astype(float)
b["time"] = b.permth_exm.astype(float)
b["event"] = b.mortstat.astype(int)
b = b[b.time > 0].reset_index(drop=True)
R = {k: b["BPXSY{}".format(k)].to_numpy(float) for k in (1, 2, 3)}
CB = [b.age.to_numpy(float), b.age2.to_numpy(float), b.female.to_numpy(float)]
v12 = float((R[1] - R[2]).var(ddof=1))
v13 = float((R[1] - R[3]).var(ddof=1))
v23 = float((R[2] - R[3]).var(ddof=1))
q1 = (v12 + v13 - v23) / 2
q2 = (v12 - v13 + v23) / 2
q3 = (-v12 + v13 + v23) / 2
mean3 = np.mean([R[1], R[2], R[3]], axis=0)
tau2b = float(mean3.var(ddof=1)) - np.mean([q1, q2, q3]) / 3
dd = R[2] - R[1]
Eb = (dd - dd.mean()) / dd.std()
bb1, _ = coef(b, np.column_stack([Eb] + CB + [R[1]]))
bb2, _ = coef(b, np.column_stack([Eb] + CB + [R[2]]))
th_b = (bb1 + q1 / q2 * bb2) / (1 + q1 / q2)
Lb = blup(R[1], R[2], tau2b, q1, q2)
brc, sercb = coef(b, np.column_stack([Eb] + CB + [Lb]))
out["bp_placebo"] = dict(
    n=int(len(b)),
    deaths=int(b.event.sum()),
    tau2=round(float(tau2b), 1),
    s1_2=round(q1, 2),
    s2_2=round(q2, 2),
    s3_2=round(q3, 2),
    r_hat=round(q1 / q2, 3),
    adj_r1_HR=round(float(np.exp(bb1)), 3),
    adj_r2_HR=round(float(np.exp(bb2)), 3),
    two_rung_HR=round(float(np.exp(th_b)), 3),
    calibrated_HR=round(float(np.exp(brc)), 3),
    calibrated_ci=[
        round(float(np.exp(brc - 1.96 * sercb)), 3),
        round(float(np.exp(brc + 1.96 * sercb)), 3),
    ],
    diff_logHR=round(float(brc - th_b), 4),
)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/regression_calibration.json", "w"), indent=1)
