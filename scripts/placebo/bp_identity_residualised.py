"""Cross-sectional error variances on raw and residualised readings, NHANES 1999-2004."""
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


def cox_score_residuals(t, X, ev, beta):
    order = np.argsort(-t, kind="mergesort")
    Xd, evd = (X[order], ev[order])
    w = np.exp(Xd @ beta)
    S0 = np.cumsum(w)
    xbar = np.cumsum(Xd * w[:, None], axis=0) / S0[:, None]
    m = evd == 1
    A = np.cumsum(np.where(m, 1.0 / S0, 0.0)[::-1])[::-1]
    B = np.cumsum(np.where(m[:, None], xbar / S0[:, None], 0.0)[::-1], axis=0)[::-1]
    U = evd[:, None] * (Xd - xbar) - w[:, None] * (Xd * A[:, None] - B)
    out = np.empty_like(U)
    out[order] = U
    return out


def rung(df, cols):
    t = df["time"].to_numpy(float)
    ev = df["event"].to_numpy(float)
    X = df[cols].to_numpy(float)
    mod = PHReg(t, X, status=ev)
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")
    b = np.asarray(res.params)
    V = np.asarray(res.cov_params())
    phi = (cox_score_residuals(t, X, ev, b) @ V.T)[:, 0]
    return (float(b[0]), phi, float(np.sqrt(V[0, 0])))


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


def resid_on(cols, y):
    Z = np.column_stack(cols + [np.ones(len(y))])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


COV = [b.age.to_numpy(float), b.age2.to_numpy(float), b.female.to_numpy(float)]
out = {"n": int(len(b)), "deaths": int(b.event.sum())}
for label, X in (
    ("raw", R),
    ("residualised_on_age_age2_sex", {k: resid_on(COV, R[k]) for k in (1, 2, 3)}),
):
    res = {}
    for j, k in ((1, 2), (1, 3), (2, 3)):
        C = np.cov(X[j], X[k], ddof=1)
        sj, sk = (float(C[0, 0] - C[0, 1]), float(C[1, 1] - C[0, 1]))
        res["{}{}".format(j, k)] = dict(
            s_j2=round(sj, 2),
            s_k2=round(sk, 2),
            both_nonnegative=bool(sj >= 0 and sk >= 0),
            r_identity=round(sj / sk, 3) if sk != 0 else None,
        )
    out[label] = res
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/bp_identity_residualised.json", "w"), indent=1)
