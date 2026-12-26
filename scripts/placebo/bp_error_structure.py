"""Error variances and covariances of the three blood pressure readings, NHANES 1999-2004."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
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
out = {"n": int(len(b)), "deaths": int(b.event.sum())}
out["means"] = {str(k): round(float(R[k].mean()), 2) for k in (1, 2, 3)}
out["variances"] = {str(k): round(float(R[k].var(ddof=1)), 1) for k in (1, 2, 3)}
d12 = float(R[1].mean() - R[2].mean())
d23 = float(R[2].mean() - R[3].mean())
out["mean_drop_1_2"], out["mean_drop_2_3"] = (round(d12, 2), round(d23, 2))
pairs = {}
for j, k in ((1, 2), (1, 3), (2, 3)):
    cv = float(np.cov(R[j], R[k], ddof=1)[0, 1])
    vj, vk = (float(R[j].var(ddof=1)), float(R[k].var(ddof=1)))
    sj, sk = (vj - cv, vk - cv)
    ok = sj > 0 and sk > 0
    pairs["{}{}".format(j, k)] = dict(
        var_j=round(vj, 1),
        var_k=round(vk, 1),
        cov=round(cv, 1),
        s_j2=round(sj, 2),
        s_k2=round(sk, 2),
        classical_valid=bool(ok),
        r_implied=round(sj / sk, 3) if ok else None,
    )
out["pairs"] = pairs
for j, k in ((1, 2), (1, 3), (2, 3)):
    dd = R[j] - R[k]
out["diff_variances"] = {
    "{}{}".format(j, k): round(float((R[j] - R[k]).var(ddof=1)), 2)
    for j, k in ((1, 2), (1, 3), (2, 3))
}
grand = np.column_stack([R[1], R[2], R[3]])
pm = grand.mean(axis=1)
within = ((grand - pm[:, None]) ** 2).sum() / (len(b) * 2)
between = float(pm.var(ddof=1)) - within / 3
out["within_var"] = round(float(within), 2)
out["between_var"] = round(float(between), 1)
out["icc"] = round(float(between / (between + within)), 4)
resid = grand - pm[:, None]
out["resid_sd_by_position"] = {
    str(k): round(float(resid[:, i].std(ddof=1)), 3) for i, k in enumerate((1, 2, 3))
}
ladders = {}
for j, k in ((1, 2), (1, 3), (2, 3), (2, 1), (3, 1), (3, 2)):
    tag = "{},{}".format(j, k)
    dd = R[k] - R[j]
    b["expo"] = (dd - dd.mean()) / dd.std()
    for nm, arr in (("J", R[j]), ("K", R[k])):
        z = (arr - arr.mean()) / arr.std()
        for p in (1, 2, 3):
            b["{}_z{}".format(nm, p)] = z**p
    cj = ["expo", "age", "age2", "female"] + ["J_z{}".format(p) for p in (1, 2, 3)]
    ck = ["expo", "age", "age2", "female"] + ["K_z{}".format(p) for p in (1, 2, 3)]
    bj, phij, sej = rung(b, cj)
    bk, phik, sek = rung(b, ck)
    th = 0.5 * (bj + bk)
    phi = 0.5 * (phij + phik)
    se = float(np.sqrt(np.sum(phi**2)))
    swing = abs(bj - bk)
    ladders[tag] = dict(
        adj_j_HR=round(float(np.exp(bj)), 3),
        adj_j_ci=[
            round(float(np.exp(bj - 1.96 * sej)), 3),
            round(float(np.exp(bj + 1.96 * sej)), 3),
        ],
        adj_j_p=round(float(2 * norm.sf(abs(bj / sej))), 4),
        adj_k_HR=round(float(np.exp(bk)), 3),
        adj_k_ci=[
            round(float(np.exp(bk - 1.96 * sek)), 3),
            round(float(np.exp(bk + 1.96 * sek)), 3),
        ],
        adj_k_p=round(float(2 * norm.sf(abs(bk / sek))), 4),
        theta_HR=round(float(np.exp(th)), 3),
        theta_ci=[round(float(np.exp(th - 1.96 * se)), 3), round(float(np.exp(th + 1.96 * se)), 3)],
        swing_logHR=round(float(swing), 4),
        flips_significance=bool(
            (2 * norm.sf(abs(bj / sej)) < 0.05) != (2 * norm.sf(abs(bk / sek)) < 0.05)
        ),
    )
out["ladders"] = ladders
flips = [t for t, v in ladders.items() if v["flips_significance"]]
clean = [p for p in ("12", "13", "23") if pairs[p]["classical_valid"]]
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/bp_error_structure.json", "w"), indent=1)
