"""Analytic standard errors for the combined estimate on both NHANES applications.

    python scripts/theory/two_rung_analytic_se.py <nhanes_dir>

The sandwich derived and checked in two_rung_variance.py is

    phi_theta,i = [phi_1,i + r phi_2,i]/(1+r) + (beta_2 - beta_1)/(1+r)^2 * rho_i
    SE(theta_hat) = sqrt( sum_i phi_theta,i^2 )

where phi_k,i is subject i's influence contribution to adjusted estimate k (Cox score residual times the inverse
information) and rho_i is subject i's influence on r_hat. This script applies it to the real data.

It compares each standard error with the bootstrap standard error (two_rung_bootstrap.py).

It also checks two things the bootstrap leaves assumed:
  * r = 1 for the blood pressure negative control is asserted from exchangeability; the three-reading
    difference structure gives r_hat from the data, on raw and on covariate-residualised readings.
  * the adjusted blood pressure models are fitted with raw cubic powers of systolic pressure (the cubic term is about
    1.7 million), with standardized powers, and with the reading entering linearly, so that any
    dependence of the answer on the scale of the adjustment shows.

The bootstrap SEs quoted in the output (BOOT_SE_EGFR, BOOT_SE_PLACEBO) are those printed by
two_rung_bootstrap.py at its default settings.

Aggregate output only. Writes results/two_rung_analytic_se.json."""

import json, os, sys
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg

D = sys.argv[1] if len(sys.argv) > 1 else "."
BOOT_SE_EGFR, BOOT_SE_PLACEBO = 0.0221, 0.0169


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


def cox_score_residuals(t, X, ev, beta):
    order = np.argsort(-t, kind="mergesort")
    Xd, evd = (X[order], ev[order])
    w = np.exp(Xd @ beta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(Xd * w[:, None], axis=0)
    xbar = S1 / S0[:, None]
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


def _resid(cols, y):
    Z = np.column_stack([np.asarray(c, float) for c in cols] + [np.ones(len(y))])
    y = np.asarray(y, float)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def ratio_and_influence(m1, m2):
    n = len(m1)
    c1 = np.asarray(m1, float) - np.mean(m1)
    c2 = np.asarray(m2, float) - np.mean(m2)
    a = float(c1 @ c1 - c1 @ c2) / (n - 1)
    b = float(c2 @ c2 - c1 @ c2) / (n - 1)
    r = a / b
    u = (c1 * c1 - c1 * c2 - a) / n
    v = (c2 * c2 - c1 * c2 - b) / n
    return (r, (u - r * v) / b, a, b)


def replicate_ratio(m1, m2, m3):
    n = len(m1)

    def dv(a, bb):
        d = a - bb
        return (float(d.var(ddof=1)), ((d - d.mean()) ** 2 - d.var(ddof=1)) / n)

    v12, p12 = dv(m1, m2)
    v13, p13 = dv(m1, m3)
    v23, p23 = dv(m2, m3)
    s1 = (v12 + v13 - v23) / 2
    s2 = (v12 - v13 + v23) / 2
    s3 = (-v12 + v13 + v23) / 2
    ps1 = (p12 + p13 - p23) / 2
    ps2 = (p12 - p13 + p23) / 2
    r = s1 / s2
    return (r, (ps1 - r * ps2) / s2, {1: s1, 2: s2, 3: s3})


def combine(b1, phi1, b2, phi2, r, rho):
    th = (b1 + r * b2) / (1 + r)
    w1, w2 = (1.0 / (1 + r), r / (1 + r))
    wr = (b2 - b1) / (1 + r) ** 2
    phi_r = w1 * phi1 + w2 * phi2
    phi = phi_r if rho is None else phi_r + wr * rho
    se = float(np.sqrt(np.sum(phi**2)))
    se_rungs = float(np.sqrt(np.sum(phi_r**2)))
    v1, v2 = (float(np.sum(phi1**2)), float(np.sum(phi2**2)))
    corr = float(np.sum(phi1 * phi2) / np.sqrt(v1 * v2))
    se_indep = float(np.sqrt(w1**2 * v1 + w2**2 * v2))
    return dict(
        theta=th,
        se=se,
        se_rungs_only=se_rungs,
        se_naive_indep=se_indep,
        corr_rungs=corr,
        var_share_from_r=float(1 - (se_rungs / se) ** 2) if rho is not None else 0.0,
        lo=th - 1.96 * se,
        hi=th + 1.96 * se,
        wr=wr,
    )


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
_Zg = [g.age, g.age2, g.female]
r_g, rho_g, s_cr2, s_cys2 = ratio_and_influence(_resid(_Zg, g.egfr_cr), _resid(_Zg, g.egfr_cys))
r_g_raw, _, s_cr2_raw, s_cys2_raw = ratio_and_influence(g.egfr_cr, g.egfr_cys)
b1, p1, mse1 = rung(g, ["expo", "age", "age2", "female", "egfr_cr"])
b2, p2, mse2 = rung(g, ["expo", "age", "age2", "female", "egfr_cys"])
res_g = combine(b1, p1, b2, p2, r_g, rho_g)
res_g_fixed = combine(b1, p1, b2, p2, r_g, None)
naive_b, naive_phi, naive_se = rung(g, ["expo", "age", "age2", "female"])
out["egfr"] = dict(
    n=int(len(g)),
    deaths=int(g.event.sum()),
    r_hat=round(r_g, 4),
    s_cr2=round(s_cr2, 1),
    s_cys2=round(s_cys2, 1),
    r_hat_raw_moments=round(r_g_raw, 4),
    s_cr2_raw=round(s_cr2_raw, 1),
    s_cys2_raw=round(s_cys2_raw, 1),
    naive_HR=round(float(np.exp(naive_b)), 3),
    naive_ci=[
        round(float(np.exp(naive_b - 1.96 * naive_se)), 3),
        round(float(np.exp(naive_b + 1.96 * naive_se)), 3),
    ],
    rung_adj_cr_ci=[
        round(float(np.exp(b1 - 1.96 * mse1)), 3),
        round(float(np.exp(b1 + 1.96 * mse1)), 3),
    ],
    rung_adj_cys_ci=[
        round(float(np.exp(b2 - 1.96 * mse2)), 3),
        round(float(np.exp(b2 + 1.96 * mse2)), 3),
    ],
    bracket=[
        round(float(min(np.exp(b1), np.exp(b2))), 3),
        round(float(max(np.exp(b1), np.exp(b2))), 3),
    ],
    spread_fold=round(float(max(np.exp(b1), np.exp(b2)) / min(np.exp(b1), np.exp(b2))), 3),
    se_r_hat=round(float(np.sqrt(np.sum(rho_g**2))), 4),
    rung_adj_cr_HR=round(float(np.exp(b1)), 3),
    rung_adj_cys_HR=round(float(np.exp(b2)), 3),
    theta_HR=round(float(np.exp(res_g["theta"])), 3),
    ci_HR=[round(float(np.exp(res_g["lo"])), 3), round(float(np.exp(res_g["hi"])), 3)],
    analytic_se=round(res_g["se"], 4),
    bootstrap_se=BOOT_SE_EGFR,
    ratio_analytic_boot=round(res_g["se"] / BOOT_SE_EGFR, 3),
    corr_rungs=round(res_g["corr_rungs"], 3),
    se_if_independent=round(res_g["se_naive_indep"], 4),
    var_share_from_r_pct=round(100 * res_g["var_share_from_r"], 1),
    se_with_r_known=round(res_g_fixed["se"], 4),
    excludes_null=bool(res_g["lo"] > 0 or res_g["hi"] < 0),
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
b["expo"] = ((b.BPXSY2 - b.BPXSY1) / (b.BPXSY2 - b.BPXSY1).std()).to_numpy(float)
for col, nm in ((b.BPXSY1, "M1"), (b.BPXSY2, "M2")):
    z = (col.astype(float) - col.mean()) / col.std()
    for k in (1, 2, 3):
        b["{}_raw{}".format(nm, k)] = col.astype(float) ** k
        b["{}_z{}".format(nm, k)] = z**k
r_x, rho_x, s1x, s2x = ratio_and_influence(b.BPXSY1, b.BPXSY2)
_Zb = [b.age, b.age2, b.female]
r_xr, _, s1xr, s2xr = ratio_and_influence(_resid(_Zb, b.BPXSY1), _resid(_Zb, b.BPXSY2))
r_b, rho_b, s2r = replicate_ratio(
    b.BPXSY1.to_numpy(float), b.BPXSY2.to_numpy(float), b.BPXSY3.to_numpy(float)
)
# the same three-reading ratio on readings residualised on age, age^2 and sex
_Rz = [_resid(_Zb, b[c]) for c in ("BPXSY1", "BPXSY2", "BPXSY3")]
r_bz, rho_bz, s2rz = replicate_ratio(*_Rz)
# the negative control is run three ways: raw cubic powers, standardized cubic powers, and the adjusted
# reading entering linearly; the conclusion should not depend on which
for tag, suffix in (
    ("raw cubic powers", "raw"),
    ("standardized cubic powers", "z"),
    ("the adjusted reading entering linearly", "lin"),
):
    pw = (1,) if suffix == "lin" else (1, 2, 3)
    sx = "raw" if suffix == "lin" else suffix
    c1 = ["expo", "age", "age2", "female"] + ["M1_{}{}".format(sx, k) for k in pw]
    c2 = ["expo", "age", "age2", "female"] + ["M2_{}{}".format(sx, k) for k in pw]
    bb1, pp1, m1 = rung(b, c1)
    bb2, pp2, m2 = rung(b, c2)
    res_b1 = combine(bb1, pp1, bb2, pp2, 1.0, None)
    res_bz = combine(bb1, pp1, bb2, pp2, r_bz, rho_bz)
    res_b = combine(bb1, pp1, bb2, pp2, r_b, rho_b)
    out["bp_placebo_" + suffix] = dict(
        n=int(len(b)),
        deaths=int(b.event.sum()),
        theta_HR_r_assumed_1=round(float(np.exp(res_b1["theta"])), 3),
        ci_HR_r_assumed_1=[
            round(float(np.exp(res_b1["lo"])), 3),
            round(float(np.exp(res_b1["hi"])), 3),
        ],
        s2_by_reading={str(k): round(v, 2) for k, v in s2r.items()},
        cross_sectional_s2_reading2=round(s2x, 2),
        cross_sectional_resid_s1=round(s1xr, 2),
        cross_sectional_resid_s2=round(s2xr, 2),
        cross_sectional_resid_r=round(r_xr, 3),
        rung_adj_r1_HR=round(float(np.exp(bb1)), 3),
        rung_adj_r2_HR=round(float(np.exp(bb2)), 3),
        rung_adj_r1_ci=[
            round(float(np.exp(bb1 - 1.96 * m1)), 3),
            round(float(np.exp(bb1 + 1.96 * m1)), 3),
        ],
        rung_adj_r2_ci=[
            round(float(np.exp(bb2 - 1.96 * m2)), 3),
            round(float(np.exp(bb2 + 1.96 * m2)), 3),
        ],
        theta_HR=round(float(np.exp(res_b["theta"])), 3),
        ci_HR=[round(float(np.exp(res_b["lo"])), 3), round(float(np.exp(res_b["hi"])), 3)],
        analytic_se=round(res_b["se"], 4),
        corr_rungs=round(res_b["corr_rungs"], 3),
        se_if_independent=round(res_b["se_naive_indep"], 4),
        r_hat_replicate=round(r_b, 3),
        r_hat_replicate_resid=round(r_bz, 3),
        s2_by_reading_resid={str(k): round(v, 2) for k, v in s2rz.items()},
        theta_HR_resid_replicate=round(float(np.exp(res_bz["theta"])), 3),
        ci_HR_resid_replicate=[
            round(float(np.exp(res_bz["lo"])), 3),
            round(float(np.exp(res_bz["hi"])), 3),
        ],
        gap_logHR=round(float(bb1 - bb2), 4),
        gap_se=round(float(np.sqrt(np.sum((pp1 - pp2) ** 2))), 4),
        gap_z=round(float((bb1 - bb2) / np.sqrt(np.sum((pp1 - pp2) ** 2))), 2),
        var_share_from_r_pct=round(100 * res_b["var_share_from_r"], 1),
        excludes_null=bool(res_b["lo"] > 0 or res_b["hi"] < 0),
    )
out["bp_placebo_raw"]["bootstrap_se"] = BOOT_SE_PLACEBO
out["bp_placebo_raw"]["ratio_analytic_boot"] = round(
    out["bp_placebo_raw"]["analytic_se"] / BOOT_SE_PLACEBO, 3
)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/two_rung_analytic_se.json", "w"), indent=1)
