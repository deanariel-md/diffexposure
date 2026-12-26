r"""Gap between the two adjusted estimates, error-model checks and clustered intervals.

    python scripts/placebo/gap_and_error_models.py data/NHANES data/NHANES3

1. Gap between the two adjusted log hazard ratios with its own interval (the two adjusted estimates share every
   participant, so the interval uses the difference of the influence contributions).
2. Equality of the three between-reading covariances, the condition behind the replicate ratio,
   in both surveys.
3. Weight ratio under three error models, all on moments residualised on the covariates:
   replicate differences (a shared latent value); proportional settling (M_j = c_j L + e_j), where
   the weight is (c2/c1)(s1^2/s2^2), not s1^2/s2^2; and drift between readings with equal error
   variances, where the weight depends on when the latent value that drives the outcome is taken
   (reading 1, midway, reading 2 or later). Combined estimate at each. Derivation and numerical
   check of both formulas: error_model_weights.py.
4. Intervals clustered on the sampling units for every adjusted estimate, gap and combined estimate.
5. eGFR: interval for the change from the creatinine-adjusted estimate to the combined estimate,
   and the set of estimates with each eGFR entered as a restricted cubic spline.
Aggregate output only. Writes results/gap_and_error_models.json."""

from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "lib"), os.path.join(_HERE, "..", "placebo")]
import two_rung_lib as L
import nhanes3_placebo as n3

ND, N3D = sys.argv[1], sys.argv[2]
L.D = ND


def cl_se(phi, g):
    """Cluster-robust SE from influence contributions, G/(G-1) correction."""
    s = pd.Series(phi).groupby(np.asarray(g)).sum().to_numpy()
    return float(np.sqrt(len(s) / (len(s) - 1) * np.sum((s - s.mean()) ** 2)))


def hr(b, se):
    return dict(
        HR=float(np.exp(b)),
        ci=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
        P=L.wald_p(b, se),
    )


def both(b, phi, g):
    return dict(robust=hr(b, float(np.sqrt(np.sum(phi**2)))), clustered=hr(b, cl_se(phi, g)))


def two(b1, p1, b2, p2, r, rho, g):
    th = (b1 + r * b2) / (1 + r)
    phi = (p1 + r * p2) / (1 + r)
    if rho is not None:
        phi = phi + (b2 - b1) / (1 + r) ** 2 * rho
    return dict(r=float(r), **both(th, phi, g))


def change(b1, p1, b2, p2, r, rho, g):
    """Percentage change in the log estimate when the combined estimate replaces the one adjusted for measurement 1."""
    th = (b1 + r * b2) / (1 + r)
    pt = (p1 + r * p2) / (1 + r) + (b2 - b1) / (1 + r) ** 2 * rho
    ps = -pt / b1 + th / b1**2 * p1
    sh, se, sec = 1 - th / b1, float(np.sqrt(np.sum(ps**2))), cl_se(ps, g)
    # the same change on the additive log scale (the estimate adjusted for measurement 1 minus the combined estimate), with its
    # interval; reported beside the share because a share of a small log estimate is unstable
    pl = p1 - pt
    sl = float(np.sqrt(np.sum(pl**2)))
    return dict(
        pct=100 * sh,
        ci=[100 * (sh - 1.96 * se), 100 * (sh + 1.96 * se)],
        ci_clustered=[100 * (sh - 1.96 * sec), 100 * (sh + 1.96 * sec)],
        log_shift=float(b1 - th),
        log_shift_ci=[float(b1 - th - 1.96 * sl), float(b1 - th + 1.96 * sl)],
    )


def cov_tests(R):
    """Pairwise covariances and z tests of their equality under a shared latent value with
    independent errors: Var(cov_jk - cov_jl) = Var(M_j) Var(M_k - M_l) / n."""
    n = len(R)
    C = np.cov(R.T)
    V = lambda a, b: float(np.var(R[:, a] - R[:, b], ddof=1))
    z = {
        "12_vs_23": (C[0, 1] - C[1, 2]) / np.sqrt(C[1, 1] * V(0, 2) / n),
        "12_vs_13": (C[0, 1] - C[0, 2]) / np.sqrt(C[0, 0] * V(1, 2) / n),
        "13_vs_23": (C[0, 2] - C[1, 2]) / np.sqrt(C[2, 2] * V(0, 1) / n),
    }
    c12, c13, c23 = C[0, 1], C[0, 2], C[1, 2]
    s1p, s2p = C[0, 0] - c12 * c13 / c23, C[1, 1] - c12 * c23 / c13
    s2 = (V(0, 1) + V(1, 2) - V(0, 2)) / 2
    st12 = V(0, 1) - 2 * s2
    # Weight that cancels the induced association (error_model_weights.py):
    # r = g2/g1, the ratio of the weights of M2 and M1 in the best linear predictor of the latent
    # value that drives the outcome. Proportional model M_j = c_j L + e_j: r = (c2/c1)(s1^2/s2^2).
    # Drift model, latent taken a fraction f of the way from reading 1 to reading 2:
    # r = (s^2 + f*step12)/(s^2 + (1-f)*step12); f = 0 at reading 1, 1 at or after reading 2.
    drift_r = lambda f: float((s2 + f * st12) / (s2 + (1 - f) * st12))
    return dict(
        variances=[float(C[i, i]) for i in range(3)],
        cov12=float(c12),
        cov13=float(c13),
        cov23=float(c23),
        z={k: float(v) for k, v in z.items()},
        proportional=dict(
            s1_sq=float(s1p),
            s2_sq=float(s2p),
            error_variance_ratio=float(s1p / s2p),
            scale_2_over_1=float(c23 / c13),
            r=float((c23 / c13) * s1p / s2p),
        ),
        drift=dict(
            common_error_variance=float(s2),
            step12=float(st12),
            step23=float(V(1, 2) - 2 * s2),
            r_latent_at_reading1=drift_r(0.0),
            r_latent_midway=drift_r(0.5),
            r_latent_at_or_after_reading2=drift_r(1.0),
        ),
    )


def bp_block(d, cov, g, powers):
    """d has time, event, expo, m1, m2, m3 and covariates cov."""
    for nm in ("m1", "m2"):
        z = (d[nm] - d[nm].mean()) / d[nm].std()
        for k in (1, 2, 3):
            d[f"{nm}_{k}"] = z**k
    R = d[["m1", "m2", "m3"]].to_numpy(float)
    Rz = np.column_stack([L._resid([d[c] for c in cov], R[:, j]) for j in range(3)])
    out = dict(
        n=int(len(d)),
        deaths=int(d.event.sum()),
        clusters=int(len(np.unique(g))),
        moments_raw=cov_tests(R),
        moments_given_covariates=cov_tests(Rz),
    )
    r_rep, rho_rep, s = L.replicate_ratio(
        d.m1.to_numpy(float), d.m2.to_numpy(float), d.m3.to_numpy(float)
    )
    r_rz, _, _ = L.replicate_ratio(Rz[:, 0], Rz[:, 1], Rz[:, 2])
    out["r_replicate"] = float(r_rep)
    out["r_replicate_given_covariates"] = float(r_rz)
    b0, p0, _ = L.rung(d, ["expo"] + cov)
    out["none"] = both(b0, p0, g)
    for label, ks in powers.items():
        b1, p1, _ = L.rung(d, ["expo"] + cov + [f"m1_{k}" for k in ks])
        b2, p2, _ = L.rung(d, ["expo"] + cov + [f"m2_{k}" for k in ks])
        out[label] = dict(
            adj1=both(b1, p1, g),
            adj2=both(b2, p2, g),
            gap=dict(log=float(b1 - b2), ratio_of_HRs=both(b1 - b2, p1 - p2, g)),
            two_rung_replicate=two(b1, p1, b2, p2, r_rep, rho_rep, g),
            two_rung_equal=two(b1, p1, b2, p2, 1.0, None, g),
            change=change(b1, p1, b2, p2, r_rep, rho_rep, g),
            two_rung_proportional=two(
                b1, p1, b2, p2, out["moments_given_covariates"]["proportional"]["r"], None, g
            ),
            two_rung_drift_reading1=two(
                b1,
                p1,
                b2,
                p2,
                out["moments_given_covariates"]["drift"]["r_latent_at_reading1"],
                None,
                g,
            ),
            two_rung_drift_reading2=two(
                b1,
                p1,
                b2,
                p2,
                out["moments_given_covariates"]["drift"]["r_latent_at_or_after_reading2"],
                None,
                g,
            ),
        )
    return out


out = {}
# NHANES III
ex = n3.load_exam(os.path.join(N3D, "exam.dat"))
ds = pd.read_fwf(
    os.path.join(N3D, "exam.dat"),
    colspecs=[(0, 5), (40, 41), (41, 43)],
    names=["SEQN", "psu", "stra"],
    dtype=str,
).apply(pd.to_numeric, errors="coerce")
mo = n3.load_mortality(os.path.join(N3D, "NHANES_III_MORT_2019_PUBLIC.dat"))
d = ex.merge(mo, on="SEQN").merge(ds, on="SEQN", how="left")
d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)].dropna(
    subset=n3.BP_VARS + ["permth_exm"]
)
d = d[d.permth_exm > 0].reset_index(drop=True)
d["m1"], d["m2"], d["m3"] = (d[c].astype(float) for c in n3.BP_VARS)
d["expo"] = (d.m2 - d.m1) / (d.m2 - d.m1).std()
d["age"] = d.HSAGEIR.astype(float)
d["age2"] = d.age**2
d["male"] = (d.HSSEX == 1).astype(float)
d["time"] = d.permth_exm.astype(float)
d["event"] = d.mortstat.astype(int)
out["nhanes3"] = bp_block(
    d,
    ["age", "age2", "male"],
    (d.stra * 10 + d.psu).to_numpy(),
    {"linear": (1,), "cubic": (1, 2, 3)},
)

# NHANES 1999-2004
demo = L.stack(
    ("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"),
    ["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU"],
)
mort = pd.concat(
    [
        L.read_mort(f"NHANES_{y}_MORT_2019_PUBLIC.dat")
        for y in ("1999_2000", "2001_2002", "2003_2004")
    ],
    ignore_index=True,
)
for c in ("eligstat", "mortstat", "permth_exm"):
    mort[c] = pd.to_numeric(mort[c], errors="coerce")
S = ["BPXSY1", "BPXSY2", "BPXSY3"]
b = demo.merge(L.stack(("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"), ["SEQN"] + S), on="SEQN").merge(
    mort, on="SEQN"
)
b = b[(b.eligstat == 1) & b.mortstat.notna() & b.permth_exm.notna()].dropna(
    subset=S + ["RIDAGEYR", "RIAGENDR"]
)
b = b[(b.RIDAGEYR >= 18) & (b[S] > 50).all(axis=1) & (b.permth_exm > 0)].reset_index(drop=True)
b["m1"], b["m2"], b["m3"] = (b[c].astype(float) for c in S)
b["expo"] = (b.m2 - b.m1) / (b.m2 - b.m1).std()
b["age"] = b.RIDAGEYR.astype(float)
b["age2"] = b.age**2
b["female"] = (b.RIAGENDR == 2).astype(float)
b["time"] = b.permth_exm.astype(float)
b["event"] = b.mortstat.astype(int)
out["nhanes9904"] = bp_block(
    b,
    ["age", "age2", "female"],
    (b.SDMVSTRA * 10 + b.SDMVPSU).to_numpy(),
    {"linear": (1,), "cubic": (1, 2, 3)},
)

# eGFR
parts = []
for f, v, cal in (
    ("LAB18.xpt", "LBXSCR", True),
    ("L40_B.xpt", "LBDSCR", False),
    ("L40_C.xpt", "LBXSCR", False),
):
    q = L.read_xpt(f, ["SEQN", v]).rename(columns={v: "SCR"})
    if cal:
        q["SCR"] = 1.013 * q["SCR"] + 0.147
    parts.append(q)
g = (
    demo.merge(pd.concat(parts, ignore_index=True), on="SEQN")
    .merge(L.read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST"]), on="SEQN")
    .merge(mort, on="SEQN")
)
g = g[(g.eligstat == 1) & g.mortstat.notna() & g.permth_exm.notna()].dropna(
    subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"]
)
g = g[(g.RIDAGEYR >= 18) & (g.SCR > 0.1) & (g.SSCYST > 0.1) & (g.permth_exm > 0)].reset_index(
    drop=True
)
fem = (g.RIAGENDR == 2).to_numpy()
ag = g.RIDAGEYR.to_numpy(float)
g["cr"] = L.egfr_cr(g.SCR.to_numpy(float), ag, fem)
g["cys"] = L.egfr_cys(g.SSCYST.to_numpy(float), ag, fem)
g["age"], g["age2"], g["female"] = ag, ag**2, fem.astype(float)
g["time"] = g.permth_exm.astype(float)
g["event"] = g.mortstat.astype(int)
dd = g.cys - g.cr
g["expo"] = -(dd - dd.mean()) / dd.std()
cl = (g.SDMVSTRA * 10 + g.SDMVPSU).to_numpy()
cov = ["age", "age2", "female"]
Z = [g[c] for c in cov]
r, rho, _, _ = L.ratio_and_influence(L._resid(Z, g.cr), L._resid(Z, g.cys))
for nm in ("cr", "cys"):
    # restricted cubic spline, 5 knots at the 5th, 27.5th, 50th, 72.5th and 95th percentiles,
    # orthonormalised so the Cox fit is well conditioned
    x = ((g[nm] - g[nm].mean()) / g[nm].std()).to_numpy(float)
    k = np.quantile(x, [0.05, 0.275, 0.5, 0.725, 0.95])
    pos = lambda v: np.maximum(v, 0) ** 3
    B = np.column_stack(
        [x]
        + [
            pos(x - k[j])
            - pos(x - k[3]) * (k[4] - k[j]) / (k[4] - k[3])
            + pos(x - k[4]) * (k[3] - k[j]) / (k[4] - k[3])
            for j in range(3)
        ]
    )
    B = np.linalg.qr(B - B.mean(0))[0] * np.sqrt(len(g))
    for j in range(B.shape[1]):
        g[f"{nm}_s{j}"] = B[:, j]
for c in ("age", "age2"):  # rescaling the covariates leaves the exposure coefficient unchanged
    g[c] = (g[c] - g[c].mean()) / g[c].std()
e = dict(
    n=int(len(g)),
    deaths=int(g.event.sum()),
    clusters=int(len(np.unique(cl))),
    r=float(r),
    se_r=float(np.sqrt(np.sum(rho**2))),
)
b0, p0, _ = L.rung(g, ["expo"] + cov)
e["none"] = both(b0, p0, cl)
for label, c1, c2 in (
    ("linear", ["cr"], ["cys"]),
    ("spline", [f"cr_s{k}" for k in range(4)], [f"cys_s{k}" for k in range(4)]),
):
    b1, p1, _ = L.rung(g, ["expo"] + cov + c1)
    b2, p2, _ = L.rung(g, ["expo"] + cov + c2)
    th = (b1 + r * b2) / (1 + r)
    pt = (p1 + r * p2) / (1 + r) + (b2 - b1) / (1 + r) ** 2 * rho
    sh = 1 - th / b1
    ps = -pt / b1 + th / b1**2 * p1
    ses, sec = float(np.sqrt(np.sum(ps**2))), cl_se(ps, cl)
    sl = float(np.sqrt(np.sum((p1 - pt) ** 2)))
    e[label] = dict(
        adj_cr=both(b1, p1, cl),
        adj_cys=both(b2, p2, cl),
        gap=dict(log=float(b1 - b2), ratio_of_HRs=both(b1 - b2, p1 - p2, cl)),
        two_rung=two(b1, p1, b2, p2, r, rho, cl),
        change_pct=100 * sh,
        change_ci=[100 * (sh - 1.96 * ses), 100 * (sh + 1.96 * ses)],
        change_ci_clustered=[100 * (sh - 1.96 * sec), 100 * (sh + 1.96 * sec)],
        log_shift=float(b1 - th),
        log_shift_ci=[float(b1 - th - 1.96 * sl), float(b1 - th + 1.96 * sl)],
    )
out["egfr"] = e

# ---- eGFR with the non-GFR determinants added, complete cases
nd = [
    (("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["BMXBMI", "BMXWAIST"]),
    (("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["LBXCRP"]),
    (("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SMQ020", "SMQ040"]),
    (("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["DIQ010"]),
]
h = g
for files, v in nd:
    h = h.merge(L.stack(files, ["SEQN"] + v), on="SEQN", how="left")
h["log_crp"] = np.log(h.LBXCRP.clip(lower=0.01))
h["ever_smoke"] = (h.SMQ020 == 1).astype(float)
h["now_smoke"] = h.SMQ040.isin([1, 2]).astype(float)
h["diabetes_dx"] = (h.DIQ010 == 1).astype(float)
EXTRA = ["BMXBMI", "BMXWAIST", "log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
h = h.dropna(subset=EXTRA).reset_index(drop=True)
clh = (h.SDMVSTRA * 10 + h.SDMVPSU).to_numpy()
cx = cov + EXTRA
Zh = [h[c] for c in cx]
rh, rhoh, _, _ = L.ratio_and_influence(L._resid(Zh, h.cr), L._resid(Zh, h.cys))
b1, p1, _ = L.rung(h, ["expo"] + cx + ["cr"])
b2, p2, _ = L.rung(h, ["expo"] + cx + ["cys"])
out["egfr_nongfr"] = dict(
    n=int(len(h)),
    deaths=int(h.event.sum()),
    r=float(rh),
    adj_cr=both(b1, p1, clh),
    adj_cys=both(b2, p2, clh),
    two_rung=two(b1, p1, b2, p2, rh, rhoh, clh),
    sweep={str(q): both((b1 + q * b2) / (1 + q), (p1 + q * p2) / (1 + q), clh) for q in (0.25, 4)},
)


# ---- intervals for the two error variances (the diagnostic) and for the share in NHANES III
def var_ci(x1, x2):
    n = len(x1)
    c1 = x1 - np.mean(x1)
    c2 = x2 - np.mean(x2)
    o = {"tau_sq": float(c1 @ c2) / (n - 1)}  # the covariance of the two measurements
    for nm, c in (("s1_sq", c1), ("s2_sq", c2)):
        a = float(c @ c - c1 @ c2) / (n - 1)
        s = float(np.sqrt(np.sum(((c * c - c1 * c2 - a) / n) ** 2)))
        o[nm] = dict(est=a, ci=[a - 1.96 * s, a + 1.96 * s])
    return o


out["diagnostic"] = dict(
    egfr=var_ci(L._resid(Z, g.cr), L._resid(Z, g.cys)),
    nhanes3=var_ci(
        *(L._resid([d[c] for c in ("age", "age2", "male")], d[m]) for m in ("m1", "m2"))
    ),
    nhanes9904=var_ci(
        *(L._resid([b[c] for c in ("age", "age2", "female")], b[m]) for m in ("m1", "m2"))
    ),
)
assert round(out["egfr_nongfr"]["two_rung"]["robust"]["HR"], 2) == 1.20

assert round(out["nhanes3"]["linear"]["adj1"]["robust"]["HR"], 3) == 1.044
assert round(out["nhanes3"]["linear"]["adj2"]["robust"]["HR"], 3) == 1.006
assert round(e["linear"]["two_rung"]["robust"]["HR"], 2) == 1.31


def rnd(x):
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rnd(v) for v in x]
    return float(f"{x:.6g}") if isinstance(x, float) else x


os.makedirs("results", exist_ok=True)
json.dump(rnd(out), open("results/gap_and_error_models.json", "w"), indent=1)


def flat(x, p=""):
    for k, v in x.items():
        if isinstance(v, dict):
            flat(v, p + k + ".")
        else:
            print(
                p + k,
                [round(i, 4) for i in v]
                if isinstance(v, list)
                else (round(v, 4) if isinstance(v, float) else v),
            )


flat(out)
