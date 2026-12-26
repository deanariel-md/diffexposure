"""Survey-weighted sensitivity analysis for the eGFR discordance example and its DXA lean-mass check.

    python scripts/egfr/egfr_weighted_sensitivity.py <nhanes_dir>

The eGFR scripts egfr_two_rung.py, egfr_decomposition.py and egfr_lean_mass.py fit unweighted Cox models.
This script re-fits the same three analyses with the NHANES MEC examination weights and reports weighted
and unweighted estimates side by side, produced by the same code (a Breslow-ties Cox fit with weights).
Weighting targets the association in the US population. The unweighted fit targets the association in
the examined sample, and the two can differ for ordinary reasons such as effect heterogeneity.

Weights. Primary: MEC examination weights, 1999-2002 (cycles A, B) = WTMEC4YR * 2/3, 2003-2004 (cycle C)
= WTMEC2YR * 1/3 (if WTMEC4YR is absent for a row, WTMEC2YR * 1/3 is used). Secondary, reported
alongside: the cystatin C subsample weights carried in SSCARD_A (WTSSCB4Y * 2/3 for A and B,
WTSSCB2Y * 1/3 for C), because cystatin C was measured on a subsample. Exposure is standardised per -1 SD
of discordance, using the weighted mean and SD in the weighted fits and the sample SD in the unweighted
fits. The set of estimates with the sample SD is also written for the weighted fit.

Variance. Cox fits use the weighted partial likelihood with the robust sandwich variance (per-person
weighted score residuals). Two further intervals are given: a design-based linearisation (PSU totals of
the same influence contributions within cycle-by-stratum, SDMVPSU/SDMVSTRA) and a 200-replicate
person-level bootstrap (fixed seed) that refits every adjusted estimate and recomputes every ratio r, so the
bootstrap interval for the combined estimate at the data-driven r includes the uncertainty in r. The
sandwich and design intervals for the combined estimate at a fixed r are conditional on that r. Ratios r
are computed on weighted residualised moments (weighted least squares on the model covariates, weighted
variances and covariance).

Checks. The output also records, for the weighted analysis, whether the ratio of the two adjusted
estimates includes 1, whether the combined estimate includes 1 for r between 0.25 and 4, how much of
the log hazard ratio lean mass removes, and whether the shares keep their order.

Reads results/egfr_two_rung.json, results/egfr_decomposition.json and results/egfr_lean_mass.json to
check that the unweighted fits here reproduce them, so run those scripts first. Aggregate output only.
Writes results/egfr_weighted_sensitivity.json and results/egfr_weighted_sensitivity.log.
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")
D = sys.argv[1] if len(sys.argv) > 1 else "."
B_BOOT = 200
SEED = 20261215
LOG = []


def say(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def P(f):
    return os.path.join(D, f)


# data assembly (same files, filters,
# covariates and signing as egfr_two_rung.py, egfr_decomposition.py and egfr_lean_mass.py)
MORT_COLS = [("publicid", 0, 14), ("eligstat", 14, 15), ("mortstat", 15, 16),
             ("ucod_leading", 16, 19), ("diabetes", 19, 20), ("hyperten", 20, 21),
             ("dodqtr", 21, 22), ("dodyear", 22, 26), ("wgt_new", 26, 34),
             ("sa_wgt_new", 34, 42), ("permth_int", 42, 45), ("permth_exm", 45, 48)]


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
    d = pd.read_fwf(P(f), colspecs=[(a, b) for _, a, b in MORT_COLS],
                    names=[n for n, _, _ in MORT_COLS])
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


def egfr_cr(scr, age, female):
    k = np.where(female, 0.7, 0.9); a = np.where(female, -0.241, -0.302)
    return (142 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def egfr_cys(scys, age, female):
    return (133 * np.minimum(scys / 0.8, 1) ** -0.499 * np.maximum(scys / 0.8, 1) ** -1.328
            * 0.996 ** age * np.where(female, 0.932, 1.0))


def egfr_cr_cys(scr, scys, age, female):
    k = np.where(female, 0.7, 0.9); a = np.where(female, -0.219, -0.144)
    return (135 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -0.544
            * np.minimum(scys / 0.8, 1) ** -0.323 * np.maximum(scys / 0.8, 1) ** -0.778
            * 0.9961 ** age * np.where(female, 0.963, 1.0))


def build():
    cys = read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST", "WTSSCB2Y", "WTSSCB4Y"])
    cr_parts = []
    for f, var, calib in (("LAB18.xpt", "LBXSCR", True), ("L40_B.xpt", "LBDSCR", False),
                          ("L40_C.xpt", "LBXSCR", False)):
        dd = read_xpt(f, ["SEQN", var])
        if var not in dd.columns:
            var = "LBDSCR" if var == "LBXSCR" else "LBXSCR"
            dd = read_xpt(f, ["SEQN", var])
        dd = dd.rename(columns={var: "SCR"})
        if calib:
            dd["SCR"] = 1.013 * dd["SCR"] + 0.147
        cr_parts.append(dd)
    cr = pd.concat(cr_parts, ignore_index=True)
    demo = stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"),
                 ["SEQN", "RIDAGEYR", "RIAGENDR", "WTMEC2YR", "WTMEC4YR", "SDMVPSU", "SDMVSTRA"])
    mort = pd.concat([read_mort(f) for f in ("NHANES_1999_2000_MORT_2019_PUBLIC.dat",
                                             "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
                                             "NHANES_2003_2004_MORT_2019_PUBLIC.dat")],
                     ignore_index=True)
    g = (demo.merge(cr, on="SEQN", how="inner").merge(cys, on="SEQN", how="inner")
             .merge(mort, on="SEQN", how="inner"))
    g = g[(g.eligstat == 1) & g.mortstat.notna() & g.permth_exm.notna()]
    g = g.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
    g = g[(g.RIDAGEYR >= 18) & (g.SCR > 0.1) & (g.SSCYST > 0.1)]
    g = g.merge(stack(("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT"]),
                on="SEQN", how="left")
    g = g.merge(stack(("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["SEQN", "LBXCRP"]), on="SEQN", how="left")
    g["log_crp"] = np.log(g.LBXCRP.clip(lower=0.01))
    g = g.merge(stack(("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SEQN", "SMQ020", "SMQ040"]),
                on="SEQN", how="left")
    g["ever_smoke"] = (g.SMQ020 == 1).astype(float)
    g["now_smoke"] = g.SMQ040.isin([1, 2]).astype(float)
    g = g.merge(stack(("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["SEQN", "DIQ010"]), on="SEQN", how="left")
    g["diabetes_dx"] = (g.DIQ010 == 1).astype(float)
    fem = (g.RIAGENDR == 2).to_numpy(); ag = g.RIDAGEYR.to_numpy(float)
    g["egfr_cr"] = egfr_cr(g.SCR.to_numpy(float), ag, fem)
    g["egfr_cys"] = egfr_cys(g.SSCYST.to_numpy(float), ag, fem)
    g["egfr_both"] = egfr_cr_cys(g.SCR.to_numpy(float), g.SSCYST.to_numpy(float), ag, fem)
    g["age"] = ag; g["age2"] = ag ** 2; g["female"] = fem.astype(float)
    g["time"] = g.permth_exm.astype(float); g["event"] = g.mortstat.astype(int)
    g = g[g.time > 0].reset_index(drop=True)
    # cycle from SEQN ranges (A 1-9965, B 9966-21004, C 21005-31126)
    g["cycle"] = np.where(g.SEQN <= 9965, "A", np.where(g.SEQN <= 21004, "B", "C"))
    ab = g.cycle.isin(["A", "B"])
    w4 = g.WTMEC4YR.where(g.WTMEC4YR.notna(), g.WTMEC2YR / 2.0)
    g["w_mec"] = np.where(ab, w4 * 2.0 / 3.0, g.WTMEC2YR / 3.0)
    g["w_cys"] = np.where(ab, g.WTSSCB4Y * 2.0 / 3.0, g.WTSSCB2Y / 3.0)
    g["strat"] = g.cycle.map({"A": 100, "B": 200, "C": 300}) + g.SDMVSTRA
    g["psu"] = g.SDMVPSU
    dxa = pd.concat([read_xpt(f, ["SEQN", "DXDTOLI", "DXDTOFAT", "DXAEXSTS"])
                     for f in ("DXX.xpt", "DXX_B.xpt", "DXX_C.xpt")], ignore_index=True)
    dxa = dxa[dxa.DXAEXSTS == 1].dropna(subset=["DXDTOLI", "DXDTOFAT"])
    dxa["imp"] = dxa.groupby("SEQN").cumcount()
    return g, dxa


EXTRA = ["BMXBMI", "BMXWAIST", "log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
BASE = ["age", "age2", "female"]
CONF = EXTRA
SWEEP = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
GRID = [float(x) for x in np.geomspace(0.25, 4.0, 13)]


# weighted Breslow Cox + influence
def cox(t, ev, X, w, phi=False, beta_init=None):
    """Weighted Cox partial likelihood, Breslow ties (the statsmodels PHReg default, so with w = 1 this
    is the unweighted scripts' estimate). Returns (beta0, phi0, beta_full). phi0 is the per-person
    influence of beta0 (robust-sandwich variance = sum(phi0^2)), in the input row order."""
    t = np.asarray(t, float); ev = np.asarray(ev, float); w = np.asarray(w, float)
    X = np.asarray(X, float)
    n, p = X.shape
    order = np.argsort(t, kind="mergesort")
    ts, es, ws, Xs = t[order], ev[order], w[order], X[order]
    sw = ws.sum()
    mu = (ws[:, None] * Xs).sum(0) / sw
    sc = np.sqrt((ws[:, None] * (Xs - mu) ** 2).sum(0) / sw)
    sc[sc == 0] = 1.0
    Z = (Xs - mu) / sc
    newg = np.r_[True, ts[1:] != ts[:-1]]
    gid = np.cumsum(newg) - 1
    ng = int(gid[-1]) + 1
    first = np.flatnonzero(newg)[gid]
    evi = np.flatnonzero(es > 0)
    iu = np.triu_indices(p)
    ZZ = Z[:, iu[0]] * Z[:, iu[1]]

    def rc(a):
        return np.cumsum(a[::-1], axis=0)[::-1]

    def ev_(beta, hess=False):
        eta = Z @ beta
        eta = eta - eta.max()
        e = ws * np.exp(eta)
        S0 = rc(e)[first]
        S1 = rc(e[:, None] * Z)[first]
        ll = float(np.sum(ws[evi] * (eta[evi] - np.log(S0[evi]))))
        xbar = S1 / S0[:, None]
        score = (ws[evi, None] * (Z[evi] - xbar[evi])).sum(0)
        info = None
        if hess:
            S2 = rc(e[:, None] * ZZ)[first][evi] / S0[evi, None]
            pk = (ws[evi, None] * (S2 - xbar[evi][:, iu[0]] * xbar[evi][:, iu[1]])).sum(0)
            info = np.zeros((p, p)); info[iu] = pk; info = info + info.T - np.diag(np.diag(info))
        return ll, score, info, (e, S0, xbar)

    beta = np.zeros(p) if beta_init is None else np.asarray(beta_init, float) * sc
    ll, score, info, _ = ev_(beta, True)
    for _ in range(60):
        step = np.linalg.solve(info, score)
        s = 1.0
        while True:
            nb = beta + s * step
            nll = ev_(nb)[0]
            if nll >= ll - 1e-9 or s < 1e-6:
                break
            s /= 2
        beta = nb
        nll, score, info, _ = ev_(beta, True)
        done = abs(nll - ll) < 1e-10 * (1 + abs(ll)) and np.max(np.abs(s * step)) < 1e-8
        ll = nll
        if done:
            break
    else:
        raise RuntimeError("Cox did not converge")
    bfull = beta / sc
    if not phi:
        return float(bfull[0]), None, bfull
    ll, score, info, (e, S0, xbar) = ev_(beta, True)
    inc = es * ws / S0
    A = np.cumsum(np.bincount(gid, weights=inc, minlength=ng))[gid]
    Bm = np.column_stack([np.cumsum(np.bincount(gid, weights=inc * xbar[:, k], minlength=ng))[gid]
                          for k in range(p)])
    U = (es * ws)[:, None] * (Z - xbar) - e[:, None] * (Z * A[:, None] - Bm)
    ph = (U @ np.linalg.inv(info))[:, 0] / sc[0]
    out = np.empty(n); out[order] = ph
    return float(bfull[0]), out, bfull


def design_var(ph, strat, psu):
    df = pd.DataFrame(dict(ph=ph, s=strat, p=psu)).groupby(["s", "p"]).ph.sum().reset_index()
    v = 0.0
    for _, gp in df.groupby("s"):
        k = len(gp)
        if k < 2:
            continue
        z = gp.ph.to_numpy()
        v += k / (k - 1) * float(np.sum((z - z.mean()) ** 2))
    return v


def wresid(cols, y, w):
    Z = np.column_stack([np.asarray(c, float) for c in cols] + [np.ones(len(y))])
    sw = np.sqrt(w)
    coef = np.linalg.lstsq(Z * sw[:, None], np.asarray(y, float) * sw, rcond=None)[0]
    return np.asarray(y, float) - Z @ coef


def ratio(cols, a, c, w):
    """r = s_cr^2 / s_cys^2 from weighted residualised moments (w = 1 reproduces the scripts)."""
    ra, rc_ = wresid(cols, a, w), wresid(cols, c, w)
    sw = w.sum()
    v1 = float((w * ra * ra).sum() / sw); v2 = float((w * rc_ * rc_).sum() / sw)
    cv = float((w * ra * rc_).sum() / sw)
    return (v1 - cv) / (v2 - cv), dict(var_cr=v1, var_cys=v2, cov=cv, s_cr2=v1 - cv, s_cys2=v2 - cv,
                                        valid=bool(v1 - cv > 0 and v2 - cv > 0 and cv > 0))


def theta(b1, b2, r):
    return (b1 + r * b2) / (1.0 + r)


# fits table
SPECS = {  # key: (frame, covariates, proxy)
    "d_naive": ("d", BASE, None), "d_cr": ("d", BASE, "egfr_cr"), "d_cys": ("d", BASE, "egfr_cys"),
    "d_both": ("d", BASE, "egfr_both"),
    "c_naive": ("c", BASE + EXTRA, None), "c_cr": ("c", BASE + EXTRA, "egfr_cr"),
    "c_cys": ("c", BASE + EXTRA, "egfr_cys"), "c_both": ("c", BASE + EXTRA, "egfr_both"),
    "b_cr": ("c", BASE, "egfr_cr"), "b_cys": ("c", BASE, "egfr_cys"), "b_both": ("c", BASE, "egfr_both"),
}


def fit_all(d, cc, phi=False, init=None):
    fr = {"d": d, "c": cc}
    R = dict(b={}, phi={}, full={})
    for k, (f, cov, proxy) in SPECS.items():
        df = fr[f]
        cols = ["expo"] + cov + ([proxy] if proxy else [])
        b, ph, bf = cox(df.time.values, df.event.values, df[cols].values, df.w.values, phi,
                        None if init is None else init[k])
        R["b"][k] = b; R["full"][k] = bf
        if phi:
            R["phi"][k] = ph
    w_d = d.w.to_numpy()
    R["r_d"] = ratio([d[k] for k in BASE], d.egfr_cr, d.egfr_cys, w_d)[0]
    return R


def derive(R):
    """Every scalar the paper quotes, from the adjusted coefficients and ratios. Flat dict."""
    b, o = R["b"], {}
    for sp, (pre, r_h) in {"basic": ("d", R["r_d"]), "conf": ("c", R["r_d"])}.items():
        bn, bc, by, bb = b[pre + "_naive"], b[pre + "_cr"], b[pre + "_cys"], b[pre + "_both"]
        o[f"{sp}.HR_naive"] = np.exp(bn); o[f"{sp}.HR_cr"] = np.exp(bc)
        o[f"{sp}.HR_cys"] = np.exp(by); o[f"{sp}.HR_both"] = np.exp(bb)
        o[f"{sp}.gap"] = np.exp(bc - by)
        o[f"{sp}.r_hat"] = r_h
        th = theta(bc, by, r_h)
        o[f"{sp}.theta@rhat"] = np.exp(th)
        o[f"{sp}.share_vs_theta"] = (bc - th) / bc * 100
        o[f"{sp}.share_vs_combined"] = (bc - bb) / bc * 100
        for r in sorted(set(SWEEP + GRID)):
            o[f"{sp}.theta@{r:.4f}"] = np.exp(theta(bc, by, r))
    A = b["b_cr"]
    ref = {"combined_equation": (b["b_both"], b["c_both"]),
           "two_rung": (theta(b["b_cr"], b["b_cys"], R["r_d"]),
                        theta(b["c_cr"], b["c_cys"], R["r_d"]))}
    for name, (Bx, Cx) in ref.items():
        o[f"dec.{name}.published_HR"] = np.exp(A); o[f"dec.{name}.fixed_HR"] = np.exp(Bx)
        o[f"dec.{name}.final_HR"] = np.exp(Cx)
        o[f"dec.{name}.pct_artefact"] = (A - Bx) / A * 100
        o[f"dec.{name}.pct_confounding"] = (Bx - Cx) / A * 100
        o[f"dec.{name}.pct_surviving"] = Cx / A * 100
    o["dec.r_hat"] = R["r_d"]
    return {k: float(v) for k, v in o.items()}


def order_of(o, name):
    v = {"artefact": o[f"dec.{name}.pct_artefact"], "confounding": o[f"dec.{name}.pct_confounding"],
         "surviving": o[f"dec.{name}.pct_surviving"]}
    return tuple(sorted(v, key=lambda k: -v[k]))


def pct(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def ci_from(b, var):
    se = float(np.sqrt(var))
    return dict(est=float(np.exp(b)), ci=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
                se_log=se, p=float(2 * norm.sf(abs(b / se))))


# DXA block
def dxa_block(sub, dxa, n_imp, weighted, r):
    sub = sub.copy()
    disc = sub.egfr_cys - sub.egfr_cr
    if weighted:
        m0 = np.average(disc, weights=sub.w); sd = np.sqrt(np.average((disc - m0) ** 2, weights=sub.w))
    else:
        m0, sd = disc.mean(), disc.std()
    sub["expo"] = (-(disc - m0) / sd).to_numpy(float)
    OTHER = ["log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
    specs = [("BMI, waist, CRP, smoking, diabetes", [], CONF),
             ("+ height (control covariate)", ["height"], CONF),
             ("+ DXA fat mass index", ["fat_idx"], CONF),
             ("+ DXA lean mass index", ["lean_idx"], CONF),
             ("+ DXA lean and fat mass index", ["lean_idx", "fat_idx"], CONF),
             ("DXA lean and fat INSTEAD of BMI and waist", ["lean_idx", "fat_idx"], OTHER)]
    merged = []
    for i in range(n_imp):
        di = dxa[dxa.imp == i][["SEQN", "DXDTOLI", "DXDTOFAT"]]
        m = sub.merge(di, on="SEQN", how="inner")
        ht = m.BMXHT.to_numpy(float) / 100.0
        m["lean_idx"] = (m.DXDTOLI.to_numpy(float) / 1000.0) / ht ** 2
        m["fat_idx"] = (m.DXDTOFAT.to_numpy(float) / 1000.0) / ht ** 2
        m["height"] = ht
        merged.append(m)
    prem = [float(np.corrcoef(m.expo.to_numpy(float), m.lean_idx.to_numpy(float))[0, 1]) for m in merged]
    rows, store = [], []
    for label, extra, conf in specs:
        per = []
        for m in merged:
            cv = BASE + conf + extra
            b1, p1, _ = cox(m.time.values, m.event.values, m[["expo"] + cv + ["egfr_cr"]].values,
                            m.w.values, True)
            b2, p2, _ = cox(m.time.values, m.event.values, m[["expo"] + cv + ["egfr_cys"]].values,
                            m.w.values, True)
            per.append(dict(r=r, b1=b1, b2=b2, p1=p1, p2=p2, strat=m.strat.values, psu=m.psu.values))
        q1 = float(np.mean([x["b1"] for x in per])); q2 = float(np.mean([x["b2"] for x in per]))
        th = theta(q1, q2, r)
        store.append(per)
        rows.append(dict(label=label, adj_cr_HR=float(np.exp(q1)), adj_cys_HR=float(np.exp(q2)),
                         two_rung_HR=float(np.exp(th)), two_rung_log=float(th)))
    base = rows[0]["two_rung_log"]
    for r in rows:
        r["pct_of_surviving_removed"] = float(100 * (base - r["two_rung_log"]) / base)

    def pool(q, v):
        q, v = np.asarray(q), np.asarray(v)
        return float(q.mean()), float(v.mean() + (1 + 1 / len(q)) * q.var(ddof=1))
    il, ib = 3, 0   # lean spec, base spec
    res = {}
    for kind in ("sandwich", "design"):
        dq, dv, tq, tv = [], [], [], []
        for a, c in zip(store[ib], store[il]):
            th_a, th_c = theta(a["b1"], a["b2"], a["r"]), theta(c["b1"], c["b2"], c["r"])
            ph_a = (a["p1"] + a["r"] * a["p2"]) / (1 + a["r"])
            ph_c = (c["p1"] + c["r"] * c["p2"]) / (1 + c["r"])
            f = (lambda ph, s, p: float(np.sum(ph ** 2))) if kind == "sandwich" else \
                (lambda ph, s, p: design_var(ph, s, p))
            dq.append(th_c - th_a); dv.append(f(ph_c - ph_a, c["strat"], c["psu"]))
            tq.append(th_c); tv.append(f(ph_c, c["strat"], c["psu"]))
        qd, vd = pool(dq, dv); qt, vt = pool(tq, tv)
        res[kind] = dict(
            ratio_of_HRs=float(np.exp(qd)),
            ci=[float(np.exp(qd - 1.96 * np.sqrt(vd))), float(np.exp(qd + 1.96 * np.sqrt(vd)))],
            two_rung_with_lean_HR=float(np.exp(qt)),
            two_rung_with_lean_ci=[float(np.exp(qt - 1.96 * np.sqrt(vt))),
                                   float(np.exp(qt + 1.96 * np.sqrt(vt)))])
        if kind == "sandwich":
            # the base (no-lean) combined with its interval, for the table
            bq, bv = [], []
            for a in store[ib]:
                bq.append(theta(a["b1"], a["b2"], a["r"]))
                bv.append(float(np.sum(((a["p1"] + a["r"] * a["p2"]) / (1 + a["r"])) ** 2)))
            q0, v0 = pool(bq, bv)
            res["base_two_rung_HR"] = float(np.exp(q0))
            res["base_two_rung_ci"] = [float(np.exp(q0 - 1.96 * np.sqrt(v0))),
                                       float(np.exp(q0 + 1.96 * np.sqrt(v0)))]
    lean = rows[3]; ctrl = rows[1]
    return dict(n_dxa=int(len(sub)), deaths_dxa=int(sub.event.sum()), sum_w=float(sub.w.sum()),
                n_imputations=n_imp, corr_exposure_leanindex=float(np.mean(prem)), ladder=rows,
                lean_removes_pct=lean["pct_of_surviving_removed"],
                height_control_removes_pct=ctrl["pct_of_surviving_removed"],
                net_of_control=lean["pct_of_surviving_removed"] - ctrl["pct_of_surviving_removed"],
                lean_change=res["sandwich"], lean_change_design=res["design"],
                base_two_rung_HR=res["base_two_rung_HR"], base_two_rung_ci=res["base_two_rung_ci"])


# one full analysis
def analyse(g, dxa, wcol, boot, label):
    say("\n" + "=" * 90)
    say(f"ANALYSIS: {label}")
    say("=" * 90)
    if wcol is None:
        d = g.copy(); d["w"] = 1.0
    else:
        d = g[g[wcol] > 0].copy(); d["w"] = d[wcol].astype(float)
    d = d.reset_index(drop=True)
    disc = d.egfr_cys - d.egfr_cr
    if wcol is None:
        m0, sd = disc.mean(), disc.std()
    else:
        m0 = np.average(disc, weights=d.w); sd = np.sqrt(np.average((disc - m0) ** 2, weights=d.w))
    d["expo"] = (-(disc - m0) / sd).to_numpy(float)
    cc = d.dropna(subset=EXTRA).copy()
    w = d.w.to_numpy()
    out = dict(weights=wcol, n=int(len(d)), deaths=int(d.event.sum()), sum_w=float(w.sum()),
               ess=float(w.sum() ** 2 / (w ** 2).sum()), w_cv=float(w.std() / w.mean()),
               disc_sd=float(sd), n_cc=int(len(cc)), deaths_cc=int(cc.event.sum()),
               sum_w_cc=float(cc.w.sum()))
    say(f"n = {out['n']:,}  deaths = {out['deaths']:,}  sum of weights = {out['sum_w']:,.0f}  "
        f"effective n = {out['ess']:,.0f}  weight CV = {out['w_cv']:.2f}  exposure SD = {sd:.2f}")
    say(f"complete-case (non-GFR determinants): n = {out['n_cc']:,}  deaths = {out['deaths_cc']:,}")

    R = fit_all(d, cc, phi=True)
    o = derive(R)
    out["point"] = o
    # intervals conditional on r, from sandwich and design-based influence
    def var_pair(ph, df):
        return float(np.sum(ph ** 2)), design_var(ph, df.strat.values, df.psu.values)

    ints = {}
    for sp, pre, df in (("basic", "d", d), ("conf", "c", cc)):
        P_ = {k: R["phi"][f"{pre}_{k}"] for k in ("naive", "cr", "cys", "both")}
        for k in ("naive", "cr", "cys", "both"):
            bk = R["b"][f"{pre}_{k}"]
            vs, vd = var_pair(P_[k], df)
            ints[f"{sp}.HR_{k}"] = dict(sandwich=ci_from(bk, vs), design=ci_from(bk, vd))
        gb = R["b"][pre + "_cr"] - R["b"][pre + "_cys"]
        vs, vd = var_pair(P_["cr"] - P_["cys"], df)
        ints[f"{sp}.gap"] = dict(sandwich=ci_from(gb, vs), design=ci_from(gb, vd))
        for r in sorted(set(SWEEP + GRID + [R["r_d"]])):
            th = theta(R["b"][pre + "_cr"], R["b"][pre + "_cys"], r)
            ph = (P_["cr"] + r * P_["cys"]) / (1 + r)
            vs, vd = var_pair(ph, df)
            key = f"{sp}.theta@rhat" if abs(r - R["r_d"]) < 1e-12 else f"{sp}.theta@{r:.4f}"
            ints[key] = dict(sandwich=ci_from(th, vs), design=ci_from(th, vd), r=float(r))
    out["intervals"] = ints

    if boot:
        rng = np.random.default_rng(SEED)
        recs = []
        t0 = time.time()
        for bi in range(boot):
            idx = rng.integers(0, len(d), len(d))
            db = d.iloc[idx].reset_index(drop=True)
            cb = db.dropna(subset=EXTRA)
            Rb = fit_all(db, cb, phi=False, init=R["full"])
            recs.append(derive(Rb))
            if (bi + 1) % 25 == 0:
                say(f"  bootstrap {bi + 1}/{boot}  ({time.time() - t0:.0f}s)")
        keys = recs[0].keys()
        out["bootstrap"] = {k: dict(ci=pct([r[k] for r in recs]),
                                    sd=float(np.std([r[k] for r in recs], ddof=1))) for k in keys}
        ords = {}
        for name in ("two_rung", "combined_equation"):
            ords[name] = [order_of(r, name) for r in recs]
        out["_boot_orders"] = {n: [list(x) for x in v] for n, v in ords.items()}
        out["n_boot"] = boot

    # DXA
    have = set(dxa.SEQN.unique())
    sub = cc[cc.SEQN.isin(have) & cc.BMXHT.notna()].copy()
    n_imp = int(dxa.imp.max()) + 1
    out["dxa"] = dxa_block(sub, dxa, n_imp, wcol is not None, out["point"]["basic.r_hat"])

    # alternative scaling (weighted only)
    if wcol is not None:
        d2 = d.copy(); cc2 = cc.copy()
        s2 = disc.std(); m2 = disc.mean()
        sc_ = ((-(disc - m2) / s2).to_numpy(float))
        d2["expo"] = sc_; cc2["expo"] = pd.Series(sc_, index=d.index).loc[cc.index].to_numpy()
        R2 = fit_all(d2, cc2, phi=False)
        o2 = derive(R2)
        out["ladder_basic_sample_SD_exposure"] = {k: o2[k] for k in o2 if k.startswith("basic.HR") or k == "basic.gap"
                                                   or k == "basic.theta@rhat"}

    # log
    def line(lbl, key, fmt="{:.3f}"):
        iv = ints[key]
        bs = out.get("bootstrap", {}).get(key)
        s = f"  {lbl:<30} {o[key]:.3f}  sandwich [{iv['sandwich']['ci'][0]:.3f}, {iv['sandwich']['ci'][1]:.3f}]"
        s += f"  design [{iv['design']['ci'][0]:.3f}, {iv['design']['ci'][1]:.3f}]"
        if bs:
            s += f"  boot [{bs['ci'][0]:.3f}, {bs['ci'][1]:.3f}]"
        say(s)

    for sp, nm in (("basic", "age + sex"), ("conf", "+ non-GFR determinants (complete case)")):
        say(f"\n--- ladder: {nm} ---")
        for k, lbl in (("naive", "no adjustment"), ("cr", "adjusted for eGFRcr"),
                       ("cys", "adjusted for eGFRcys"), ("both", "adjusted for eGFRcr-cys")):
            line(lbl, f"{sp}.HR_{k}")
        line("gap HR_cr / HR_cys", f"{sp}.gap")
        say(f"  r_hat (age+sex ratio used) = {o[sp + '.r_hat']:.3f}")
        line(f"two-rung at r_hat", f"{sp}.theta@rhat")
        for r in (0.25, 1.0, 4.0):
            line(f"two-rung at r = {r}", f"{sp}.theta@{r:.4f}")
        say(f"  artefact share vs theta {o[sp + '.share_vs_theta']:.1f}%   vs combined "
            f"{o[sp + '.share_vs_combined']:.1f}%")
    say("\n--- decomposition (complete-case cohort; ratio held at %.3f) ---"
        % o["dec.r_hat"])
    for name in ("two_rung", "combined_equation"):
        bs = out.get("bootstrap", {})
        sh = []
        for k in ("artefact", "confounding", "surviving"):
            key = f"dec.{name}.pct_{k}"
            sh.append(f"{k} {o[key]:.1f}%" + (f" [{bs[key]['ci'][0]:.1f}, {bs[key]['ci'][1]:.1f}]" if bs else ""))
        say(f"  {name:<18} published HR {o['dec.%s.published_HR' % name]:.3f} -> fixed "
            f"{o['dec.%s.fixed_HR' % name]:.3f} -> final {o['dec.%s.final_HR' % name]:.3f} | " + " | ".join(sh))
    x = out["dxa"]
    say(f"\n--- DXA lean mass (n = {x['n_dxa']:,}, deaths {x['deaths_dxa']:,}, {x['n_imputations']} imputations) ---")
    say(f"  corr(exposure, lean index) = {x['corr_exposure_leanindex']:+.3f}")
    for r in x["ladder"]:
        say(f"  {r['label']:<46} two-rung HR {r['two_rung_HR']:.3f}  removed {r['pct_of_surviving_removed']:+.1f}%  "
            f"cr {r['adj_cr_HR']:.3f} cys {r['adj_cys_HR']:.3f}")
    lc = x["lean_change"]
    say(f"  lean vs base: ratio {lc['ratio_of_HRs']:.4f} [{lc['ci'][0]:.4f}, {lc['ci'][1]:.4f}] "
        f"(design [{x['lean_change_design']['ci'][0]:.4f}, {x['lean_change_design']['ci'][1]:.4f}]);  "
        f"two-rung with lean {lc['two_rung_with_lean_HR']:.3f} [{lc['two_rung_with_lean_ci'][0]:.3f}, "
        f"{lc['two_rung_with_lean_ci'][1]:.3f}]")
    return out, d, cc


# comparison with statsmodels, lifelines and the unweighted scripts
def validate(d_unw, d_w):
    v = {}
    cols = ["expo"] + BASE + ["egfr_cr"]
    mod = PHReg(d_unw.time.to_numpy(), d_unw[cols].to_numpy(float), status=d_unw.event.to_numpy())
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    b, _, _ = cox(d_unw.time.values, d_unw.event.values, d_unw[cols].values, np.ones(len(d_unw)))
    v["unweighted_vs_statsmodels_PHReg"] = dict(this_script=b, phreg=float(m.params[0]),
                                               abs_diff=abs(b - float(m.params[0])))
    try:
        from lifelines import CoxPHFitter
        df = d_w[["time", "event", "expo", "age", "female", "egfr_cr", "w"]].copy()
        df["age2"] = d_w["age2"] / 100.0
        cph = CoxPHFitter()
        cph.fit(df, duration_col="time", event_col="event", weights_col="w", robust=True)
        bl, sel = float(cph.params_["expo"]), float(cph.standard_errors_["expo"])
        dd = d_w.copy(); dd["age2"] = dd["age2"] / 100.0
        bm, ph, _ = cox(dd.time.values, dd.event.values, dd[cols].values, dd.w.values, True)
        v["weighted_vs_lifelines"] = dict(this_script=bm, lifelines=bl, abs_diff=abs(bm - bl),
                                          this_script_se_sandwich=float(np.sqrt(np.sum(ph ** 2))),
                                          lifelines_robust_se=sel,
                                          note="lifelines uses Efron ties, this script Breslow (as the unweighted scripts)")
    except Exception as e:
        v["weighted_vs_lifelines"] = dict(error=str(e))
    return v


def reproduce(un):
    chk, bad = [], []

    def cmp(name, new, old, tol):
        dif = abs(new - old)
        chk.append(dict(name=name, new=float(new), old=float(old), abs_diff=float(dif), ok=bool(dif <= tol)))
        if dif > tol:
            bad.append(name)
    rd = lambda f: json.load(open(os.path.join("results", f)))
    try:
        t = rd("egfr_two_rung.json")
        for sp, key in (("basic", "basic"), ("conf", "with_confounders")):
            for a, bkey in (("HR_naive", "naive"), ("HR_cr", "adj_cr"), ("HR_cys", "adj_cys"),
                            ("HR_both", "adj_both"), ("theta@rhat", "theta_hat_HR")):
                cmp(f"two_rung.{sp}.{bkey}", un["point"][f"{sp}.{a}"], t[key][bkey], 0.0015)
            cmp(f"two_rung.{sp}.share_vs_theta", un["point"][f"{sp}.share_vs_theta"],
                t[key]["artefact_share_vs_theta_pct"], 0.2)
            for s in t[key]["sweep"]:
                r = s["r"]
                if r in SWEEP:
                    cmp(f"two_rung.{sp}.sweep@{r}", un["point"][f"{sp}.theta@{r:.4f}"], s["HR"], 0.0015)
        cmp("two_rung.r_hat", un["point"]["basic.r_hat"], t["basic"]["r_hat"], 0.0015)
        cmp("two_rung.n", un["n"], t["n"], 0); cmp("two_rung.deaths", un["deaths"], t["deaths"], 0)
    except Exception as e:
        bad.append(f"egfr_two_rung.json: {e}")
    try:
        t = rd("egfr_decomposition.json")
        cmp("decomp.n", un["n_cc"], t["n"], 0); cmp("decomp.deaths", un["deaths_cc"], t["deaths"], 0)
        cmp("decomp.r_hat", un["point"]["dec.r_hat"], t["r_hat"], 0.0015)
        for name in ("combined_equation", "two_rung"):
            for k in ("published_HR", "fixed_HR", "final_HR"):
                cmp(f"decomp.{name}.{k}", un["point"][f"dec.{name}.{k}"], t[name][k], 0.0015)
            for k in ("pct_artefact", "pct_confounding", "pct_surviving"):
                cmp(f"decomp.{name}.{k}", un["point"][f"dec.{name}.{k}"], t[name][k], 0.2)
    except Exception as e:
        bad.append(f"egfr_decomposition.json: {e}")
    try:
        t = rd("egfr_lean_mass.json")
        x = un["dxa"]
        cmp("dxa.n_dxa", x["n_dxa"], t["n_dxa"], 0); cmp("dxa.deaths", x["deaths_dxa"], t["deaths_dxa"], 0)
        cmp("dxa.corr", x["corr_exposure_leanindex"], t["corr_exposure_leanindex"], 0.001)
        for a, bb in zip(x["ladder"], t["ladder"]):
            cmp(f"dxa.{bb['label']}.two_rung_HR", a["two_rung_HR"], bb["two_rung_HR"], 0.0015)
            cmp(f"dxa.{bb['label']}.pct_removed", a["pct_of_surviving_removed"], bb["pct_of_surviving_removed"], 0.3)
        cmp("dxa.lean_change.ratio", x["lean_change"]["ratio_of_HRs"], t["lean_change"]["ratio_of_HRs"], 0.0015)
        cmp("dxa.lean_change.ci_lo", x["lean_change"]["ci"][0], t["lean_change"]["ci"][0], 0.003)
        cmp("dxa.lean_change.ci_hi", x["lean_change"]["ci"][1], t["lean_change"]["ci"][1], 0.003)
    except Exception as e:
        bad.append(f"egfr_lean_mass.json: {e}")
    return dict(checks=chk, n_checks=len(chk), n_failed=len([c for c in chk if not c["ok"]]) + len(
        [b for b in bad if ".json" in b]), failed=[c["name"] for c in chk if not c["ok"]] + [b for b in bad if ".json" in b],
        max_abs_diff_HR=float(max([c["abs_diff"] for c in chk
                                   if not any(s in c["name"] for s in ("pct", "share", "corr", "n_dxa", "deaths", "r_hat", "ci_"))
                                   and not c["name"].endswith(".n")]
                                  or [0])),
        all_reproduced=bool(len(bad) == 0))


# main
def main():
    say("=" * 90)
    say("Survey-weighted sensitivity: eGFR discordance (two-rung, decomposition, DXA lean mass)")
    say("=" * 90)
    g, dxa = build()
    say(f"cohort before weights: n = {len(g):,}  deaths = {int(g.event.sum()):,}")
    wc = {}
    for lab, col in (("MEC (primary)", "w_mec"), ("cystatin subsample (secondary)", "w_cys")):
        c = g[col]
        wc[col] = dict(label=lab, n_missing=int(c.isna().sum()), n_zero=int((c == 0).sum()),
                       n_negative=int((c < 0).sum()), n_usable=int((c > 0).sum()),
                       by_cycle={k: dict(n=int((g.cycle == k).sum()), n_usable=int(((g.cycle == k) & (c > 0)).sum()),
                                         sum_w=float(c[(g.cycle == k) & (c > 0)].sum()))
                                 for k in ("A", "B", "C")})
        say(f"weights {lab}: missing {wc[col]['n_missing']}, zero {wc[col]['n_zero']}, usable {wc[col]['n_usable']}")
        for k, v in wc[col]["by_cycle"].items():
            say(f"    cycle {k}: n {v['n']:,}, usable {v['n_usable']:,}, sum of weights {v['sum_w']:,.0f}")
    say(f"WTMEC4YR present in {int(g.WTMEC4YR.notna().sum()):,} rows; fallback WTMEC2YR/2 used for "
        f"{int((g.cycle.isin(['A', 'B']) & g.WTMEC4YR.isna()).sum())} rows in cycles A-B")
    say(f"PSU/stratum missing: {int(g.psu.isna().sum())} / {int(g.SDMVSTRA.isna().sum())}")

    un, d_un, _ = analyse(g, dxa, None, B_BOOT, "UNWEIGHTED (same machinery as the egfr scripts)")
    rep = reproduce(un)
    say(f"\nCOMPARISON with the unweighted scripts: {rep['n_checks']} comparisons, "
        f"{rep['n_failed']} outside tolerance; max |HR difference| = {rep['max_abs_diff_HR']:.4f}")
    for c in rep["checks"]:
        if not c["ok"]:
            say(f"   OUTSIDE TOLERANCE: {c['name']}  here {c['new']:.4f}  unweighted script {c['old']:.4f}")
    for b_ in rep["failed"]:
        if ".json" in b_:
            say(f"   COULD NOT COMPARE: {b_}")
    we, d_w, _ = analyse(g, dxa, "w_mec", B_BOOT, "WEIGHTED, NHANES MEC examination weights (primary)")
    wy, _, _ = analyse(g, dxa, "w_cys", 0, "WEIGHTED, cystatin C subsample weights (secondary, no bootstrap)")
    val = validate(d_un, d_w)
    say("\nVALIDATION of the Cox implementation: " + json.dumps(val, default=float))

    # checks
    crit = {}

    def lows(res, key, boot=True):
        iv = res["intervals"][key]
        L = [iv["sandwich"]["ci"][0], iv["design"]["ci"][0]]
        if boot and "bootstrap" in res:
            L.append(res["bootstrap"][key]["ci"][0])
        return L
    for tag, res in (("primary_MEC_weights", we), ("secondary_cystatin_weights", wy)):
        c = {}
        # (i)
        gl = {sp: lows(res, f"{sp}.gap") for sp in ("basic", "conf")}
        c["i_gap_lower_bounds"] = gl
        c["i_gap_includes_1"] = bool(any(x <= 1 for v in gl.values() for x in v))
        # (ii)
        keys = {sp: [f"{sp}.theta@{r:.4f}" for r in GRID] + [f"{sp}.theta@rhat"] for sp in ("basic", "conf")}
        minlow = {}
        for sp, ks in keys.items():
            minlow[sp] = dict(
                sandwich=min(res["intervals"][k]["sandwich"]["ci"][0] for k in ks),
                design=min(res["intervals"][k]["design"]["ci"][0] for k in ks))
            if "bootstrap" in res:
                minlow[sp]["bootstrap"] = min(res["bootstrap"][k]["ci"][0] for k in ks)
        c["ii_min_lower_bound_over_r_0.25_to_4"] = minlow
        c["ii_two_rung_includes_1"] = bool(any(x <= 1 for v in minlow.values() for x in v.values()))
        # (iii)
        x = res["dxa"]
        c["iii_net_removed_pct_vs_height_control"] = x["net_of_control"]
        c["iii_lean_adjusted_two_rung_ci"] = x["lean_change"]["two_rung_with_lean_ci"]
        c["iii_lean_removes_materially"] = bool(x["net_of_control"] > 25 or
                                               x["lean_change"]["two_rung_with_lean_ci"][0] <= 1)
        # (iv)
        ordu = {n: order_of(un["point"], n) for n in ("two_rung", "combined_equation")}
        ordw = {n: order_of(res["point"], n) for n in ("two_rung", "combined_equation")}
        c["iv_unweighted_order"] = {n: list(v) for n, v in ordu.items()}
        c["iv_weighted_order"] = {n: list(v) for n, v in ordw.items()}
        c["iv_order_changes"] = bool(any(ordu[n] != ordw[n] for n in ordu))
        if "_boot_orders" in res:
            c["iv_share_of_bootstrap_replicates_with_unweighted_order"] = {
                n: float(np.mean([tuple(o) == ordu[n] for o in res["_boot_orders"][n]])) for n in ordu}
        c["any_conclusion_changes"] = bool(c["i_gap_includes_1"] or c["ii_two_rung_includes_1"]
                                           or c["iii_lean_removes_materially"] or c["iv_order_changes"])
        crit[tag] = c
        say(f"\nChecks ({tag}); True means the weighted answer differs")
        say(f"  (i)   gap includes 1:               {c['i_gap_includes_1']}   lower bounds {json.dumps(gl, default=float)}")
        say(f"  (ii)  two-rung includes 1, r .25-4: {c['ii_two_rung_includes_1']}   min lower bounds {json.dumps(minlow, default=float)}")
        say(f"  (iii) lean mass removes materially: {c['iii_lean_removes_materially']}   net removed {x['net_of_control']:+.1f}% ; lean-adjusted CI {c['iii_lean_adjusted_two_rung_ci']}")
        say(f"  (iv)  share ordering changes:       {c['iv_order_changes']}   unweighted {c['iv_unweighted_order']} weighted {c['iv_weighted_order']}")
    for r in (un, we, wy):
        r.pop("_boot_orders", None) if r is not un else None

    out = dict(
        description="Survey-weighted sensitivity analysis; see script docstring. HRs are per -1 SD of discordance.",
        method=dict(cox="own weighted Breslow partial likelihood (statsmodels PHReg has no weights; lifelines uses "
                        "Efron ties and gives no per-person influence for the two-rung combinations)",
                    variance="robust sandwich (primary), design-based PSU linearisation, 200-replicate person bootstrap",
                    bootstrap_replicates=B_BOOT, seed=SEED,
                    weights="w_mec = WTMEC4YR*2/3 (cycles A,B), WTMEC2YR/3 (cycle C); w_cys = WTSSCB4Y*2/3, WTSSCB2Y/3"),
        weight_checks=wc, validation=val, reproduction=rep,
        unweighted=un, weighted_MEC=we, weighted_cystatin_subsample=wy, criteria=crit)
    out["unweighted"].pop("_boot_orders", None); out["weighted_MEC"].pop("_boot_orders", None)
    os.makedirs("results", exist_ok=True)
    jp = os.path.join("results", "egfr_weighted_sensitivity.json")
    json.dump(out, open(jp, "w"), indent=1, default=float)
    say(f"\nwrote {os.path.normpath(jp)}")
    open(os.path.join("results", "egfr_weighted_sensitivity.log"), "w", encoding="utf-8").write(
        "\n".join(LOG))


if __name__ == "__main__":
    main()
