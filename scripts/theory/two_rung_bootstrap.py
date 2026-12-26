"""Bootstrap standard errors for the combined estimate on both NHANES applications."""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg

D = sys.argv[1] if len(sys.argv) > 1 else "."
REPS = 300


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


def coef(time, event, X):
    mod = PHReg(time, X, status=event)
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    return float(m.params[0])


def bootstrap(name, d, cols_lo, cols_hi, r_fixed, reps=REPS):
    rng = np.random.default_rng(7)
    t, e = (d["time"].to_numpy(), d["event"].to_numpy())
    Xl, Xh = (d[cols_lo].to_numpy(float), d[cols_hi].to_numpy(float))
    b_lo, b_hi = (coef(t, e, Xl), coef(t, e, Xh))
    th = (b_lo + r_fixed * b_hi) / (1 + r_fixed)
    n = len(d)
    L, H, T = ([], [], [])
    for i in range(reps):
        idx = rng.integers(0, n, n)
        try:
            bl = coef(t[idx], e[idx], Xl[idx])
            bh = coef(t[idx], e[idx], Xh[idx])
        except Exception:
            continue
        L.append(bl)
        H.append(bh)
        T.append((bl + r_fixed * bh) / (1 + r_fixed))
    L, H, T = (np.array(L), np.array(H), np.array(T))
    rho = float(np.corrcoef(L, H)[0, 1])
    naive_se = float(
        np.hypot(np.std(L, ddof=1) / (1 + r_fixed), r_fixed * np.std(H, ddof=1) / (1 + r_fixed))
    )
    boot_se = float(np.std(T, ddof=1))
    ci = [float(np.percentile(T, 2.5)), float(np.percentile(T, 97.5))]
    excl = ci[0] > 0 or ci[1] < 0
    return dict(
        rung_A=round(float(np.exp(b_lo)), 3),
        rung_B=round(float(np.exp(b_hi)), 3),
        theta_HR=round(float(np.exp(th)), 3),
        ci_HR=[round(float(np.exp(ci[0])), 3), round(float(np.exp(ci[1])), 3)],
        corr_rungs=round(rho, 3),
        boot_se=round(boot_se, 4),
        naive_se=round(naive_se, 4),
        se_ratio=round(boot_se / naive_se, 3),
        excludes_null=bool(excl),
        reps=int(len(T)),
    )


out = {}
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
g = g[g.time > 0]
disc = g.egfr_cys - g.egfr_cr
g["expo"] = (-(disc - disc.mean()) / disc.std()).to_numpy(float)


def _resid(cols, y):
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


_Zg = [g.age, g.age2, g.female]
_crg, _cysg = (_resid(_Zg, g.egfr_cr), _resid(_Zg, g.egfr_cys))
v_cr, v_cys = (float(_crg.var(ddof=1)), float(_cysg.var(ddof=1)))
cov = float(np.cov(_crg, _cysg, ddof=1)[0, 1])
r_egfr = (v_cr - cov) / (v_cys - cov)
out["egfr"] = bootstrap(
    "eGFR discordance",
    g,
    ["expo", "age", "age2", "female", "egfr_cr"],
    ["expo", "age", "age2", "female", "egfr_cys"],
    r_egfr,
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
for c, nm in ((b.BPXSY1, "M1"), (b.BPXSY2, "M2")):
    for k in (1, 2, 3):
        b[f"{nm}_p{k}"] = c.astype(float) ** k
out["bp_placebo"] = bootstrap(
    "BP placebo",
    b,
    ["expo", "age", "age2", "female", "M1_p1", "M1_p2", "M1_p3"],
    ["expo", "age", "age2", "female", "M2_p1", "M2_p2", "M2_p3"],
    1.0,
)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/two_rung_bootstrap.json", "w"), indent=1)
