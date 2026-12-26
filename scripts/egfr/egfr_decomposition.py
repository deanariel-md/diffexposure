"""eGFR discordance with the non-GFR determinants added, and the split of the log hazard ratio.

The error-variance ratio is the cross-sectional ratio of the full cohort, given age and sex, and it is
held at that value in every model, so that adding covariates does not change the weights."""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import two_rung_lib as trl  # noqa: E402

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


def egfr_cr_cys(scr, scys, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.219, -0.144)
    return (
        135
        * np.minimum(scr / k, 1) ** a
        * np.maximum(scr / k, 1) ** (-0.544)
        * np.minimum(scys / 0.8, 1) ** (-0.323)
        * np.maximum(scys / 0.8, 1) ** (-0.778)
        * 0.9961**age
        * np.where(female, 0.963, 1.0)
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
d = (
    demo.merge(cr, on="SEQN", how="inner")
    .merge(cys, on="SEQN", how="inner")
    .merge(mort, on="SEQN", how="inner")
)
d = d[(d.eligstat == 1) & d.mortstat.notna() & d.permth_exm.notna()]
d = d.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
d = d[(d.RIDAGEYR >= 18) & (d.SCR > 0.1) & (d.SSCYST > 0.1)]
EXTRA = []
d = d.merge(
    stack(("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["SEQN", "BMXBMI", "BMXWAIST"]),
    on="SEQN",
    how="left",
)
EXTRA += ["BMXBMI", "BMXWAIST"]
d = d.merge(
    stack(("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["SEQN", "LBXCRP"]), on="SEQN", how="left"
)
d["log_crp"] = np.log(d.LBXCRP.clip(lower=0.01))
EXTRA += ["log_crp"]
d = d.merge(
    stack(("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SEQN", "SMQ020", "SMQ040"]),
    on="SEQN",
    how="left",
)
d["ever_smoke"] = (d.SMQ020 == 1).astype(float)
d["now_smoke"] = d.SMQ040.isin([1, 2]).astype(float)
EXTRA += ["ever_smoke", "now_smoke"]
d = d.merge(stack(("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["SEQN", "DIQ010"]), on="SEQN", how="left")
d["diabetes_dx"] = (d.DIQ010 == 1).astype(float)
EXTRA += ["diabetes_dx"]
fem = (d.RIAGENDR == 2).to_numpy()
ag = d.RIDAGEYR.to_numpy(float)
d["egfr_cr"] = egfr_cr(d.SCR.to_numpy(float), ag, fem)
d["egfr_cys"] = egfr_cys(d.SSCYST.to_numpy(float), ag, fem)
d["egfr_both"] = egfr_cr_cys(d.SCR.to_numpy(float), d.SSCYST.to_numpy(float), ag, fem)
d["age"] = ag
d["age2"] = ag**2
d["female"] = fem.astype(float)
d["time"] = d.permth_exm.astype(float)
d["event"] = d.mortstat.astype(int)
d = d[d.time > 0]
disc = d.egfr_cys - d.egfr_cr
d["expo"] = (-(disc - disc.mean()) / disc.std()).to_numpy(float)
cc = d.dropna(subset=EXTRA).copy()


def _resid(cols, y):
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


BASE = ["age", "age2", "female"]


def _ratio(df, cols):
    a, c = (_resid([df[k] for k in cols], df.egfr_cr), _resid([df[k] for k in cols], df.egfr_cys))
    v1, v2 = (float(a.var(ddof=1)), float(c.var(ddof=1)))
    cv = float(np.cov(a, c, ddof=1)[0, 1])
    return (v1 - cv) / (v2 - cv)


r_hat = _ratio(d, BASE)


def b(df, cols):
    mod = PHReg(df["time"].to_numpy(), df[cols].to_numpy(float), status=df["event"].to_numpy())
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    return float(m.params[0])


A = b(cc, ["expo"] + BASE + ["egfr_cr"])
B_comb = b(cc, ["expo"] + BASE + ["egfr_both"])
B_two = (b(cc, ["expo"] + BASE + ["egfr_cr"]) + r_hat * b(cc, ["expo"] + BASE + ["egfr_cys"])) / (
    1 + r_hat
)
C_comb = b(cc, ["expo"] + BASE + EXTRA + ["egfr_both"])
C_two = (
    b(cc, ["expo"] + BASE + EXTRA + ["egfr_cr"])
    + r_hat * b(cc, ["expo"] + BASE + EXTRA + ["egfr_cys"])
) / (1 + r_hat)
out = dict(
    n=int(len(cc)),
    deaths=int(cc.event.sum()),
    r_hat=round(float(r_hat), 3),
)
for name, Bx, Cx in (("combined_equation", B_comb, C_comb), ("two_rung", B_two, C_two)):
    art = (A - Bx) / A * 100
    conf = (Bx - Cx) / A * 100
    surv = Cx / A * 100
    out[name] = dict(
        published_HR=round(float(np.exp(A)), 3),
        fixed_HR=round(float(np.exp(Bx)), 3),
        final_HR=round(float(np.exp(Cx)), 3),
        pct_artefact=round(float(art), 1),
        pct_confounding=round(float(conf), 1),
        pct_surviving=round(float(surv), 1),
    )
f1, f2 = (trl.rung(cc, ["expo"] + BASE + EXTRA + [p])[:2] for p in ("egfr_cr", "egfr_cys"))
final = trl.combine(f1[0], f1[1], f2[0], f2[1], r_hat, None)
out["two_rung"]["final_ci"] = [
    round(float(np.exp(final["theta"] + s * 1.96 * final["se"])), 3) for s in (-1, 1)
]
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/egfr_decomposition.json", "w"), indent=1)
