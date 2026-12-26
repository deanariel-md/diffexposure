"""Error variances of arterial and oximeter saturation in BOLD, overall and by saturation band."""
import json, os, sys
import numpy as np, pandas as pd

B = 1000
SEED = 20260924


PATH = sys.argv[1]
SID, AID = ("unique_subject_id", "unique_hospital_admission_id")
d = pd.read_csv(
    PATH, usecols=[SID, AID, "source_db", "SaO2", "SpO2", "in_hospital_mortality"], low_memory=False
)
d = d.dropna(subset=["SaO2", "SpO2"])
d = d[(d.SaO2 > 20) & (d.SaO2 <= 100) & (d.SpO2 > 20) & (d.SpO2 <= 100)].reset_index(drop=True)
one_per_adm = bool(d[AID].nunique() == len(d))
out = {
    "n_pairs": int(len(d)),
    "n_admissions": int(d[AID].nunique()),
    "n_subjects": int(d[SID].nunique()),
    "one_pair_per_admission": one_per_adm,
    "by_source": {k: int(v) for k, v in d.source_db.value_counts().items()},
}


def classical(df, label):
    a, p = (df.SaO2.to_numpy(float), df.SpO2.to_numpy(float))
    cov = float(np.cov(a, p, ddof=1)[0, 1])
    sa, sp = (float(a.var(ddof=1)) - cov, float(p.var(ddof=1)) - cov)
    ok = sa > 0 and sp > 0
    return dict(
        n=int(len(df)),
        tau2=round(cov, 4),
        s_a2=round(sa, 4),
        s_p2=round(sp, 4),
        valid=bool(ok),
        ratio=round(sa / sp, 4) if ok else None,
    )


cl = {"all": classical(d, "all pairs")}
cl["analysis_frame"] = classical(d.dropna(subset=["in_hospital_mortality"]), "with mortality")
for lo, hi in ((70, 90), (90, 95), (95, 101)):
    sub = d[(d.SaO2 >= lo) & (d.SaO2 < hi)]
    if len(sub) > 500:
        cl["SaO2_{}_{}".format(lo, hi)] = classical(sub, "SaO2 in [{}, {})".format(lo, hi))
out["classical"] = cl
k = d.groupby(SID).SaO2.transform("size")
R = d[k >= 2].copy()
R["D"] = R.SaO2 - R.SpO2
g = R.groupby(SID)
P = pd.DataFrame(
    {
        "k": g.size(),
        "ss_a": g.SaO2.apply(lambda s: float(((s - s.mean()) ** 2).sum())),
        "ss_p": g.SpO2.apply(lambda s: float(((s - s.mean()) ** 2).sum())),
        "ss_d": g.D.apply(lambda s: float(((s - s.mean()) ** 2).sum())),
        "mean_a": g.SaO2.mean(),
        "src": g.source_db.first(),
    }
)
P["df"] = P.k - 1
out["repeat"] = {
    "n_patients": int(len(P)),
    "n_pairs": int(P.k.sum()),
    "df": int(P.df.sum()),
    "admissions_per_patient": {
        str(int(a)): int(b) for a, b in P.k.value_counts().sort_index().items()
    },
    "by_source": {k_: int(v) for k_, v in P.src.value_counts().items()},
}


def solve(ss_a, ss_p, ss_d, df):
    Wa, Wp, Wd = (ss_a / df, ss_p / df, ss_d / df)
    V = (Wa + Wp - Wd) / 2
    return (Wa - V, Wp - V, V)


def components(Q, label, rng):
    if len(Q) < 60:
        return None
    s = Q[["ss_a", "ss_p", "ss_d", "df"]].to_numpy(float)
    sa, sp, V = solve(*s.sum(0))
    idx = rng.integers(0, len(Q), size=(B, len(Q)))
    bs = s[idx].sum(1)
    bsa, bsp, bV = solve(bs[:, 0], bs[:, 1], bs[:, 2], bs[:, 3])
    ok = sa > 0 and sp > 0
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    pos = bsp > 0
    rr = bsa[pos] / bsp[pos]
    r = dict(
        n_patients=int(len(Q)),
        n_pairs=int(Q.k.sum()),
        s_a2=round(float(sa), 4),
        s_p2=round(float(sp), 4),
        drift_var=round(float(V), 4),
        valid=bool(ok),
        s_a2_ci=ci(bsa),
        s_p2_ci=ci(bsp),
        drift_ci=ci(bV),
        share_boot_s_p2_nonpositive=round(float(1 - pos.mean()), 3),
        ratio_sa2_sp2=round(float(sa / sp), 4) if ok else None,
        ratio_ci=(
            [round(float(np.percentile(rr, 2.5)), 3), round(float(np.percentile(rr, 97.5)), 3)]
            if pos.mean() > 0.975
            else None
        ),
    )
    return r


rng = np.random.default_rng(SEED)
rep = {"all": components(P, "all patients", rng)}
rep["eicu"] = components(P[P.src == "eicu"], "eICU patients", rng)
rep["mimic"] = components(P[P.src != "eicu"], "MIMIC patients", rng)
rep["two_admissions_only"] = components(P[P.k == 2], "exactly two admissions", rng)
out["replicate"] = {k_: v for k_, v in rep.items() if v}
lev = {}
for lo, hi in ((70, 90), (90, 95), (95, 98), (98, 101)):
    r = components(P[(P.mean_a >= lo) & (P.mean_a < hi)], "[{}, {})".format(lo, hi), rng)
    if r:
        r["r_ratio"] = r["ratio_sa2_sp2"]
        lev["{}_{}".format(lo, hi)] = r
out["by_level"] = lev
rr = {k_: v["r_ratio"] for k_, v in lev.items() if v.get("r_ratio") and v.get("ratio_ci")}
out["r_by_band"] = rr
if len(rr) > 1:
    out["r_fold_range"] = round(max(rr.values()) / min(rr.values()), 1)
best, cla = (rep["all"], cl["analysis_frame"])
if best and best["valid"] and cla["valid"]:
    fr = cl["analysis_frame"]
    out["comparison"] = dict(
        ratio_cross=fr["ratio"],
        ratio_replicate=best["ratio_sa2_sp2"],
        fold=round(best["ratio_sa2_sp2"] / fr["ratio"], 3),
    )
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/occult_hypoxaemia_error_variances.json", "w"), indent=1)
