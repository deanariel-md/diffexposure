"""Occult hypoxaemia and in-hospital death in BOLD, by the measurement adjusted for."""
import json
import os
import sys

import numpy as np
import pandas as pd

Z = 1.959963984540054
SAO2_CUT = 88.0
SPO2_CUT = 88.0
N_DRAWS = 100

COVARIATES = {
    "age": "admission_age",
    "comorbidity_score": "comorbidity_score_value",
    "sofa_overall": "sofa_past_overall_24hr",
    "sofa_cardiovascular": "sofa_past_cardiovascular_24hr",
    "lactate": "bmp_lactate",
    "creatinine": "bmp_creatinine",
    "bun": "bmp_bun",
    "anion_gap": "bmp_aniongap",
    "bicarbonate": "bmp_bicarbonate",
}
NORMAL_RANGE = {
    "lactate": (0.5, 2.0),
    "creatinine": (0.6, 1.2),
    "bun": (7.0, 20.0),
    "anion_gap": (8.0, 12.0),
    "bicarbonate": (22.0, 28.0),
}
SOFA_NONRESPIRATORY = [
    "sofa_past_coagulation_24hr",
    "sofa_past_liver_24hr",
    "sofa_past_cardiovascular_24hr",
    "sofa_past_cns_24hr",
    "sofa_past_renal_24hr",
]
ADJUST = list(COVARIATES)


def load(path):
    raw = pd.read_csv(path, low_memory=False)

    def num(c):
        return pd.to_numeric(raw[c], errors="coerce")

    d = pd.DataFrame({k: num(c) for k, c in COVARIATES.items()})
    for k in d:
        lo_hi = NORMAL_RANGE.get(k)
        d[k] = d[k].fillna((lo_hi[0] + lo_hi[1]) / 2.0 if lo_hi else d[k].median())
    overall = num("sofa_past_overall_24hr").fillna(0)
    others = sum(num(c).fillna(0) for c in SOFA_NONRESPIRATORY)
    d["sofa_respiratory"] = (overall - others).clip(lower=0)
    d["sofa_overall_minus_respiratory"] = d["sofa_overall"] - d["sofa_respiratory"]
    d["sao2"] = num("SaO2")
    d["spo2"] = num("SpO2")
    d["y"] = num("in_hospital_mortality")
    d["lag"] = num("delta_SpO2")
    d["pid"] = raw["unique_subject_id"].to_numpy()
    d["source"] = raw["source_db"].astype(str).to_numpy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["sao2", "spo2", "y"])
    d["D"] = d.spo2 - d.sao2
    d["exposed"] = ((d.spo2 >= SPO2_CUT) & (d.sao2 < SAO2_CUT)).astype(int)
    d["o2_mean"] = (d.sao2 + d.spo2) / 2.0
    return d


def logit_fit(X, y, tol=1e-10, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1.0 / (1.0 + np.exp(-(X @ b)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    return b, p, np.linalg.inv(H)


def design(df, polys, adjust, exposure="exposed", degree=3):
    cols = [exposure] + [c for c in adjust if df[c].nunique() > 1]
    M = [np.ones(len(df))] + [df[c].to_numpy(float) for c in cols]
    for name in polys:
        v = df[name].to_numpy(float)
        z = (v - v.mean()) / v.std()
        M += [z**k for k in range(1, degree + 1)]
    return np.column_stack(M)


def fit(df, polys=(), adjust=ADJUST, cluster=False, **kw):
    X = design(df, polys, adjust, **kw)
    y = df["y"].to_numpy(float)
    b, p, Hinv = logit_fit(X, y)
    se = float(np.sqrt(Hinv[1, 1]))
    res = {
        "OR": float(np.exp(b[1])),
        "ci": [float(np.exp(b[1] - Z * se)), float(np.exp(b[1] + Z * se))],
        "n": int(len(df)),
    }
    if cluster:
        S = X * (y - p)[:, None]
        Sg = pd.DataFrame(S).groupby(df["pid"].to_numpy()).sum().to_numpy()
        G, N, K = Sg.shape[0], X.shape[0], X.shape[1]
        V = Hinv @ (Sg.T @ Sg * (G / (G - 1)) * ((N - 1) / (N - K))) @ Hinv
        se_c = float(np.sqrt(V[1, 1]))
        res["ci_patient_clustered"] = [
            float(np.exp(b[1] - Z * se_c)),
            float(np.exp(b[1] + Z * se_c)),
        ]
    return res


RUNGS = {
    "unadjusted": (),
    "adjusted_spo2": ("spo2",),
    "adjusted_both": ("sao2", "spo2"),
    "adjusted_mean": ("o2_mean",),
    "adjusted_sao2": ("sao2",),
}
MAIN_RUNGS = ("unadjusted", "adjusted_spo2", "adjusted_sao2")

d = load(sys.argv[1])
ex, rest = d[d.exposed == 1], d[d.exposed == 0]
k = d.groupby("pid").pid.transform("size")
out = {
    "cohort": {
        "n": int(len(d)),
        "deaths": int(d.y.sum()),
        "exposed": int(d.exposed.sum()),
        "exposed_prevalence": float(d.exposed.mean()),
        "patients": int(d.pid.nunique()),
        "patients_with_repeat_admissions": int(d.loc[k > 1, "pid"].nunique()),
        "pairs_from_repeat_patients": int((k > 1).sum()),
        "max_pairing_lag_min": float(d.lag.abs().max()),
        "exposed_fraction_gap_over_15": float((ex.D > 15).mean()),
    },
    "means": {
        v: {"exposed": float(ex[v].mean()), "unexposed": float(rest[v].mean())}
        for v in ("sao2", "lactate", "bun", "creatinine", "sofa_respiratory")
    },
    "by_source": {
        s: {
            "pairs": int((d.source == s).sum()),
            "pct_of_pairs": float(100 * (d.source == s).mean()),
            "exposed": int(d.loc[d.source == s, "exposed"].sum()),
        }
        for s in sorted(d.source.unique())
    },
}

out["ladder"] = {r: fit(d, p, cluster=True) for r, p in RUNGS.items()}
out["ladder_fold_range"] = out["ladder"]["unadjusted"]["OR"] / out["ladder"]["adjusted_sao2"]["OR"]

# The same disagreement as a continuous difference, oximeter minus blood gas, per standard deviation.
CONTINUOUS = {"unadjusted": (), "adjusted_spo2": ("spo2",), "adjusted_mean": ("o2_mean",),
              "adjusted_sao2": ("sao2",)}
d["difference"] = (d.D - d.D.mean()) / d.D.std()
near = d[(d.sao2 >= 70) & (d.D.abs() <= 15)]
out["continuous_difference"] = {
    "sd_percentage_points": float(d.D.std()),
    "linear": {r: fit(d, p, cluster=True, exposure="difference", degree=1) for r, p in CONTINUOUS.items()},
    "cubic": {r: fit(d, p, cluster=True, exposure="difference") for r, p in CONTINUOUS.items()},
    "sao2_at_least_70_and_difference_at_most_15": {
        r: fit(near, p, cluster=True, exposure="difference", degree=1) for r, p in CONTINUOUS.items()},
}

out["restrictions_adjusted_sao2"] = {
    "gap_at_most_8": fit(d[d.D.abs() <= 8], ("sao2",)),
    "pairing_lag_at_most_2_min": fit(d[d.lag.abs() <= 2], ("sao2",)),
}

bands = {
    f"{lo}-{hi}": fit(d[(d.sao2 >= lo) & (d.sao2 < hi)])
    for lo, hi in ((70, 80), (80, 84), (84, 86), (86, 88))
}
out["within_sao2_bands"] = {
    "by_band": bands,
    "average_weighted_by_pairs": float(
        np.average([b["OR"] for b in bands.values()], weights=[b["n"] for b in bands.values()])
    ),
}

draws = {r: [] for r in MAIN_RUNGS}
for s in range(N_DRAWS):
    rng = np.random.default_rng(20261109 + s)
    sub = d.assign(_u=rng.random(len(d))).sort_values("_u").drop_duplicates("pid")
    for r in MAIN_RUNGS:
        draws[r].append(fit(sub, RUNGS[r])["OR"])
out["one_admission_per_patient"] = {
    r: {
        "OR_median": float(np.median(v)),
        "OR_min": float(np.min(v)),
        "OR_max": float(np.max(v)),
    }
    for r, v in draws.items()
}

adjust_nonresp = ["sofa_overall_minus_respiratory" if c == "sofa_overall" else c for c in ADJUST]
out["sofa_without_respiratory_component"] = {
    r: fit(d, RUNGS[r], adjust=adjust_nonresp) for r in MAIN_RUNGS
}

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/occult_hypoxaemia_ladder.json", "w"), indent=1)
