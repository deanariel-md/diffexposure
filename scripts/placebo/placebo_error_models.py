#!/usr/bin/env python3
r"""The blood pressure negative control under every error model the three readings do not reject.

    python scripts/placebo/placebo_error_models.py <nhanes_dir> <nhanes3_dir> [n_sim]

The paper's results use n_sim = 1000.

The combined estimate needs the error-variance ratio r. The covariances between pairs of the
three readings are unequal in both surveys, which the simple replicate model does not allow, so
this script shows how much the choice of error model matters, in two parts.

PART 1, observed. In each survey, the combined estimate and its interval across the whole range
of r, with the four data-derived ratios marked (replicate, proportional settling, cross-sectional
identity, equal weights), and the value of r above which the interval includes 1.

PART 2, simulation under a true null. Two structural models reproduce the observed covariance
matrix of the three readings (given age, age squared and sex):
  C  "shared component": M_j = L + e_j, with errors in readings 1 and 2 sharing a component of
     covariance omega = cov12 - tau^2 (an alerting reaction that has faded by reading 3), and
     tau^2 = (cov13 + cov23)/2. Fits cov12 exactly and cov13, cov23 to within their difference.
  A  "proportional settling": M_j = c_j L + e_j, independent errors. Six parameters, six moments,
     an exact fit.
Under each, the hazard depends on L alone (no effect of the difference), b is calibrated so the
expected gap between the two adjusted estimates equals the observed gap, and the death fraction matches the survey.
Each simulated survey has the real sample size. Estimators: no adjustment, each adjusted estimate, and the
combined estimate at the replicate ratio (estimated in each simulated survey, with its own
uncertainty), at equal weights, at the proportional ratio, and at the ratio that is correct for
the model (the oracle: (s1^2 - omega)/(s2^2 - omega) under C, c2 s1^2/(c1 s2^2) under A).

Aggregate output only. Writes results/placebo_error_models.json."""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "lib"), os.path.join(_HERE, "..", "placebo")]
import two_rung_lib as L
import nhanes3_placebo as n3

SEED = 20261215


# data
def load_n3(N3D):
    ex = n3.load_exam(os.path.join(N3D, "exam.dat"))
    mo = n3.load_mortality(os.path.join(N3D, "NHANES_III_MORT_2019_PUBLIC.dat"))
    d = ex.merge(mo, on="SEQN")
    d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)].dropna(subset=n3.BP_VARS + ["permth_exm"])
    d = d[d.permth_exm > 0].reset_index(drop=True)
    d["m1"], d["m2"], d["m3"] = (d[c].astype(float) for c in n3.BP_VARS)
    d["age"] = d.HSAGEIR.astype(float); d["age2"] = d.age ** 2; d["sex"] = (d.HSSEX == 1).astype(float)
    d["time"] = d.permth_exm.astype(float); d["event"] = d.mortstat.astype(int)
    return d


def load_9904(ND):
    L.D = ND
    demo = L.stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR"])
    mort = pd.concat([L.read_mort(f"NHANES_{y}_MORT_2019_PUBLIC.dat")
                      for y in ("1999_2000", "2001_2002", "2003_2004")], ignore_index=True)
    for c in ("eligstat", "mortstat", "permth_exm"):
        mort[c] = pd.to_numeric(mort[c], errors="coerce")
    S = ["BPXSY1", "BPXSY2", "BPXSY3"]
    b = demo.merge(L.stack(("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"), ["SEQN"] + S), on="SEQN").merge(mort, on="SEQN")
    b = b[(b.eligstat == 1) & b.mortstat.notna() & b.permth_exm.notna()].dropna(subset=S + ["RIDAGEYR", "RIAGENDR"])
    b = b[(b.RIDAGEYR >= 18) & (b[S] > 50).all(axis=1) & (b.permth_exm > 0)].reset_index(drop=True)
    b["m1"], b["m2"], b["m3"] = (b[c].astype(float) for c in S)
    b["age"] = b.RIDAGEYR.astype(float); b["age2"] = b.age ** 2; b["sex"] = (b.RIAGENDR == 2).astype(float)
    b["time"] = b.permth_exm.astype(float); b["event"] = b.mortstat.astype(int)
    return b


# part 1
def prop_ratio(C):
    """Error-variance ratio s1^2/s2^2 under proportional loadings, exactly the 'proportional' r of
    gap_and_error_models.cov_tests and of the paper. (The ratio that is correct under that model
    also carries the loading, c2 s1^2/(c1 s2^2); the simulation's oracle uses that one.)"""
    return (C[0, 0] - C[0, 1] * C[0, 2] / C[1, 2]) / (C[1, 1] - C[0, 1] * C[1, 2] / C[0, 2])


def observed(d, powers):
    cov = ["age", "age2", "sex"]
    d = d.copy()
    d["expo"] = (d.m2 - d.m1) / (d.m2 - d.m1).std()
    for nm in ("m1", "m2"):
        z = (d[nm] - d[nm].mean()) / d[nm].std()
        for k in powers:
            d[f"{nm}_{k}"] = z ** k
    b1, p1, _ = L.rung(d, ["expo"] + cov + [f"m1_{k}" for k in powers])
    b2, p2, _ = L.rung(d, ["expo"] + cov + [f"m2_{k}" for k in powers])
    R = d[["m1", "m2", "m3"]].to_numpy(float)
    Rz = np.column_stack([L._resid([d[c] for c in cov], R[:, j]) for j in range(3)])
    # raw-reading ratios, as in gap_and_error_models.py and the paper; residualised ones alongside
    r_rep, rho_rep, _ = L.replicate_ratio(R[:, 0], R[:, 1], R[:, 2])
    r_rep_z, rho_rep_z, _ = L.replicate_ratio(Rz[:, 0], Rz[:, 1], Rz[:, 2])
    r_prop = prop_ratio(np.cov(R.T))
    r_prop_z = prop_ratio(np.cov(Rz.T))
    r_id, rho_id, _, _ = L.ratio_and_influence(Rz[:, 0], Rz[:, 1])

    def at(r, rho=None):
        c = L.combine(b1, p1, b2, p2, r, rho)
        return dict(r=float(r), HR=float(np.exp(c["theta"])), ci=[float(np.exp(c["lo"])), float(np.exp(c["hi"]))])

    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 401))
    lows = np.array([np.exp(L.combine(b1, p1, b2, p2, r, None)["lo"]) for r in grid])
    cross = grid[np.argmax(lows < 1)] if (lows < 1).any() and lows[0] >= 1 else None
    return dict(n=int(len(d)), deaths=int(d.event.sum()),
                rung1=float(np.exp(b1)), rung2=float(np.exp(b2)),
                replicate=at(r_rep, rho_rep), replicate_given_covariates=at(r_rep_z, rho_rep_z),
                proportional=at(r_prop), proportional_given_covariates=at(r_prop_z),
                identity_given_covariates=at(r_id, rho_id), equal=at(1.0), sweep={f"{r:g}": at(r) for r in (0.25, 0.5, 1, 1.5, 2, 3, 4)},
                r_where_interval_reaches_1=None if cross is None else float(cross))


def moments(d):
    cov = ["age", "age2", "sex"]
    R = d[["m1", "m2", "m3"]].to_numpy(float)
    Rz = np.column_stack([L._resid([d[c] for c in cov], R[:, j]) for j in range(3)])
    return np.cov(Rz.T)


# part 2
def models(S):
    """Parameters of the two structural models that reproduce the covariance matrix S."""
    v, c12, c13, c23 = np.diag(S), S[0, 1], S[0, 2], S[1, 2]
    tau2 = (c13 + c23) / 2
    om = c12 - tau2
    C = dict(kind="C", tau2=tau2, c=np.ones(3), err=np.array([[v[0] - tau2, om, 0], [om, v[1] - tau2, 0],
                                                             [0, 0, v[2] - tau2]]))
    C["r_oracle"] = (C["err"][0, 0] - om) / (C["err"][1, 1] - om)
    t2 = c12 * c13 / c23                        # with c1 = 1
    cA = np.array([1.0, c23 / c13, c23 / c12])
    A = dict(kind="A", tau2=t2, c=cA, err=np.diag(v - cA ** 2 * t2))
    A["r_oracle"] = cA[1] * A["err"][0, 0] / (cA[0] * A["err"][1, 1])
    for m in (C, A):
        implied = m["tau2"] * np.outer(m["c"], m["c"]) + m["err"]
        m["max_abs_moment_error"] = float(np.max(np.abs(implied - S)))
    return C, A


def draw(m, n, b, h0, cens, rng):
    Lat = rng.normal(0, np.sqrt(m["tau2"]), n)
    E = rng.multivariate_normal(np.zeros(3), m["err"], n)
    M = Lat[:, None] * m["c"][None, :] + E
    T = rng.exponential(1 / (h0 * np.exp(b * Lat)))
    return M, np.minimum(T, cens), (T <= cens).astype(int)


def fit_all(M, t, ev, r_oracle):
    d = pd.DataFrame(dict(time=t, event=ev, m1=M[:, 0], m2=M[:, 1]))
    D = d.m2 - d.m1
    d["expo"] = (D - D.mean()) / D.std()
    for k in ("m1", "m2"):
        d[k] = (d[k] - d[k].mean()) / d[k].std()
    b0, p0, _ = L.rung(d, ["expo"])
    b1, p1, _ = L.rung(d, ["expo", "m1"])
    b2, p2, _ = L.rung(d, ["expo", "m2"])
    r_rep, rho_rep, _ = L.replicate_ratio(M[:, 0], M[:, 1], M[:, 2])
    C = np.cov(M.T)
    r_prop = (C[0, 0] - C[0, 1] * C[0, 2] / C[1, 2]) / (C[1, 1] - C[0, 1] * C[1, 2] / C[0, 2])
    out = dict(none=(b0, float(np.sqrt(np.sum(p0 ** 2)))),
               rung1=(b1, float(np.sqrt(np.sum(p1 ** 2)))), rung2=(b2, float(np.sqrt(np.sum(p2 ** 2)))))
    for nm, r, rho in (("two_rung_replicate", r_rep, rho_rep), ("two_rung_equal", 1.0, None),
                       ("two_rung_proportional", r_prop, None), ("two_rung_oracle", r_oracle, None)):
        c = L.combine(b1, p1, b2, p2, r, rho)
        out[nm] = (c["theta"], c["se"])
    out["r_replicate"] = (r_rep, 0.0)
    return out


def calibrate(m, n_target_frac, gap_target, rng):
    """b so that the expected gap (first adjusted log estimate minus the second, per SD of D) equals the observed
    gap; h0 = 1 and a censoring time that gives the observed death fraction. One large calibration sample;
    the gap is close to linear in b at these sizes, so one rescaling step and one check."""
    n = 200_000
    b = 0.006
    for _ in range(2):
        Lat = rng.normal(0, np.sqrt(m["tau2"]), n)
        T = rng.exponential(1 / np.exp(b * Lat))
        cens = float(np.quantile(T, n_target_frac))
        M, t, ev = draw(m, n, b, 1.0, cens, rng)
        f = fit_all(M, t, ev, m["r_oracle"])
        gap = f["rung1"][0] - f["rung2"][0]
        b = b * gap_target / gap
    Lat = rng.normal(0, np.sqrt(m["tau2"]), n)
    cens = float(np.quantile(rng.exponential(1 / np.exp(b * Lat)), n_target_frac))
    M, t, ev = draw(m, n, b, 1.0, cens, rng)
    f = fit_all(M, t, ev, m["r_oracle"])
    return b, cens, float(f["rung1"][0] - f["rung2"][0])


def one(args):
    m, n, b, cens, seed = args
    rng = np.random.default_rng(seed)
    M, t, ev = draw(m, n, b, 1.0, cens, rng)
    return fit_all(M, t, ev, m["r_oracle"])


def summarise(res):
    out = {}
    for k in res[0]:
        if k == "r_replicate":
            v = np.array([x[k][0] for x in res])
            out[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
            continue
        est = np.array([x[k][0] for x in res]); se = np.array([x[k][1] for x in res])
        rej = np.abs(est / se) > 1.96
        out[k] = dict(mean_logHR=float(est.mean()), mean_HR=float(np.exp(est.mean())),
                      empirical_sd=float(est.std(ddof=1)), mean_se=float(se.mean()),
                      bias_in_se=float(est.mean() / est.std(ddof=1)),
                      coverage=float(1 - rej.mean()), rejects_null=float(rej.mean()),
                      mc_se_coverage=float(np.sqrt(rej.mean() * (1 - rej.mean()) / len(res))))
    return out


def main():
    ND, N3D = sys.argv[1], sys.argv[2]
    nsim = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    t0 = time.time()
    out = dict(n_sim=nsim, seed=SEED)
    # cubic adjustment in both surveys, as in the paper's negative control (gap_and_error_models.py "cubic")
    surveys = (("nhanes3", load_n3(N3D), (1, 2, 3)), ("nhanes9904", load_9904(ND), (1, 2, 3)))
    rng = np.random.default_rng(SEED)
    for name, d, powers in surveys:
        ob = observed(d, powers)
        S = moments(d)
        gap = float(np.log(ob["rung1"]) - np.log(ob["rung2"]))
        frac = ob["deaths"] / ob["n"]
        block = dict(observed=ob, covariance_given_covariates=S.round(3).tolist(), gap_target_log=gap)
        print(name, "observed", json.dumps(ob)[:400], flush=True)
        for m in models(S):
            b, cens, gap_pilot = calibrate(m, frac, gap, rng)
            seeds = rng.integers(0, 2 ** 31, nsim)
            with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
                res = pool.map(one, [(m, ob["n"], b, cens, int(s)) for s in seeds], chunksize=4)
            block[f"model_{m['kind']}"] = dict(
                tau2=float(m["tau2"]), loadings=m["c"].round(5).tolist(), error_cov=m["err"].round(4).tolist(),
                r_oracle=float(m["r_oracle"]), max_abs_moment_error=m["max_abs_moment_error"],
                b_per_mmHg=float(b), b_per_sd_true=float(b * np.sqrt(m["tau2"])), censor_time=cens,
                pilot_gap_log=gap_pilot, results=summarise(res))
            print(name, m["kind"], f"{time.time() - t0:.0f}s",
                  json.dumps(block[f"model_{m['kind']}"]["results"])[:600], flush=True)
        out[name] = block

    def rnd(x):
        if isinstance(x, dict): return {k: rnd(v) for k, v in x.items()}
        if isinstance(x, list): return [rnd(v) for v in x]
        return float(f"{x:.6g}") if isinstance(x, float) else x

    os.makedirs("results", exist_ok=True)
    json.dump(rnd(out), open("results/placebo_error_models.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
