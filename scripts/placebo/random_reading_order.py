#!/usr/bin/env python3
"""Negative control with the order of the two blood pressure readings assigned at random.

    python scripts/placebo/random_reading_order.py <nhanes_dir> <nhanes3_dir>

Within each participant the first two seated readings are labelled A and B at random, 1000 times. The
direction of the difference B minus A is then random, so it has no systematic association with death.
Four Cox models are fitted each time: the difference alone, adjusted for A, adjusted for B, and adjusted
for the mean of A and B, each with age, age squared and sex. Writes results/random_reading_order.json
(aggregate values only)."""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_ORDERS = int(os.environ.get("N_ORDERS", 1000))
SEED = 20261222


class Cox:
    """Cox proportional hazards, Breslow ties, for repeated fits on one set of survival times."""

    def __init__(self, time, event):
        self.order = np.argsort(-np.asarray(time, float), kind="stable")
        t, self.d = np.asarray(time, float)[self.order], np.asarray(event, float)[self.order]
        last = np.r_[np.flatnonzero(np.diff(t)), len(t) - 1]
        self.at_risk = last[np.searchsorted(last, np.arange(len(t)))]
        self.first = np.searchsorted(-t, -t, side="left")

    def fit(self, X):
        X = X[self.order]
        X = X - X.mean(0)
        k = X.shape[1]
        b = np.zeros(k)
        iu = np.triu_indices(k)
        XX = X[:, iu[0]] * X[:, iu[1]]
        ev = self.d > 0
        for _ in range(30):
            w = np.exp(X @ b)
            s0 = np.cumsum(w)[self.at_risk][ev]
            s1 = np.cumsum(w[:, None] * X, 0)[self.at_risk][ev] / s0[:, None]
            s2 = np.cumsum(w[:, None] * XX, 0)[self.at_risk][ev] / s0[:, None]
            g = (X[ev] - s1).sum(0)
            H = np.zeros((k, k))
            H[iu] = s2.sum(0)
            H = H + np.triu(H, 1).T - s1.T @ s1
            step = np.linalg.solve(H, g)
            b = b + step
            if np.abs(step).max() < 1e-9:
                break
        V = np.linalg.inv(H)
        return b, V, self.sandwich(X, b, V)

    def sandwich(self, X, b, V):
        """Robust (Lin-Wei) variance from the score residuals."""
        w = np.exp(X @ b)
        s0 = np.cumsum(w)[self.at_risk]
        s1 = np.cumsum(w[:, None] * X, 0)[self.at_risk] / s0[:, None]
        h = self.d / s0
        H0 = np.cumsum(h[::-1])[::-1][self.first]
        H1 = np.cumsum((h[:, None] * s1)[::-1], 0)[::-1][self.first]
        r = self.d[:, None] * (X - s1) - w[:, None] * (X * H0[:, None] - H1)
        return V @ (r.T @ r) @ V


def z(v):
    return (v - v.mean()) / v.std(ddof=1)


def models(cox, m1, m2, cov):
    """Coefficient, model-based and robust standard error of the standardised difference in the four models."""
    d = (m2 - m1) / (m2 - m1).std(ddof=1)
    out = []
    for adj in (None, m1, m2, (m1 + m2) / 2):
        X = np.column_stack([d] + cov + ([] if adj is None else [z(adj)]))
        b, V, S = cox.fit(X)
        out.append((b[0], np.sqrt(V[0, 0]), np.sqrt(S[0, 0])))
    return np.array(out)


def analyse(time, event, m1, m2, cov):
    cox = Cox(time, event)
    cov = [z(c) for c in cov]
    names = ["difference_alone", "adjusted_A", "adjusted_B", "adjusted_mean"]
    rng = np.random.default_rng(SEED)
    observed = models(cox, m1, m2, cov)
    runs = np.empty((N_ORDERS, 4, 3))
    for i in range(N_ORDERS):
        s = rng.random(len(m1)) < 0.5
        runs[i] = models(cox, np.where(s, m2, m1), np.where(s, m1, m2), cov)
    b, se, robust = runs[..., 0], runs[..., 1], runs[..., 2]
    gap = b[:, 1] - b[:, 2]
    res = dict(n=int(len(m1)), deaths=int(np.sum(event)), orders=N_ORDERS)
    res["observed_order"] = {k: dict(HR=float(np.exp(o[0])), ci=[float(np.exp(o[0] - 1.96 * o[1])),
                             float(np.exp(o[0] + 1.96 * o[1]))]) for k, o in zip(names, observed)}
    res["observed_gap"] = float(np.exp(observed[1, 0] - observed[2, 0]))
    res["random_order"] = {
        k: dict(mean_HR=float(np.exp(b[:, j].mean())),
                central_95=[float(np.exp(q)) for q in np.quantile(b[:, j], [0.025, 0.975])],
                mean_model_ci=[float(np.exp(b[:, j].mean() + s * 1.96 * se[:, j].mean())) for s in (-1, 1)],
                share_P_below_0_05_above_1=float(np.mean(b[:, j] / se[:, j] > 1.96)),
                share_P_below_0_05_below_1=float(np.mean(b[:, j] / se[:, j] < -1.96)),
                robust_share_P_below_0_05_above_1=float(np.mean(b[:, j] / robust[:, j] > 1.96)),
                robust_share_P_below_0_05_below_1=float(np.mean(b[:, j] / robust[:, j] < -1.96)),
                share_above_1=float(np.mean(b[:, j] > 0)))
        for j, k in enumerate(names)}
    res["random_gap"] = dict(mean=float(np.exp(gap.mean())),
                             central_95=[float(np.exp(q)) for q in np.quantile(gap, [0.025, 0.975])],
                             minimum=float(np.exp(gap.min())))
    res["share_A_above_B"] = float(np.mean(gap > 0))
    return res, runs


def main(nhanes, nhanes3):
    sys.path.insert(0, os.path.join(HERE, "..", "lib"))
    sys.path.insert(0, HERE)
    sys.argv = [sys.argv[0], nhanes3]
    import nhanes3_placebo as n3
    import two_rung_lib as L

    L.D = nhanes
    out, keep = {}, {}
    d = n3.load_exam(os.path.join(nhanes3, "exam.dat")).merge(
        n3.load_mortality(os.path.join(nhanes3, "NHANES_III_MORT_2019_PUBLIC.dat")), on="SEQN")
    d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)].dropna(subset=n3.BP_VARS + ["permth_exm"])
    d = d[d.permth_exm > 0]
    age = d.HSAGEIR.to_numpy(float)
    out["nhanes3"], keep["nhanes3"] = analyse(
        d.permth_exm, d.mortstat, d[n3.BP_VARS[0]].to_numpy(float), d[n3.BP_VARS[1]].to_numpy(float),
        [age, age ** 2, (d.HSSEX == 1).to_numpy(float)])
    S = ["BPXSY1", "BPXSY2", "BPXSY3"]
    demo = L.stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR"])
    mort = pd.concat([L.read_mort(f"NHANES_{y}_MORT_2019_PUBLIC.dat")
                      for y in ("1999_2000", "2001_2002", "2003_2004")], ignore_index=True)
    for c in ("eligstat", "mortstat", "permth_exm"):
        mort[c] = pd.to_numeric(mort[c], errors="coerce")
    b = demo.merge(L.stack(("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"), ["SEQN"] + S), on="SEQN").merge(mort, on="SEQN")
    b = b[(b.eligstat == 1) & b.mortstat.notna() & b.permth_exm.notna()].dropna(subset=S + ["RIDAGEYR", "RIAGENDR"])
    b = b[(b.RIDAGEYR >= 18) & (b[S] > 50).all(axis=1) & (b.permth_exm > 0)]
    age = b.RIDAGEYR.to_numpy(float)
    out["nhanes9904"], keep["nhanes9904"] = analyse(
        b.permth_exm, b.mortstat, b.BPXSY1.to_numpy(float), b.BPXSY2.to_numpy(float),
        [age, age ** 2, (b.RIAGENDR == 2).to_numpy(float)])
    return out, keep


if __name__ == "__main__":
    results, _ = main(sys.argv[1], sys.argv[2])
    path = os.path.join(HERE, "..", "..", "results", "random_reading_order.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
