"""Simulation: how far non-collapsibility alone can move the occult hypoxaemia odds ratio."""
import os
import json, numpy as np, statsmodels.api as sm
from scipy.optimize import brentq

N, PREV, MORT = (400000, 1722 / 48689, 8542 / 48689)
OBS_NAIVE, OBS_ADJ = (1.639, 0.523)
OBS_SWING = np.log(OBS_NAIVE) - np.log(OBS_ADJ)


def coef(y, X):
    return sm.Logit(y, sm.add_constant(np.column_stack(X))).fit(disp=0).params[1]


def build(gamma, beta, seed):
    r = np.random.default_rng(seed)
    k = r.random(N) < 0.1
    L = np.clip(np.where(k, r.normal(86.0, 6.0, N), r.normal(97.6, 1.5, N)), 40, 100)
    sa = L + r.normal(0, np.sqrt(9.57), N)
    E = (r.random(N) < PREV).astype(float)
    eta = gamma * (L - 97.0) + beta * E
    a = brentq(lambda a: (1 / (1 + np.exp(-(a + eta)))).mean() - MORT, -25, 25)
    y = (r.random(N) < 1 / (1 + np.exp(-(a + eta)))).astype(float)
    return (L, sa, E, y)


rows = []
for gamma in [-0.04, -0.07, -0.1, -0.15, -0.2, -0.3]:

    def naive_gap(b):
        L, sa, E, y = build(gamma, b, 101)
        return np.exp(coef(y, [E])) - OBS_NAIVE

    beta = brentq(naive_gap, 0.05, 3.0, xtol=0.001)
    L, sa, E, y = build(gamma, beta, 202)
    naive = float(np.exp(coef(y, [E])))
    adj = float(np.exp(coef(y, [E, sa])))
    auc_like = float(np.exp(coef(y, [sa, E])))
    swing = np.log(naive) - np.log(adj)
    rows.append(
        {
            "gamma": gamma,
            "true_logOR": round(float(beta), 4),
            "OR_per_point_measured_SaO2": round(auc_like, 4),
            "naive_OR": round(naive, 4),
            "adj_SaO2_OR": round(adj, 4),
            "fold_change": round(naive / adj, 4),
            "log_swing": round(float(swing), 4),
            "pct_of_observed_swing": round(float(100 * swing / OBS_SWING), 1),
        }
    )
out = {
    "observed": {
        "naive": OBS_NAIVE,
        "adj_sao2": OBS_ADJ,
        "fold": round(OBS_NAIVE / OBS_ADJ, 3),
        "log_swing": round(float(OBS_SWING), 4),
    },
    "noncollapsibility_only": rows,
    "max_pct_of_observed_swing": round(max((abs(r["pct_of_observed_swing"]) for r in rows)), 1),
    "n_per_run": N,
}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/occult_hypoxaemia_noncollapsibility.json", "w"), indent=1)
