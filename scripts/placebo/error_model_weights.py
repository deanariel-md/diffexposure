r"""The ratio r that cancels the induced association, under each error model for the readings.

    python scripts/placebo/error_model_weights.py

The combined estimate is theta = (beta_1 + r beta_2)/(1 + r), with beta_j the coefficient on
D = M2 - M1 after adjusting for M_j. Under the proportional ("settling") model M_j = c_j L + e_j the
right r is (c2/c1)(s1^2/s2^2), not s1^2/s2^2, and a drift model with equal error variances does not
by itself justify r = 1. This script derives r in general and checks each formula on simulated data
with a large sample.

Derivation. Let the outcome depend only on a latent value L* (no effect of D). Write the best linear
predictor of L* from the two readings as g1 M1 + g2 M2. Adjusting for M1 and writing M2 = D + M1
gives beta_1 = gamma g2; adjusting for M2 and writing M1 = M2 - D gives beta_2 = -gamma g1. So
theta = gamma (g2 - r g1)/(1 + r), which is zero iff r = g2/g1.
  With M_j = c_j L* + a_j and error covariance Sigma, (g1, g2) is proportional to Sigma^-1 c, for
  any variance of L* (Woodbury). Hence:
  * classical errors, c1 = c2 = 1, independent: r = s1^2/s2^2;
  * proportional model, independent errors: r = (c2/c1)(s1^2/s2^2);
  * drift model: pressure moves by u between readings 1 and 2 (variance step12), errors have equal
    variance s^2, and L* is taken a fraction f of the way from reading 1 to reading 2. Then
    a1 = e1 - f u, a2 = e2 + (1 - f) u, and r = (s^2 + f step12)/(s^2 + (1 - f) step12):
    s^2/(s^2 + step12) at reading 1, 1 midway, (s^2 + step12)/s^2 at reading 2. A later step that
    moves both readings equally does not change r, so any L* after reading 2 gives the reading-2
    value.
  So r = 1 holds in the drift model only when the pressure that drives the outcome sits midway
  between the first two readings; the model itself leaves r anywhere in that range.

For each model the script finds by root search the r at which the linear combined estimate is zero
in 400,000 simulated people, and compares it with the formula. Agreement to Monte Carlo error (a few
in a thousand) confirms the formula. gap_and_error_models.py uses the proportional and drift weights.

Synthetic data only. Writes results/error_model_weights.json."""

from __future__ import annotations
import json, os
import numpy as np
from scipy.optimize import brentq

rng = np.random.default_rng(20261216)
N = 400_000


def rungs(M1, M2, y):
    D = M2 - M1

    def coef(X):
        X = np.column_stack(X + [np.ones(len(y))])
        return np.linalg.lstsq(X, y, rcond=None)[0][0]

    return coef([D, M1]), coef([D, M2])


def zero_r(b1, b2):
    return brentq(lambda r: (b1 + r * b2) / (1 + r), 1e-4, 1e4)


def r_population(V, c):
    """Exact r = g2/g1 from the covariance matrix V of (M1, M2) and c = Cov(M, L*)."""
    g = np.linalg.solve(V, c)
    return float(g[1] / g[0])


# The outcome is L* plus unit noise.
out = {}
tau2 = 270.0
# proportional model, values in the range of the blood pressure readings
c1, c2, s1, s2 = 1.00, 0.968, 23.0, 12.0
L = rng.normal(0, np.sqrt(tau2), N)
M1 = c1 * L + rng.normal(0, np.sqrt(s1), N)
M2 = c2 * L + rng.normal(0, np.sqrt(s2), N)
y = L + rng.normal(0, 1, N)
b1, b2 = rungs(M1, M2, y)
V = np.array([[c1 * c1 * tau2 + s1, c1 * c2 * tau2], [c1 * c2 * tau2, c2 * c2 * tau2 + s2]])
out["proportional"] = dict(
    c1=c1,
    c2=c2,
    s1_sq=s1,
    s2_sq=s2,
    r_root=zero_r(b1, b2),
    r_population=r_population(V, np.array([c1, c2]) * tau2),
    r_formula=(c2 / c1) * s1 / s2,
    r_error_variances_only=s1 / s2,
)

# drift model, as derived: L* independent of the step u, readings L* - f u + e1, L* + (1-f) u + e2
s, st = 11.245, 13.55
out["drift"] = {}
for f in (0.0, 0.5, 1.0):
    Ls = rng.normal(0, np.sqrt(tau2), N)
    u = rng.normal(0, np.sqrt(st), N)
    M1 = Ls - f * u + rng.normal(0, np.sqrt(s), N)
    M2 = Ls + (1 - f) * u + rng.normal(0, np.sqrt(s), N)
    y = Ls + rng.normal(0, 1, N)
    b1, b2 = rungs(M1, M2, y)
    out["drift"][f"f={f}"] = dict(r_root=zero_r(b1, b2), r_formula=(s + f * st) / (s + (1 - f) * st))

# drift as a random walk: pressure L1 at reading 1, L1 + u at reading 2, u independent of L1, and
# L* = L1 + f u. Here the step is correlated with L* when f > 0, so the formula above is an
# approximation; the exact r adds f s step12 / (tau2 (s + (1-f) step12)), which is a few per cent
# when tau2 is large against the step.
out["drift_random_walk"] = {}
for f in (0.0, 0.5, 1.0):
    L1 = rng.normal(0, np.sqrt(tau2), N)
    u = rng.normal(0, np.sqrt(st), N)
    Ls = L1 + f * u
    M1 = L1 + rng.normal(0, np.sqrt(s), N)
    M2 = L1 + u + rng.normal(0, np.sqrt(s), N)
    y = Ls + rng.normal(0, 1, N)
    b1, b2 = rungs(M1, M2, y)
    V = np.array([[tau2 + s, tau2], [tau2, tau2 + st + s]])
    out["drift_random_walk"][f"f={f}"] = dict(
        r_root=zero_r(b1, b2),
        r_population=r_population(V, np.array([tau2, tau2 + f * st])),
        r_formula_independent_step=(s + f * st) / (s + (1 - f) * st),
    )

for k, v in out.items():
    print(k, v)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/error_model_weights.json", "w"), indent=1)
