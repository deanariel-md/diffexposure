"""Recover the unreported adjusted estimate from a published table.

Papers that use the design usually report the estimate adjusted for M1, and often the
coefficient gamma1 on M1 in that model. The models adjusted for M1 and for M2
are one linear predictor in two parameterisations, g1*M1 + g2*M2. In the model adjusted for M1,
beta1*D + gamma1*M1 = beta1*M2 + (gamma1 - beta1)*M1, so g1 = gamma1 - beta1, and since
beta2 = -g1 the estimate adjusted for M2 is

    beta2 = beta1 - gamma1        (D in the measurements' own units, linear adjustment)

If D is standardised to D/sd, the same holds with gamma1 multiplied by sd.

The script fits both models under linear, logistic and Cox links, with raw and standardised D,
and reports |beta2_fitted - (beta1 - gamma1)|, which is at machine precision when the identity is
exact.

Writes results/recover_second_rung.json.
"""
import json
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

rng = np.random.default_rng(20261215)
OUT = Path("results") / "recover_second_rung.json"
OUT.parent.mkdir(exist_ok=True)


def simulate(n, tau=1.0, s1=0.8, s2=0.5, b=0.4, theta=0.1):
    L = rng.normal(0, tau, n)
    m1 = L + rng.normal(0, s1, n)
    m2 = L + rng.normal(0, s2, n)
    z = rng.normal(0, 1, n)
    d = m2 - m1
    lp = b * L + theta * (d - d.mean()) + 0.2 * z
    return m1, m2, z, d, lp


def fit(link, y, X, event=None):
    if link == "linear":
        r = sm.OLS(y, sm.add_constant(X)).fit()
        return r.params[1:]
    if link == "logistic":
        r = sm.Logit(y, sm.add_constant(X)).fit(disp=0, tol=1e-12, maxiter=200)
        return r.params[1:]
    r = PHReg(y, X, status=event).fit(gtol=1e-12)
    return r.params


results = []
for link in ("linear", "logistic", "cox"):
    for n in (4000, 20000):
        m1, m2, z, d, lp = simulate(n)
        event = None
        if link == "linear":
            y = lp + rng.normal(0, 1, n)
        elif link == "logistic":
            y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(lp - 1)))).astype(float)
        else:
            t = rng.exponential(1 / np.exp(lp))
            c = rng.exponential(2.0, n)
            y = np.minimum(t, c)
            event = (t <= c).astype(float)
        for scale in ("raw", "standardised"):
            sd = d.std(ddof=1)
            dd = d if scale == "raw" else d / sd
            k = 1.0 if scale == "raw" else sd
            p1 = fit(link, y, np.column_stack([dd, m1, z]), event)
            p2 = fit(link, y, np.column_stack([dd, m2, z]), event)
            beta1, gamma1, beta2 = p1[0], p1[1], p2[0]
            recovered = beta1 - k * gamma1
            err = abs(beta2 - recovered)
            results.append(dict(link=link, n=n, scale=scale, beta1=beta1, gamma1=gamma1,
                                beta2_fitted=beta2, beta2_recovered=recovered, abs_error=err))
            print(f"{link:8s} n={n:6d} {scale:12s} beta1={beta1:+.5f} beta2={beta2:+.5f} "
                  f"recovered={recovered:+.5f} |err|={err:.2e}")

worst = max(r["abs_error"] for r in results)
verdict = "EXACT" if worst < 1e-6 else "NOT EXACT"
print(f"max |error| = {worst:.2e}  ->  {verdict}")
OUT.write_text(json.dumps(dict(max_abs_error=worst, verdict=verdict, runs=results), indent=2))
