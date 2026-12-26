"""Whether the two adjusted estimates contain the true effect in Cox and logistic models.

    python scripts/theory/cox_bracket_limits.py

Both measurements have independent normal errors and the outcome model is correctly specified given the
true quantity L and the difference D, so the classical error model holds. The two adjusted models leave
out what the measurements do not say about L, which pulls both estimates toward zero. When that pull
exceeds the artefact, the true effect lies outside the two estimates. In the eGFR-like settings M1 is
cystatin C-based and M2 creatinine-based eGFR, so D = M2 - M1 rises as cystatin C-based eGFR falls below
creatinine-based eGFR. Each setting is the mean of 10 simulated samples of 200,000 people. Writes results/cox_bracket_limits.json."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "placebo"))
from random_reading_order import Cox  # noqa: E402

N, REPLICATES = 200_000, 10
# name: model, effect per SD of D, effect per SD of L, Var(L), error variances 1 and 2, share with the event
SETTINGS = {
    "cox_large_error": ("cox", 1.0, 2.0, 1.0, 4.0, 4.0, 1.0),
    "logistic_large_error": ("logistic", 2.0, 2.0, 1.0, 8.0, 8.0, 0.5),
    "cox_eGFR_like": ("cox", 0.27, -0.29, 132.0, 146.0, 123.0, 0.26),
    "cox_eGFR_like_stronger_level_effect": ("cox", 0.27, -1.0, 132.0, 146.0, 123.0, 0.26),
}


def logistic(X, y):
    X = np.column_stack([X, np.ones(len(y))])
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def one_sample(model, effect_d, effect_l, var_l, s1, s2, share, rng):
    level = rng.normal(0, var_l**0.5, N)
    m1, m2 = level + rng.normal(0, s1**0.5, N), level + rng.normal(0, s2**0.5, N)
    d = (m2 - m1) / (s1 + s2) ** 0.5
    eta = effect_d * d + effect_l * level / var_l**0.5
    if model == "cox":
        t = rng.exponential(1, N) * np.exp(-eta)
        end = np.quantile(t, share)
        cox = Cox(np.minimum(t, end), t <= end)
        first = [cox.fit(np.column_stack([d, m / m.std()]))[0][0] for m in (m1, m2)]
    else:
        y = (rng.random(N) < 1 / (1 + np.exp(-eta))).astype(float)
        first = [logistic(np.column_stack([d, m / m.std()]), y)[0] for m in (m1, m2)]
    r = s1 / s2
    return first + [(first[0] + r * first[1]) / (1 + r)]


def main():
    rng, out = np.random.default_rng(20261222), {}
    for name, setting in SETTINGS.items():
        runs = np.array([one_sample(*setting, rng) for _ in range(REPLICATES)])
        mean, se = runs.mean(0), runs.std(0, ddof=1) / REPLICATES**0.5
        low, high = sorted(mean[:2])
        out[name] = dict(
            true_effect=setting[1], adjusted_1=float(mean[0]), adjusted_2=float(mean[1]), combined=float(mean[2]),
            largest_standard_error=float(se.max()), true_effect_between=bool(low <= setting[1] <= high))
    os.makedirs("results", exist_ok=True)
    with open("results/cox_bracket_limits.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
