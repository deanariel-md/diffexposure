"""When correlated errors take the true value outside the two adjusted estimates."""
import json, os

RES = "results"
S1, S2, TAU2, THETA, BETA = (16.0, 4.0, 100.0, 0.3, -0.5)


def rungs(omega):
    det = TAU2 * S1 + TAU2 * S2 + S1 * S2 - omega**2 - 2 * omega * TAU2
    lam1 = TAU2 * (S1 - omega) / det
    lam2 = TAU2 * (S2 - omega) / det
    r1, r2 = (THETA + BETA * lam1, THETA - BETA * lam2)
    lo, hi = sorted((r1, r2))
    return {
        "omega": omega,
        "identity_s1_hat": S1 - omega,
        "identity_s2_hat": S2 - omega,
        "lambda_1": round(lam1, 4),
        "lambda_2": round(lam2, 4),
        "rung_1": round(r1, 3),
        "rung_2": round(r2, 3),
        "brackets_truth": bool(lo <= THETA <= hi),
    }


rows = [rungs(w) for w in (0.0, 2.0, 4.0, 4.5, 7.5)]
out = {
    "params": {"s1_sq": S1, "s2_sq": S2, "tau_sq": TAU2, "theta": THETA, "beta": BETA},
    "sweep": rows,
    "omega_max_for_bracket": min(S1, S2),
    "identity_negative_iff_bracket_fails": all(
        (
            x["brackets_truth"] == (x["identity_s1_hat"] >= 0 and x["identity_s2_hat"] >= 0)
            for x in rows
        )
    ),
}
os.makedirs(RES, exist_ok=True)
json.dump(out, open(os.path.join(RES, "bracket_failure.json"), "w", encoding="utf-8"), indent=1)
