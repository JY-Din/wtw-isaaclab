"""Fixed-command checks from ACCEPTANCE_METRICS sections 2, 5 and 7.2."""

import operator

from .commands import ALIASES


def _suite(gait, vx, wz=0.0):
    return dict(gait=gait, vx=vx, vy=0.0, wz=wz, frequency=3.0)


SUITES = {
    "go1": {
        **{f"{gait}_1": _suite(gait, 1.0) for gait in ALIASES},
        "trot_2": _suite("trot", 2.0),
        "trot_yaw": _suite("trot", 0.5, 1.0),
    },
    "mini_cheetah": {
        "trot_1": _suite("trot", 1.0),
        **{f"{gait}_0.5": _suite(gait, 0.5) for gait in ALIASES},
    },
}

CHECKS = {
    "go1": [
        ("trot_1", "vx_err", "<=", 0.15, "play.py plot behavior"),
        ("trot_2", "vx_err", "<=", 0.30, "play.py plot behavior"),
        ("trot_yaw", "r_wz", ">=", 0.60, "paper Table 5"),
    ],
    "mini_cheetah": [
        ("trot_1", "r_vxy", ">=", 0.80, "§5 DR off"),
        ("trot_1", "survival", ">=", 0.95, "§5 DR off"),
    ],
}
for gait in ALIASES:
    suite = f"{gait}_1"
    CHECKS["go1"].extend([
        (suite, "survival", ">=", 0.98, "policy is stable in IsaacGym"),
        (suite, "r_vxy", ">=", 0.85 if gait == "trot" else 0.75, "paper Table 5"),
        (suite, "r_cf", ">=", 0.92, "paper Table 5"),
        (suite, "r_cv", ">=", 0.90, "paper Table 5"),
        (suite, "contact_agreement", ">=", 0.85, "—"),
    ])
    CHECKS["mini_cheetah"].extend([
        (f"{gait}_0.5", "r_cf", ">=", 0.90, "§5"),
        (f"{gait}_0.5", "r_cv", ">=", 0.88, "§5"),
    ])

SUITES["go2"] = SUITES["go1"]
CHECKS["go2"] = [(*row[:4], "§7.2 (= §2)") for row in CHECKS["go1"]]


def evaluate_checks(results: dict, robot: str = "go1") -> list[dict]:
    """Check selected suites by name against inclusive thresholds."""
    rows = []
    for suite, metric, op, threshold, reference in CHECKS[robot]:
        if suite in results:
            value = results[suite][metric]
            compare = operator.ge if op == ">=" else operator.le
            rows.append({"suite": suite, "metric": metric, "value": value, "op": op,
                         "threshold": threshold, "reference": reference,
                         "pass": value is not None and compare(value, threshold)})
    return rows


def overall_pass(rows: list[dict]) -> bool:
    """Require at least one check and no failures."""
    return bool(rows) and all(row["pass"] for row in rows)
