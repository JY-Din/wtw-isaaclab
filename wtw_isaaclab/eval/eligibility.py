"""Scoring rules for final-policy acceptance evidence."""

from pathlib import Path

from .acceptance import overall_pass
from .final_policy import evaluate_final

MIN_ENVS_PER_GAIT = 1000
MIN_EPISODE_S = 20
MIN_CHECKPOINT_ITERATION = {"go1": 24_999, "go2": 19_999}
DISTRIBUTION_AGE_LIMIT = 500  # Exclusive, in training iterations.
MIN_DR_SEEDS = 3
GO2_GRID_ITERATION = 19_500


def _go2_reasons(meta: dict, reference: bool, reference_report: dict | None) -> list[str]:
    """Require the released grid and matched §7.4(b) rollout settings."""
    reasons = []
    seeds = meta["seeds"]
    if meta["dr"] == "train" and (len(seeds) != MIN_DR_SEEDS or len(set(seeds)) != MIN_DR_SEEDS):
        reasons.append(f"Training DR requires exactly {MIN_DR_SEEDS} distinct seeds")
    grid = meta["distribution"]
    if reference:
        if grid["role"] != "own" or grid["path"] != meta["run_dir"]:
            reasons.append("Reference must use its own distribution")
        if grid["iteration"] != GO2_GRID_ITERATION:
            reasons.append(f"Reference must use distribution iteration {GO2_GRID_ITERATION}")
        return reasons
    if reference_report is None:
        reasons.append("No reference report")
        return reasons

    protocol = reference_report.get("protocol", {})
    if reference_report.get("robot") != "go2":
        reasons.append("Reference report robot must be go2")
    if protocol.get("role") != "reference":
        reasons.append("Reference report must have role reference")
    if protocol.get("complete") is not True:
        reasons.append("Reference protocol is incomplete")
    other = reference_report.get("provenance", {})
    for field in ("dr", "seeds", "num_envs", "episode_s", "settle_s", "criteria_version"):
        if field not in other or other[field] != meta.get(field):
            reasons.append(f"Reference report {field} must match this report")

    released = other.get("distribution", {})
    if not other.get("run_dir") or grid.get("path") != other["run_dir"]:
        reasons.append("Distribution path must be the reference run directory")
    if grid.get("iteration") != GO2_GRID_ITERATION or grid.get("iteration") != released.get("iteration"):
        reasons.append(f"Distribution iteration must match the reference grid at {GO2_GRID_ITERATION}")
    if not grid.get("sha256") or grid["sha256"] != released.get("sha256"):
        reasons.append("Distribution sha256 must match the reference report")
    return reasons


def eligibility_reasons(meta: dict, *, robot: str = "go1", reference: bool = False,
                        reference_report: dict | None = None) -> list[str]:
    """Return every protocol violation for the evaluated policy."""
    reasons = []
    if meta["num_envs"] < MIN_ENVS_PER_GAIT:
        reasons.append(f"Need at least {MIN_ENVS_PER_GAIT} environments per gait (got {meta['num_envs']})")
    if meta["episode_s"] < MIN_EPISODE_S:
        reasons.append(f"Need at least {MIN_EPISODE_S} s per episode (got {meta['episode_s']} s)")
    if Path(meta["checkpoint_dir"]) != Path(meta["run_dir"]) / "checkpoints":
        reasons.append("--checkpoint_dir must be the run's own checkpoints directory")
    iteration = meta.get("checkpoint_iteration")
    if not reference:
        minimum = MIN_CHECKPOINT_ITERATION[robot]
        if iteration is None:
            reasons.append("Checkpoint iteration is unknown")
        elif iteration < minimum:
            reasons.append(f"Need checkpoint iteration {minimum} or later (got {iteration})")
    if meta.get("last_checkpoint_iteration", iteration) != iteration:
        reasons.append("Numbered checkpoint is not the run's verified last checkpoint")
    elif not meta.get("jit_matches_weights"):
        reasons.append("TorchScript pair could not be verified against ac_weights_last.pt")
    if robot == "go2":
        return reasons + _go2_reasons(meta, reference, reference_report)

    distribution = meta["distribution"]
    if distribution["role"] != "own":
        reasons.append("Distribution is external to the evaluated run")
    elif iteration is not None:
        age = iteration - distribution["iteration"]
        if age < 0:
            reasons.append("Distribution is newer than the checkpoint")
        elif age >= DISTRIBUTION_AGE_LIMIT:
            reasons.append(f"Distribution is {age} iterations older than the checkpoint (limit < {DISTRIBUTION_AGE_LIMIT})")
    if meta["dr"] == "train" and len(set(meta["seeds"])) < MIN_DR_SEEDS:
        reasons.append(f"Training DR requires at least {MIN_DR_SEEDS} distinct seeds")
    return reasons


def score_final(report: dict, *, reference: bool = False, reference_report: dict | None = None) -> dict:
    """Separate measured threshold results from the protocol's acceptance verdict."""
    robot = report.get("robot", "go1")
    if reference and robot == "go1":
        protocol = dict(role="reference", reasons=["Released WTW policy"])
    else:
        reasons = eligibility_reasons(report["provenance"], robot=robot, reference=reference,
                                      reference_report=reference_report)
        if reference:
            protocol = dict(role="reference", complete=not reasons, reasons=reasons)
        else:
            protocol = dict(role="diagnostic" if reasons else "acceptance", reasons=reasons)
    rows = evaluate_final(report, reference_report=None if reference else reference_report)
    if reference and robot == "go2":
        passed = all(row["value"] is not None for row in rows)
    else:
        passed = overall_pass([row for row in rows if row.get("checked", True)])
    return dict(protocol=protocol, checks=rows, checks_pass=passed,
                overall_pass=passed and protocol["role"] == "acceptance")


def strict_pass(report: dict) -> bool:
    """Use checks_pass alone for the released reference under --strict."""
    if report.get("protocol", {}).get("role") == "reference":
        return report["checks_pass"]
    return report["overall_pass"]
