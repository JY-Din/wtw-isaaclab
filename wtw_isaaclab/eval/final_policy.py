"""Curriculum sampling, settled control responses and final Go1 and Go2 checks."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg
from wtw_isaaclab.envs.commands import CommandManager
from wtw_isaaclab.envs.math_utils import quat_apply_yaw, quat_conjugate
from wtw_isaaclab.learn.logger import load_pkl_stream

from .metrics import FirstEpisode

# WTW-QUIRK: curriculum "pace" (2) physically bounds and "bound" (3) paces.
PHYSICAL_GAITS = {"pronk": 0, "trot": 1, "bound": 2, "pace": 3}


def load_distribution(run_dir: str | Path, iteration: int | None = None, at_most: int | None = None) -> dict:
    """Read an exact, checkpoint-bounded or last curriculum record from a trusted run."""
    path = Path(run_dir) / "curriculum/distribution.pkl"
    records = load_pkl_stream(path) if path.is_file() else []
    if not records:
        raise FileNotFoundError(f"--final requires curriculum records in {path}")
    if iteration is not None:
        for record in reversed(records):
            if record["iteration"] == iteration:
                return record
        raise ValueError(f"No distribution at iteration {iteration} in {path}")
    if at_most is not None:
        eligible = (r for r in reversed(records) if r["iteration"] <= at_most)
        record = max(eligible, key=lambda r: r["iteration"], default=None)
        if record is None:
            raise ValueError(f"No distribution at or before iteration {at_most} in {path}")
        return record
    return records[-1]


def load_final_distribution(run_dir: str | Path) -> dict:
    """Read the last curriculum record from a trusted training run."""
    return load_distribution(run_dir)


def validate_distribution(cfg: WtwCfg, record: dict) -> None:
    """Require the evaluated policy's exact command grids and one weight per cell."""
    manager = CommandManager(cfg, 1)
    distribution = record.get("distribution", {})
    for name, grid in zip(manager.category_names, manager.curricula, strict=True):
        if np.shape(distribution.get(f"weights_{name}")) != grid.weights.shape:
            raise ValueError(f"Missing or incompatible weights for category {name}")
        if not np.array_equal(distribution.get(f"grid_{name}"), grid.grid):
            raise ValueError(f"Missing or incompatible grid for category {name}")


def select_distribution(cfg: WtwCfg, run_dir: Path, checkpoint_iteration: int | None, *,
                        source: Path | None = None, iteration: int | None = None) -> tuple[dict, dict]:
    """Select and identify the grid. An external run has its own iteration timeline."""
    path = (source or run_dir).resolve()
    own = path == run_dir.resolve()
    record = load_distribution(path, iteration=iteration, at_most=checkpoint_iteration if own else None)
    validate_distribution(cfg, record)
    return record, dict(path=str(path), iteration=record["iteration"], role="own" if own else "external")


def sample_in_distribution(cfg: WtwCfg, record: dict, gait: str, n: int, seed: int) -> Tensor:
    """Draw n training commands for one physical gait on CPU.

    Seeds global np.random and torch as well as the selected grid's own RandomState.
    """
    manager = CommandManager(cfg, n)
    for name, grid in zip(manager.category_names, manager.curricula, strict=True):
        grid.weights[:] = record["distribution"][f"weights_{name}"]
    i = PHYSICAL_GAITS[gait]
    np.random.seed(seed)
    torch.manual_seed(seed)
    manager.curricula[i].rng.seed(seed)
    values, _ = manager.curricula[i].sample(n)
    commands = manager.commands
    commands.copy_(torch.from_numpy(values[:, :cfg.commands.num_commands]))
    ids = torch.arange(n)
    manager._transform([ids if j == i else ids[:0] for j in range(len(manager.curricula))])
    manager.postprocess(ids)
    return commands.float()


def command_pitch(projected_gravity: Tensor) -> Tensor:
    """Recover pitch in rad. Inverse rotation by -p sends (0, 0, -1) to (-sin p, 0, -cos p)."""
    return -torch.asin(projected_gravity[:, 0].clamp(-1, 1))


class ControlResponse:
    """Measure settled responses per environment over the first episode."""

    def __init__(self, num_envs: int, dt: float, device: str | torch.device = "cpu", settle_s: float = 5):
        """Set policy period and settling time in seconds."""
        self.episode = FirstEpisode(num_envs, dt, device, settle_s)
        self.sums = torch.zeros(3, num_envs, dtype=torch.float64, device=device)
        self.heights: list[Tensor] = []

    def update(self, state, dones: Tensor, time_outs: Tensor) -> None:
        """Exclude done steps and later episodes, counting only non-timeouts as falls."""
        settled = self.episode.update(dones, time_outs)
        if settled is None:
            return
        feet = state.foot_positions - state.base_pos[:, None]
        y = quat_apply_yaw(quat_conjugate(state.base_quat)[:, None], feet)[..., 1]
        width = (y[:, ::2] - y[:, 1::2]).abs().mean(1)
        values = torch.stack((state.base_pos[:, 2], width, command_pitch(state.projected_gravity)))
        self.sums += torch.where(settled, values, 0)
        self.heights.append(state.foot_positions[..., 2].masked_fill(~settled[:, None], torch.nan))

    def summary(self) -> dict:
        """Report height, swing and width in m and pitch in rad, or None for empty windows."""
        result = self.episode.summary()
        result.update(body_height=None, stance_width=None, pitch=None, footswing=None)
        if result["settled_envs"]:
            counts = self.episode.settled_steps
            valid = counts > 0
            means = (self.sums[:, valid] / counts[valid]).mean(1)
            result["body_height"], result["stance_width"], result["pitch"] = means.tolist()
            heights = torch.stack(self.heights)[:, valid]
            result["footswing"] = torch.nanquantile(heights, 0.95, dim=0).mean().item()
        return result


CONTROL_SETTINGS = {
    "body_height": (-0.1, 0., 0.1),
    "footswing": (0.05, 0.15),
    "stance_width": (0.20, 0.40),
    "pitch": (-0.3, 0.3),
}


def control_summary(field: str, trials: list[dict]) -> dict:
    """Compute directed responses in m or rad from ascending command settings."""
    values = [trial["summary"][field] for trial in trials]
    if field == "pitch":
        low, high = values
        return {"p(+0.3)": high, "-p(-0.3)": None if low is None else -low}
    deltas = [None if lo is None or hi is None else hi - lo for lo, hi in zip(values, values[1:])]
    if field == "body_height":
        return {"h(+0.1)-h(0)": deltas[1], "h(0)-h(-0.1)": deltas[0]}
    return {"delta_m": deltas[0]}


def pooled_suite(seeds: dict[str, dict]) -> dict:
    """Pool equally weighted seed summaries, retaining the individual measurements."""
    summaries = [entry["summary"] for entry in seeds.values()]
    pooled = {}
    for field in summaries[0]:
        values = [s[field] for s in summaries if s[field] is not None]
        if field in ("num_envs", "steps"):
            pooled[field] = sum(values)
        else:
            pooled[field] = mean(values) if values else None
    survival = [s["survival"] for s in summaries]
    pooled.update(survival_min=min(survival), survival_max=max(survival))
    return dict(summary=pooled, seeds=seeds)


FINAL_CHECKS = {"off": [], "train": []}
for gait, target in {"pronk": 0.78, "trot": 0.85, "bound": 0.80, "pace": 0.77}.items():
    # The saved suite names predate the citation correction to paper Table 5.
    suite = f"table4_{gait}"
    FINAL_CHECKS["off"].extend([
        (suite, "r_vxy", target, "paper Table 5"),
        (suite, "r_wz", 0.58, "paper Table 5"),
        (suite, "r_cf", 0.94, "paper Table 5"),
        (suite, "r_cv", 0.92, "paper Table 5"),
        (suite, "survival", 0.98, "project criterion (paper Table 4 flat value: 1.00 mean fraction of a 10 s episode)"),
    ])
    FINAL_CHECKS["train"].append((suite, "survival", 0.95, "§4 training DR"))
FINAL_CHECKS["off"].extend([
    ("max_trot_speed", "m/s", 2.5, "§4 4 Hz trot"),
    ("body_height", "h(+0.1)-h(0)", 0.02, "70% of WTW released in our sim (0.031 / 0.029 m)"),
    ("body_height", "h(0)-h(-0.1)", 0.02, "70% of WTW released in our sim (0.031 / 0.029 m)"),
    ("footswing", "delta_m", 0.03, "70% of WTW released in our sim (0.043 m)"),
    ("stance_width", "delta_m", 0.10, "§4 stance width"),
    ("pitch", "p(+0.3)", 0.15, "§4 50% response"),
    ("pitch", "-p(-0.3)", 0.15, "§4 50% response"),
])


# §7.4(b) uses the same rows as FINAL_CHECKS. The speed margin is in m/s.
GO2_MARGINS = {
    "off": {"r_vxy": 0.07, "r_wz": 0.05, "r_cf": 0.02, "r_cv": 0.02, "survival": 0.02,
            "m/s": 0.5, "control_factor": 0.7},
    "train": {"survival": 0.04},
}


def _go2_check(row: dict, margins: dict, reference_values: dict | None) -> None:
    """Compare one measurement, skipping explicit null or nonpositive reference controls."""
    key = row["suite"], row["metric"]
    control = row["suite"] in CONTROL_SETTINGS
    if control:
        row["factor"] = margins["control_factor"]
    else:
        row["margin"] = margins[row["metric"]]
    row.update(reference="§7.4(b)", reference_value=None, checked=False, threshold=None)
    row["pass"] = None
    if reference_values is None:
        return
    target = reference_values.get(key)
    row["reference_value"] = target
    if control and key in reference_values and (target is None or target <= 0):
        return
    row["checked"] = True
    if target is None:
        row["note"] = "Missing reference value"
        row["pass"] = False
        return
    row["threshold"] = target * row["factor"] if control else target - row["margin"]
    row["pass"] = row["value"] is not None and row["value"] >= row["threshold"]


def evaluate_final(results: dict, reference_report: dict | None = None) -> list[dict]:
    """Check a final report's suite summaries and speed for its recorded DR mode."""
    dr = results["provenance"]["dr"]
    go2 = results.get("robot") == "go2"
    reference_values = None
    if go2 and reference_report is not None:
        reference_values = {(r["suite"], r["metric"]): r["value"]
                            for r in reference_report.get("checks", []) if "value" in r}
    rows = []
    for suite, metric, threshold, reference in FINAL_CHECKS[dr]:
        measurements = results["suites"].get(suite, {})
        if suite == "max_trot_speed":
            value = results.get(suite)
        else:
            value = measurements.get("summary", {}).get(metric)
        row = {"suite": suite, "metric": metric, "value": value, "op": ">="}
        if go2:
            _go2_check(row, GO2_MARGINS[dr], reference_values)
            threshold = row["threshold"]
        else:
            row.update(threshold=threshold, reference=reference)
            row["pass"] = value is not None and value >= threshold
        if "seeds" in measurements:
            per_seed = {k: entry["summary"].get(metric) for k, entry in measurements["seeds"].items()}
            row["per_seed"] = per_seed
            row["reversal"] = threshold is not None and any(
                (v >= threshold) != row["pass"] for v in per_seed.values() if v is not None)
        rows.append(row)
    return rows
