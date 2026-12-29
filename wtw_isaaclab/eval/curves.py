"""CPU learning-curve checks from ACCEPTANCE_METRICS §§3, 5 and 7.3, criteria v4."""

import importlib
import io
import json
import math
import operator
import pickle
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from statistics import mean

AREA = "command_area_trot"
EXPANSION = 0.0567


@dataclass(frozen=True)
class _Rules:
    target: int
    crossing: int
    rows: tuple[tuple[str, int, str, float | list[float]], ...]
    end_checks: tuple[tuple[str, str, float], ...]

    @property
    def end(self) -> tuple[int, int]:
        """Return the last 11 logged iterations at 10-iteration intervals."""
        return self.target - 110, self.target - 10


def _end_checks(trot, vx, yaw):
    return (
        (AREA, ">=", trot),
        *((f"command_area_{gait}", ">", EXPANSION) for gait in ("pronk", "trot", "pace", "bound")),
        ("max_command_x_vel", ">=", vx),
        ("max_command_yaw_vel", ">=", yaw),
    )


RULES = {
    "go1": _Rules(target=25_000, crossing=6_000, end_checks=_end_checks(0.15, 2.2, 2.5), rows=(
        ("adaptation_loss", 100, "<", 1.5),
        ("rew_tracking_lin_vel", 1_000, "in", [5.5, 10.5]),
        ("rew_tracking_ang_vel", 1_000, "in", [2.0, 4.5]),
        ("rew_tracking_lin_vel", 2_000, ">=", 9.5),
        ("rew_tracking_contacts_shaped_force", 2_000, ">=", -9.0),
        ("rew_tracking_lin_vel", 4_000, ">=", 10.5),
    )),
    "go2": _Rules(target=20_000, crossing=2_700, end_checks=_end_checks(0.24, 2.6, 3.7), rows=(
        ("adaptation_loss", 100, "<", 1.3),
        ("rew_tracking_lin_vel", 1_000, "in", [8.1, 15.5]),
        ("rew_tracking_ang_vel", 1_000, "in", [3.0, 6.7]),
        ("rew_tracking_lin_vel", 2_000, ">=", 10.0),
        ("rew_tracking_contacts_shaped_force", 2_000, ">=", -10.3),
        ("rew_tracking_lin_vel", 4_000, ">=", 9.9),
    )),
}
DEFAULT_WINDOWS = ((9_900, 10_100), (14_900, 15_100), (19_900, 20_100), RULES["go1"].end)
GO2_WINDOWS = (*DEFAULT_WINDOWS[:2], RULES["go2"].end)


class _MetricsUnpickler(pickle.Unpickler):
    """Resolve just the two dill helpers used by the trusted WTW release."""

    def find_class(self, module, name):
        if (module, name) == ("dill._dill", "_get_attr"):
            return getattr
        if (module, name) == ("dill._dill", "_import_module"):
            return importlib.import_module
        if module.partition(".")[0] == "dill":
            raise pickle.UnpicklingError(f"Unsupported dill global {module}.{name}")
        return super().find_class(module, name)


def load_jsonl(path: str | Path | bytes) -> list[dict]:
    """Read a training log from a path or the exact bytes hashed for a report."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def load_wtw_metrics(path: str | Path | bytes) -> list[dict]:
    """Read a trusted metrics.pkl stream from a path or its captured bytes."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    stream = io.BytesIO(data)
    rows = []
    while stream.tell() < len(data):
        rows.append(_MetricsUnpickler(stream).load())
    return rows


def _key(name):
    return "adaptation_loss/mean" if name == "adaptation_loss" else f"train/episode/{name}/mean"


# DEVIATION: reject nonnumeric JSON values, including bools, before any scoring or reporting.
def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _value(row, key):
    value = row.get(key)
    return float(value) if _finite_real(value) else None


def _window(rows, bounds):
    lo, hi = bounds
    return [row for row in rows if _finite_real(row["iterations"]) and lo <= row["iterations"] <= hi]


def _mean(rows, key):
    values = [_value(row, key) for row in rows if key in row]
    return mean(values) if values and None not in values else None


def _passes(value, op, limit):
    if value is None or limit is None:
        return False
    if op == "in":
        return limit[0] <= value <= limit[1]
    return {"<": operator.lt, ">": operator.gt, ">=": operator.ge}[op](value, limit)


def _check(name, primary, band, status, *, iteration=None, window=None, window_value=None,
           reference=None, reference_window=None, **extra):
    return dict(name=name, iteration=iteration, window=window, primary=primary, window_value=window_value,
                reference=reference, reference_window=reference_window, band=band, status=status, **extra)


def _row_check(run, ref, reached, name, iteration, op, limit):
    key = _key(name)
    window = (iteration - 50, iteration + 50)
    primary = _value(run.get(iteration, {}), key)
    average = _mean(_window(run.values(), window), key)
    readings = dict(iteration=iteration, window=window, window_value=average,
                    reference=_value(ref.get(iteration, {}), key),
                    reference_window=_mean(_window(ref.values(), window), key))
    if reached < iteration:
        status = "pending"
    elif primary is None or limit is None:
        status = "fail"
        readings["note"] = f"Missing or nonfinite {key} at iteration {0 if limit is None else iteration}"
    elif average is None:
        status = "fail"
        readings["note"] = f"Nonfinite {key} in window {window}"
    else:
        passed = _passes(primary, op, limit)
        status = "pass" if passed else "fail"
        if passed != _passes(average, op, limit):
            status = "marginal"
    return _check(name, primary, f"{op} {limit}", status, **readings)


def _first_crossing(rows):
    key = _key(AREA)
    return min((i for i, row in rows.items() if (value := _value(row, key)) is not None and value > EXPANSION),
               default=None)


def _end_mean(rows, key, end):
    # Require each of the 11 distinct labels, even if a run continued past its target.
    values = [_value(rows.get(i, {}), key) for i in range(end[0], end[1] + 1, 10)]
    return mean(values) if None not in values else None


def _reference_checks(run, ref, reached, rules: _Rules):
    checks = [_row_check(run, ref or {}, reached, *rule) for rule in rules.rows]
    first = _first_crossing(run)
    if first is None:
        status = "pending" if reached < rules.crossing else "fail"
    else:
        status = "pass" if first <= rules.crossing else "fail"
    checks.append(_check(f"first {AREA} > {EXPANSION}", first, f"<= {rules.crossing}", status,
                         iteration=rules.crossing, reference=_first_crossing(ref or {})))
    end = rules.end
    for name, op, limit in rules.end_checks:
        value = _end_mean(run, _key(name), end)
        reference = _end_mean(ref, _key(name), end) if ref is not None else None
        check = _check(name, value, f"{op} {limit}", "pass" if _passes(value, op, limit) else "fail",
                       window=end, reference=reference)
        if reached < end[1]:
            check["status"] = "pending"
        elif value is None or (ref is not None and reference is None):
            source = "run" if value is None else "reference"
            check.update(status="fail", note=f"Need all 11 finite readings in the {source} end window")
        checks.append(check)
    return checks


def _mini_cheetah_checks(run, last, reached):
    logged = "pass" if last >= 10_000 else "fail"
    checks = [
        _check("logged iterations", last, ">= 10000", "pending" if reached < 10_000 else logged, iteration=10_000),
    ]
    key = _key("adaptation_loss")
    initial_window = (0, 490)
    initial_mean = _mean(_window(run.values(), initial_window), key)
    row_zero = _value(run.get(0, {}), key)
    for name, window, band, baseline, source in (
        ("adaptation_loss_early", (1_000, 1_990), "< mean 0-490", initial_mean, f"in window {initial_window}"),
        ("adaptation_loss_late", (9_500, 9_990), "< row 0", row_zero, "at iteration 0"),
    ):
        primary = _mean(_window(run.values(), window), key)
        status = "pass" if _passes(primary, "<", baseline) else "fail"
        check = _check(name, primary, band, status, window=window, baseline=baseline)
        if reached < window[1]:
            check["status"] = "pending"
        elif primary is None or baseline is None:
            where = source if baseline is None else f"in window {window}"
            check["note"] = f"Missing or nonfinite {key} {where}"
        checks.append(check)

    initial_area = _value(run.get(0, {}), _key(AREA))
    area = _row_check(run, {}, reached, AREA, 15_000, ">", initial_area)
    area.update(band="> row 0", baseline=initial_area)
    checks.append(area)
    return checks


def _finite_check(rows):
    for row in rows:
        for key, value in row.items():
            if not _finite_real(value):
                return _check("finite", False, "all scalars", "fail",
                              note=f"Expected a finite real number for {key} at iteration {row['iterations']}")
    return _check("finite", True, "all scalars", "pass")


def _index(rows):
    # Nonfinite labels must fail the finite check without leaking NaN/Inf into JSON.
    return {r["iterations"]: r for r in rows if _finite_real(r["iterations"])}


def score(run_rows: list[dict], robot: str, reference_rows: list[dict] | None = None,
          checkpoint_iteration: int | None = None, *, target_iterations: int = 25_000) -> dict:
    """Score zero-based training logs, with a configurable completion target for Mini Cheetah.

    Row checks compare both the named row and its inclusive ±50-iteration mean.
    Window-only checks store the mean as the primary reading.
    """
    run = _index(run_rows)
    last = max(run, default=-1)
    # A checkpoint can prove that a missing log row is overdue.
    reached = max(last, checkpoint_iteration) if checkpoint_iteration is not None else last
    if robot in RULES:
        rules = RULES[robot]
        ref = _index(reference_rows) if reference_rows is not None else None
        checks = _reference_checks(run, ref, reached, rules)
        target = rules.target
    elif robot == "mini_cheetah":
        checks = _mini_cheetah_checks(run, last, reached)
        target = target_iterations
    else:
        raise ValueError(f"Unknown robot: {robot}")

    checks.append(_finite_check(run_rows))

    final_log = (target - 1) // 10 * 10
    if reached < final_log:
        status = "pending"
    elif last >= final_log and checkpoint_iteration is not None and checkpoint_iteration >= target - 1:
        status = "pass"
    else:
        status = "fail"
    checks.append(_check("completion", last, f"log >= {final_log}, checkpoint >= {target - 1}", status,
                         iteration=target - 1, checkpoint_iteration=checkpoint_iteration))

    statuses = {check["status"] for check in checks}
    overall = "pass"
    for status in ("fail", "pending", "marginal"):
        if status in statuses:
            overall = "incomplete" if status == "pending" else status
            break
    return dict(robot=robot, checks=checks, overall_status=overall)


# DEVIATION: descriptive training regimes, kept separate from the acceptance checks.
def _sequences(rows, matches):
    """Yield first and last iteration, row count and censoring for each maximal matching sequence."""
    count = 0
    for i, row in enumerate(rows):
        if _finite_real(row["iterations"]) and matches(row):
            count += 1
        elif count:
            yield rows[i - count]["iterations"], rows[i - 1]["iterations"], count, False
            count = 0
    if count:
        yield rows[-count]["iterations"], rows[-1]["iterations"], count, True


def _regime_flags(rows, clip_actions):
    def clipped(row):
        low = _value(row, _key("min_action"))
        high = _value(row, _key("max_action"))
        return (low is not None and high is not None
                and abs(low + clip_actions) <= 1e-3 and abs(high - clip_actions) <= 1e-3)

    def joint_limit(row):
        return _passes(_value(row, _key("rew_dof_pos_limits")), "<", -1)

    def low_tracking(row):
        return _passes(_value(row, _key("rew_tracking_lin_vel")), "<", 11)

    clip_onset = joint_limit_onset = tracking_drop = None
    tracking_censored = False
    excursions = []
    for start, end, count, censored in _sequences(rows, clipped):
        if censored:
            clip_onset = start
        elif count >= 10:
            excursions.append([start, end])
    for start, _, _, censored in _sequences(rows, joint_limit):
        if censored:
            joint_limit_onset = start
    for start, _, count, censored in _sequences(rows, low_tracking):
        # Ignore a sequence that started before or at 4,000 even if it continued past it.
        if start > 4_000 and count >= 10:
            tracking_drop = start
            tracking_censored = censored
            break
    return dict(clip_onset=clip_onset, joint_limit_onset=joint_limit_onset,
                tracking_drop=tracking_drop, excursions=excursions,
                censored=dict(clip_onset=clip_onset is not None, joint_limit_onset=joint_limit_onset is not None,
                              tracking_drop=tracking_censored))


def regime(run_rows: list[dict], reference_rows: list[dict] | None = None, *,
           clip_actions: float = 10., reference_clip_actions: float = 10.) -> dict:
    """Describe clipping, joint limits and tracking in log order, across the full logs."""
    return dict(note="These indicators are descriptive and do not affect checks or overall_status. "
                     "Censored sequences reach the last logged row.",
                run=_regime_flags(run_rows, clip_actions),
                reference=_regime_flags(reference_rows, reference_clip_actions) if reference_rows is not None else None)


def term_table(run_rows: list[dict], reference_rows: list[dict] | None = None, windows=None, *,
               robot: str = "go1") -> list[dict]:
    """Compare diagnostic episode means in each inclusive iteration window."""
    if windows is None:
        windows = GO2_WINDOWS if robot == "go2" else DEFAULT_WINDOWS
    reference_rows = reference_rows or []
    prefixes = ("train/episode/rew_", "train/episode/command_area_", "train/episode/max_command_")
    keys = sorted({key for rows in (run_rows, reference_rows) for row in rows for key in row if key.startswith(prefixes)})
    table = []
    for window in windows:
        run = _window(run_rows, window)
        ref = _window(reference_rows, window)
        terms = {key: dict(run=_mean(run, key), reference=_mean(ref, key)) for key in keys}
        table.append(dict(window=window, terms=terms))
    return table
