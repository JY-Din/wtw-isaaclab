"""Criteria v4 on synthetic training logs and the released reference logs."""

import hashlib
import json
import pickle
import sys

import pytest

from wtw_isaaclab.eval.config import GO2_ROOT, RELEASE, ROOT
from wtw_isaaclab.eval.curves import load_jsonl, load_wtw_metrics, regime, score, term_table
from wtw_isaaclab.eval.report import CRITERIA_VERSION

LOSS = "adaptation_loss/mean"
LIN = "train/episode/rew_tracking_lin_vel/mean"
ANG = "train/episode/rew_tracking_ang_vel/mean"
FORCE = "train/episode/rew_tracking_contacts_shaped_force/mean"
TROT = "train/episode/command_area_trot/mean"
SPEED = "train/episode/max_command_x_vel/mean"
YAW = "train/episode/max_command_yaw_vel/mean"
MIN_ACTION = "train/episode/min_action/mean"
MAX_ACTION = "train/episode/max_action/mean"
JOINT = "train/episode/rew_dof_pos_limits/mean"


def go1_log():
    """Provide only the windows and crossings needed for a complete pass."""
    rows = [{"iterations": i, LOSS: 1.0} for i in range(50, 151, 10)]
    rows += [{"iterations": 1_000, LIN: 5.5, ANG: 4.5}]
    rows += [{"iterations": i, LIN: 9.5, FORCE: -9.0} for i in range(1_950, 2_051, 10)]
    rows += [{"iterations": 4_000, LIN: 10.5, TROT: 0.0567}, {"iterations": 6_000, TROT: 0.057}]
    areas = {f"train/episode/command_area_{gait}/mean": 0.06 for gait in ("pronk", "pace", "bound")}
    rows += [{"iterations": i, **areas, TROT: 0.15, SPEED: 2.2, YAW: 2.5} for i in range(24_890, 25_000, 10)]
    return rows


def go2_log():
    """Pass §7.3 on its inclusive limits, with the first crossing at the deadline."""
    rows = [{"iterations": 100, LOSS: 1.2}, {"iterations": 1_000, LIN: 8.1, ANG: 6.7},
            {"iterations": 2_000, LIN: 10.0, FORCE: -10.3}, {"iterations": 2_690, TROT: 0.0567},
            {"iterations": 2_700, TROT: 0.057}, {"iterations": 4_000, LIN: 9.9}]
    areas = {f"train/episode/command_area_{gait}/mean": 0.06 for gait in ("pronk", "pace", "bound")}
    rows += [{"iterations": i, **areas, TROT: 0.24, SPEED: 2.6, YAW: 3.7} for i in range(19_890, 20_000, 10)]
    return rows


reference_logs = pytest.mark.parametrize("robot,make_log,target", [
    ("go1", go1_log, 25_000), ("go2", go2_log, 20_000),
])


def check(report, name, iteration=None):
    matches = [c for c in report["checks"] if c["name"] == name and c["iteration"] == iteration]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("primary,others,status", [
    (1., 1., "pass"), (1.5, 1.5, "fail"), (1., 2., "marginal"), (2., 1., "marginal"),
])
def test_row_and_overall(primary, others, status):
    rows = go1_log()
    for row in rows:
        if LOSS in row:
            row[LOSS] = primary if row["iterations"] == 100 else others
    rows.insert(0, {"iterations": 40, LOSS: 100.})
    report = score(rows, "go1", checkpoint_iteration=24_999)
    result = check(report, "adaptation_loss", 100)
    assert result["primary"] == primary
    assert result["window_value"] == pytest.approx((primary + 10 * others) / 11)
    assert result["status"] == report["overall_status"] == status


@pytest.mark.parametrize("key,iteration,good,bad", [
    (LOSS, 100, 1.2, 1.3),
    (LIN, 1_000, 8.1, 8.09), (LIN, 1_000, 15.5, 15.51),
    (ANG, 1_000, 3.0, 2.99), (ANG, 1_000, 6.7, 6.71),
    (LIN, 2_000, 10.0, 9.99), (FORCE, 2_000, -10.3, -10.31), (LIN, 4_000, 9.9, 9.89),
])
def test_go2_rows(key, iteration, good, bad):
    name = key.removeprefix("train/episode/").removesuffix("/mean")
    other = 1.5 if key == LOSS else bad
    rows = [{"iterations": iteration - 50, key: other}]
    assert check(score(rows, "go2"), name, iteration)["status"] == "pending"
    rows.append({"iterations": iteration, key: good})
    result = check(score(rows, "go2"), name, iteration)
    assert result["primary"] == good and result["window_value"] == pytest.approx((good + other) / 2)
    assert result["status"] == "marginal"
    for value, status in ((good, "pass"), (bad, "fail")):
        rows[0][key] = rows[1][key] = value
        assert check(score(rows, "go2"), name, iteration)["status"] == status


def test_review_contact_force_and_status_precedence():
    rows = go1_log()
    for row in rows:
        if FORCE in row:
            row[FORCE] = -8.99684 if row["iterations"] == 2_000 else (-9.12515 * 11 + 8.99684) / 10
    report = score(rows, "go1", checkpoint_iteration=24_999)
    result = check(report, "rew_tracking_contacts_shaped_force", 2_000)
    assert result["primary"] == -8.99684
    assert result["window_value"] == pytest.approx(-9.12515)
    assert result["status"] == report["overall_status"] == "marginal"
    short = [row for row in rows if row["iterations"] <= 4_000]
    assert score(short, "go1")["overall_status"] == "incomplete"
    short[-1][LIN] = 10.49
    assert score(short, "go1")["overall_status"] == "fail"


def test_missing_named_row():
    rows = go1_log()
    short = score([r for r in rows if r["iterations"] < 2_000], "go1")
    assert check(short, "rew_tracking_lin_vel", 2_000)["status"] == "pending"
    assert short["overall_status"] == "incomplete"
    finished = score([r for r in rows if r["iterations"] != 2_000], "go1", checkpoint_iteration=24_999)
    result = check(finished, "rew_tracking_lin_vel", 2_000)
    assert result["primary"] is None and result["window_value"] == 9.5
    assert result["status"] == "fail" and "2000" in result["note"]


def test_reference_uses_identical_iterations():
    rows, ref = go1_log(), go1_log()
    for r in ref:
        if LOSS in r:
            r[LOSS] = 3. if r["iterations"] == 100 else 4.
        if SPEED in r:
            r[SPEED] = 2. if r["iterations"] == 24_890 else 3.
    ref.append({"iterations": 49_810, SPEED: 100.})
    report = score(rows, "go1", ref, 24_999)
    assert len(report["checks"]) == 16 and report["overall_status"] == "pass"
    row = check(report, "adaptation_loss", 100)
    assert row["reference"] == 3. and row["reference_window"] == pytest.approx(43 / 11)
    end = check(report, "max_command_x_vel")
    assert end["primary"] == 2.2 and end["reference"] == pytest.approx(32 / 11)
    assert end["window"] == (24_890, 24_990)


@pytest.mark.parametrize("missing", ["run", "reference"])
@reference_logs
def test_end_needs_each_distinct_row(missing, robot, make_log, target):
    rows, ref = make_log(), make_log()
    log = rows if missing == "run" else ref
    log[-2] = log[-1].copy()
    report = score(rows, robot, ref, target - 1)
    end = [c for c in report["checks"] if c["window"] == (target - 110, target - 10)]
    assert len(end) == 7 and all(c["status"] == "fail" and missing in c["note"] for c in end)
    partial = score(rows[:-2], robot)
    assert check(partial, "max_command_x_vel")["status"] == "pending"


@reference_logs
def test_finished_run_missing_last_row(robot, make_log, target):
    rows = make_log()[:-1]
    report = score(rows, robot, checkpoint_iteration=target - 1)
    assert check(report, "max_command_yaw_vel")["status"] == "fail"
    assert check(report, "completion", target - 1)["status"] == "fail"
    assert score(rows, robot, checkpoint_iteration=target - 200)["overall_status"] == "incomplete"


@reference_logs
@pytest.mark.parametrize("key", [
    TROT, SPEED, YAW, "train/episode/command_area_pronk/mean",
    "train/episode/command_area_pace/mean", "train/episode/command_area_bound/mean",
])
def test_end_bands(robot, make_log, target, key):
    rows = make_log()
    # Fixtures sit on the inclusive limits. For the strict expansion rule, test equality.
    value = rows[-1][key] - 0.00001 if key in (TROT, SPEED, YAW) else 0.0567
    for row in rows[-11:]:
        row[key] = value
    assert score(rows, robot, checkpoint_iteration=target - 1)["overall_status"] == "fail"


@pytest.mark.parametrize("robot,deadline", [("go1", 6_000), ("go2", 2_700)])
@pytest.mark.parametrize("last_offset,first_offset,status", [
    (10, 0, "pass"), (10, 10, "fail"), (0, None, "fail"), (-10, None, "pending"),
])
def test_first_crossing(robot, deadline, last_offset, first_offset, status):
    first = deadline + first_offset if first_offset is not None else None
    rows = [{"iterations": i, TROT: 0.0568 if first and i >= first else 0.0567}
            for i in range(deadline + last_offset, deadline - 11, -10)]
    result = check(score(rows, robot), "first command_area_trot > 0.0567", deadline)
    assert result["primary"] == first and result["status"] == status


@reference_logs
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_anywhere_fails_and_is_reportable(robot, make_log, target, value):
    rows = make_log()
    rows.insert(0, {"iterations": 0, "unrelated/mean": value})
    report = score(rows, robot, checkpoint_iteration=target - 1)
    assert check(report, "finite")["status"] == report["overall_status"] == "fail"
    rows[-1][YAW] = value
    assert check(score(rows, robot), "max_command_yaw_vel")["primary"] is None
    rows[0] = {"iterations": value}
    assert check(score(rows[:1], robot), "finite")["status"] == "fail"
    json.dumps([score(rows, robot), term_table(rows, robot=robot)], allow_nan=False)


@pytest.mark.parametrize("value", [None, "1", [1], True, False, float("nan"), float("inf")])
@pytest.mark.parametrize("key", ["iterations", YAW, LIN, "train/health/kl_mean/mean"])
def test_finite_check_rejects_invalid_scalars_without_crashing(key, value):
    rows = go1_log()
    rows[-1][key] = value
    report = score(rows, "go1", checkpoint_iteration=24_999)
    result = check(report, "finite")
    assert result["status"] == report["overall_status"] == "fail"
    assert key in result["note"] and f"iteration {rows[-1]['iterations']}" in result["note"]
    json.dumps([report, term_table(rows), regime(rows)], allow_nan=False)


def test_valid_health_keys_pass_finite_check():
    rows = go1_log()
    rows[-1].update({"train/health/kl_mean/mean": 0.01, "train/health/falls/mean": 0,
                     "train/health/episode/rew_dof_pos_limits/mean": -3.5})
    report = score(rows, "go1", checkpoint_iteration=24_999)
    assert check(report, "finite")["status"] == report["overall_status"] == "pass"


@reference_logs
@pytest.mark.parametrize("offset,status", [(None, "fail"), (-2, "fail"), (-1, "pass"), (0, "pass")])
def test_completion(robot, make_log, target, offset, status):
    iteration = target + offset if offset is not None else None
    report = score(make_log(), robot, checkpoint_iteration=iteration)
    assert check(report, "completion", target - 1)["status"] == report["overall_status"] == status


def mini_cheetah_log(early=0.7, late=1.1):
    rows = [{"iterations": 0, LOSS: 2., TROT: 0.07}]
    rows += [{"iterations": i, LOSS: 1.} for i in range(10, 500, 10)]
    rows += [{"iterations": i, LOSS: early} for i in range(1_000, 2_000, 10)]
    rows += [{"iterations": i, LOSS: late} for i in range(9_500, 10_000, 10)]
    rows += [{"iterations": 10_000, LOSS: 100.}, {"iterations": 15_000, TROT: 0.08}]
    return rows


def test_v3_reports_unchanged():
    """Check the complete score() output against both pre-Go2 fixture reports."""
    go1 = score(go1_log(), "go1", go1_log(), 24_999)
    mini = score(mini_cheetah_log(), "mini_cheetah", checkpoint_iteration=15_000)
    # The reports have no provenance, timestamps or file paths until the CLI adds them.
    for report, digest in (
        (go1, "21282c1ad58508226d8a38c915680e53b4e1a2c45f4aadd40a5c6a52b9152802"),
        (mini, "4a38907dd1e0f67137e765e93a2131b3a41e2e9c2a369f4d67b1e4052146b3af"),
    ):
        assert hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest() == digest, report


def test_mini_cheetah_milestones_and_completion():
    rows = mini_cheetah_log()
    partial = score(rows[:-1], "mini_cheetah")
    assert check(partial, "logged iterations", 10_000)["status"] == "pass"
    assert check(partial, "command_area_trot", 15_000)["status"] == "pending"
    assert [c["name"] for c in partial["checks"][:4]] == [
        "logged iterations", "adaptation_loss_early", "adaptation_loss_late", "command_area_trot"]
    assert all(c["name"] != "adaptation_loss" for c in partial["checks"])
    early = check(partial, "adaptation_loss_early")
    late = check(partial, "adaptation_loss_late")
    assert early["status"] == late["status"] == "pass"
    assert early["window"] == (1_000, 1_990) and early["band"] == "< mean 0-490"
    assert early["primary"] == 0.7 and early["baseline"] == 1.02
    assert late["window"] == (9_500, 9_990) and late["band"] == "< row 0"
    assert late["primary"] == 1.1 and late["baseline"] == 2.
    assert score(rows, "mini_cheetah", checkpoint_iteration=15_000)["overall_status"] == "incomplete"

    report = score(rows, "mini_cheetah", checkpoint_iteration=15_000, target_iterations=15_001)
    assert report["overall_status"] == "pass" and all(c["reference"] is None for c in report["checks"])
    rows[-1][TROT] = 0.07
    report = score(rows, "mini_cheetah", checkpoint_iteration=15_000, target_iterations=15_001)
    assert check(report, "command_area_trot", 15_000)["status"] == "fail"


@pytest.mark.parametrize("last,early,late", [
    (1_980, "pending", "pending"), (1_990, "pass", "pending"),
    (9_980, "pass", "pending"), (9_990, "pass", "pass"),
])
def test_mini_cheetah_loss_milestones(last, early, late):
    report = score([row for row in mini_cheetah_log() if row["iterations"] <= last], "mini_cheetah")
    assert check(report, "adaptation_loss_early")["status"] == early
    assert check(report, "adaptation_loss_late")["status"] == late


@pytest.mark.parametrize("early,late,failed", [
    (1.02, 1.1, "adaptation_loss_early"), (1.2, 1.1, "adaptation_loss_early"),
    (0.7, 2., "adaptation_loss_late"), (0.7, 2.1, "adaptation_loss_late"),
])
def test_mini_cheetah_loss_strict_bounds(early, late, failed):
    rows = mini_cheetah_log(early, late)
    report = score(rows, "mini_cheetah", checkpoint_iteration=15_000, target_iterations=15_001)
    assert [c["name"] for c in report["checks"] if c["status"] == "fail"] == [failed]
    assert report["overall_status"] == "fail"


def test_mini_cheetah_missing_row_zero():
    report = score(mini_cheetah_log()[1:], "mini_cheetah")
    assert check(report, "adaptation_loss_early")["status"] == "pass"
    late = check(report, "adaptation_loss_late")
    assert late["baseline"] is None and late["status"] == report["overall_status"] == "fail"
    assert LOSS in late["note"] and "iteration 0" in late["note"]


def test_mini_cheetah_missing_and_nonfinite_windows():
    rows = [{"iterations": 0, LOSS: 2.}, {"iterations": 9_500, LOSS: 1.1}, {"iterations": 9_990, LOSS: float("inf")}]
    report = score(rows, "mini_cheetah")
    for name, window in [("adaptation_loss_early", (1_000, 1_990)), ("adaptation_loss_late", (9_500, 9_990))]:
        result = check(report, name)
        assert result["primary"] is None and result["status"] == "fail"
        assert LOSS in result["note"] and str(window) in result["note"]


def test_term_table_union_windows_and_means():
    rows = [{"iterations": 9_900, LIN: 1., LOSS: 10.}, {"iterations": 10_100, LIN: 2., TROT: 0.1}]
    ref = [{"iterations": 9_890, LIN: 100.}, {"iterations": 10_000, LIN: 3., SPEED: 2.}]
    table = term_table(rows, ref)
    assert [block["window"] for block in table] == [
        (9_900, 10_100), (14_900, 15_100), (19_900, 20_100), (24_890, 24_990)]
    assert table[0]["terms"] == {
        LIN: dict(run=1.5, reference=3.), TROT: dict(run=0.1, reference=None), SPEED: dict(run=None, reference=2.)}
    assert term_table(rows, ref, [(9_900, 9_900)])[0]["terms"][LIN] == dict(run=1., reference=None)


def test_regime_excursions_and_censoring():
    # The first tracking dip spans 4,000. The next ten-row dip recovers, then tracking drops again.
    rows = [{"iterations": i, MIN_ACTION: -9.9995, MAX_ACTION: 10., JOINT: -1.1, LIN: 10.9}
            for i in range(3_900, 4_400, 10)]
    rows[9][MIN_ACTION] = -9.998   # Nine clipped rows are too few for an excursion.
    rows[20][MAX_ACTION] = 9.998  # Exactly ten rows on both limits, then recovery.
    rows[22][LIN] = rows[33][LIN] = 11.
    rows[-2][JOINT] = -1.
    report = regime(rows, rows[:21])
    assert report["run"] == dict(clip_onset=4_110, joint_limit_onset=4_390, tracking_drop=4_130,
                                 excursions=[[4_000, 4_090]],
                                 censored=dict(clip_onset=True, joint_limit_onset=True, tracking_drop=False))
    assert report["reference"] == dict(clip_onset=None, joint_limit_onset=3_900, tracking_drop=None,
                                       excursions=[[4_000, 4_090]],
                                       censored=dict(clip_onset=False, joint_limit_onset=True, tracking_drop=False))
    assert regime(rows[:33])["run"]["censored"]["tracking_drop"] is True


def test_regime_no_onsets_or_reference():
    rows = [{"iterations": 4_010 + i, LIN: 10., MIN_ACTION: -10., JOINT: -1.} for i in range(9)]
    report = regime(rows)
    assert report["reference"] is None
    assert report["run"] == dict(clip_onset=None, joint_limit_onset=None, tracking_drop=None, excursions=[],
                                 censored=dict(clip_onset=False, joint_limit_onset=False, tracking_drop=False))


@pytest.mark.filterwarnings("once:numpy.core._multiarray_umath is deprecated:DeprecationWarning")
@pytest.mark.parametrize("path,expected", [
    (RELEASE / "metrics.pkl", (7_140, 7_430, 7_710)),
    (ROOT / "runs/go1/2026-12-14/train/093259.552543/metrics.jsonl", (21_310, 21_650, 21_840)),
    (ROOT / "runs/go1/2026-12-17/train/161725.469534/metrics.jsonl", (23_850, 23_880, 23_920)),
    (ROOT / "runs/mini_cheetah/2026-12-18/train/040843.006444/metrics.jsonl", (None, None, None)),
])
def test_regime_real_logs(path, expected):
    if not path.is_file():
        pytest.skip(f"Training log unavailable at {path}")
    rows = load_wtw_metrics(path) if path.suffix == ".pkl" else load_jsonl(path)
    flags = regime(rows)["run"]
    assert (flags["clip_onset"], flags["joint_limit_onset"], flags["tracking_drop"]) == expected


@pytest.mark.filterwarnings("once:numpy.core._multiarray_umath is deprecated:DeprecationWarning")
def test_release_log():
    rows = load_wtw_metrics(RELEASE / "metrics.pkl")
    assert len(rows) == 4_982
    assert rows[0]["iterations"] == 0 and rows[-1]["iterations"] == 49_810


def test_go2_release_log():
    path = ROOT / ".sim/scratch/go2_release_metrics.jsonl"
    if not path.is_file():
        pytest.skip("Decoded Go2 release log unavailable")
    rows = load_jsonl(path)
    report = score(rows, "go2", rows, 19_999)
    assert len(report["checks"]) == 16 and all(c["status"] == "pass" for c in report["checks"])
    assert check(report, "first command_area_trot > 0.0567", 2_700)["primary"] == 1_280


@pytest.mark.parametrize("module,name", [("dill._dill", "_other"), ("dill", "_get_attr"), ("dill.other", "_import_module")])
def test_no_other_dill_globals(tmp_path, module, name):
    path = tmp_path / "metrics.pkl"
    path.write_bytes(f"c{module}\n{name}\n.".encode())
    with pytest.raises(pickle.UnpicklingError, match="dill"):
        load_wtw_metrics(path)


def test_cli_hashes_and_strict(tmp_path, monkeypatch, capsys):
    from scripts import check_curves

    run = tmp_path / "run"
    run.mkdir()
    (run / "run_info.json").write_text(json.dumps({"robot": "go1"}))
    (run / "wtw_cfg.yaml").write_text("normalization:\n  clip_actions: 5\n")
    rows = go1_log()
    rows[-1].update({MIN_ACTION: -5., MAX_ACTION: 5., JOINT: -2.})
    log = run / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert load_jsonl(log) == rows
    ref = tmp_path / "metrics.pkl"
    ref.write_bytes(b"".join(pickle.dumps(row) for row in rows))
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["check_curves.py", "--run_dir", str(run), "--reference", str(ref),
                                      "--out", str(out), "--strict"])
    with pytest.raises(SystemExit) as exc:
        check_curves.main()
    assert exc.value.code == 1
    assert json.loads(out.read_text())["overall_status"] == "fail"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir()
    for label in ("024999", "last"):
        (checkpoints / f"ac_weights_{label}.pt").write_bytes(b"same checkpoint")
    check_curves.main()
    report = json.loads(out.read_text())
    assert report["overall_status"] == "pass" and report["term_table"]
    assert report["regime"]["run"]["clip_onset"] == 24_990
    assert report["regime"]["reference"]["clip_onset"] is None  # Defaults to 10.
    assert "do not affect checks or overall_status" in report["regime"]["note"]
    scored = json.loads(json.dumps(score(rows, "go1", rows, 24_999)))
    assert report["checks"] == scored["checks"]
    assert report["overall_status"] == scored["overall_status"]
    meta = report["provenance"]
    assert meta["criteria_version"] == CRITERIA_VERSION and meta["run_dir"] == str(run)
    assert "git_commit" in meta["code"] and meta["checkpoint_iteration"] == 24_999
    assert meta["sha256"] == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (log, ref)}
    printed = capsys.readouterr().out
    assert "Mean ±50" in printed and "Term means 24890-24990" in printed
    assert "Regime" in printed and '"clip_onset": 24990' in printed and '"clip_onset": null' in printed


def test_go2_cli_reference(tmp_path, monkeypatch, capsys):
    from scripts import check_curves

    run, release, out = tmp_path / "run", tmp_path / "release", tmp_path / "report.json"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    for label in ("019999", "last"):
        (checkpoints / f"ac_weights_{label}.pt").write_bytes(b"same checkpoint")
    (run / "run_info.json").write_text(json.dumps({"robot": "go2"}))
    log, reference = run / "metrics.jsonl", release / "metrics.jsonl"
    rows = go2_log()
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(check_curves, "GO2_REFERENCE", release)
    args = ["check_curves.py", "--run_dir", str(run), "--out", str(out), "--strict"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        check_curves.main()
    assert exc.value.code == 2 and "run scripts/import_go2_reference.py first" in capsys.readouterr().err

    release.mkdir()
    rows[0][LOSS] = 0.8
    reference.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for extra in ([], ["--robot", "go2", "--reference", str(reference)]):
        monkeypatch.setattr(sys, "argv", args + extra)
        check_curves.main()
        report = json.loads(out.read_text())
        assert report["overall_status"] == "pass" and report["robot"] == "go2"
        assert check(report, "adaptation_loss", 100)["reference"] == 0.8
        assert [entry["window"] for entry in report["term_table"]] == [
            [9_900, 10_100], [14_900, 15_100], [19_890, 19_990]]
        assert report["provenance"]["sha256"] == {
            "metrics.jsonl": hashlib.sha256(log.read_bytes()).hexdigest(),
            "reference/metrics.jsonl": hashlib.sha256(reference.read_bytes()).hexdigest(),
        }

    link = tmp_path / "metrics.pkl"
    link.symlink_to(GO2_ROOT / "missing.pkl")
    monkeypatch.setattr(sys, "argv", args + ["--reference", str(link)])
    with pytest.raises(SystemExit) as exc:
        check_curves.main()
    assert exc.value.code == 2 and "scripts/import_go2_reference.py" in capsys.readouterr().err
