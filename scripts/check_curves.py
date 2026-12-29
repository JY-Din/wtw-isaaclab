"""Score Go1, Go2 or Mini Cheetah training curves on CPU against ACCEPTANCE_METRICS v4."""

import argparse
import hashlib
import json
import math
import pickle
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab.eval.config import GO2_REFERENCE, RELEASE, ROOT, refuse_go2_source, run_robot
from wtw_isaaclab.eval.curves import load_jsonl, load_wtw_metrics, regime, score, term_table
from wtw_isaaclab.eval.policy import checkpoint_iteration
from wtw_isaaclab.eval.report import CRITERIA_VERSION, write_report
from wtw_isaaclab.provenance import code_identity


def _text(value):
    return "-" if value is None else str(value)


# DEVIATION: read each log's own clipping limit for the regime report when available.
def _clip_actions(log: Path | None) -> float:
    if log is None:
        return 10.
    path = log.with_name("wtw_cfg.yaml")
    refuse_go2_source(path)
    try:
        cfg = yaml.safe_load(path.read_text())
        limit = cfg["normalization"]["clip_actions"]
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        return 10.
    return float(limit) if type(limit) in (int, float) and math.isfinite(limit) and limit > 0 else 10.


def display(report: dict) -> None:
    """Print both readings, their reference counterparts and the diagnostic terms."""
    print(f"{'Check':36} {'Iteration':>11} {'Primary':>21} {'Mean ±50':>21} "
          f"{'WTW':>21} {'WTW mean ±50':>21}  {'Band':24} Status")
    for row in report["checks"]:
        at = _text(row["iteration"])
        if row["window"] and row["iteration"] is None:
            at = "-".join(map(str, row["window"]))
        primary = _text(row["primary"])
        if "checkpoint_iteration" in row:
            primary += " / " + _text(row["checkpoint_iteration"])
        band = row["band"]
        if "baseline" in row:
            band += f" ({_text(row['baseline'])})"
        print(f"{row['name']:36} {at:>11} {primary:>21} {_text(row['window_value']):>21} "
              f"{_text(row['reference']):>21} {_text(row['reference_window']):>21}  {band:24} {row['status']}")
        if row.get("note"):
            print("  ", row["note"])
    print("Overall", report["overall_status"])
    # DEVIATION: show the descriptive flags separately from the scored rows.
    print("\nRegime", report["regime"]["note"])
    for source in ("run", "reference"):
        if report["regime"][source] is not None:
            print(f"  {source}", json.dumps(report["regime"][source]))
    for block in report["term_table"]:
        lo, hi = block["window"]
        print(f"\n{f'Term means {lo}-{hi}':40} {'Run':>24} {'WTW':>24}")
        for key, values in block["terms"].items():
            name = key.removeprefix("train/episode/").removesuffix("/mean")
            print(f"{name:40} {_text(values['run']):>24} {_text(values['reference']):>24}")


def main() -> None:
    """Score and save the exact log snapshots identified by the report hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--robot", choices=("go1", "go2", "mini_cheetah"), help="Defaults to run_info.json")
    parser.add_argument("--reference", type=Path, help="JSONL log or trusted Go1 metrics.pkl (defaults to the release)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit 1 unless every check passes")
    args = parser.parse_args()
    try:
        log = args.run_dir / "metrics.jsonl"
        refuse_go2_source(log)
        robot = args.robot or run_robot(args.run_dir)
        reference = args.reference
        if reference is None and robot == "go1":
            reference = RELEASE / "metrics.pkl"
        if reference is None and robot == "go2":
            reference = GO2_REFERENCE / "metrics.jsonl"
            if not reference.is_file():
                parser.error(f"Missing {reference}, run scripts/import_go2_reference.py first")
        out = args.out or Path("runs/eval") / f"curves_{robot}_{datetime.now():%Y%m%d-%H%M%S}.json"
        # The training process may append a row while we load the reference.
        data = log.read_bytes()
        rows = load_jsonl(data)
        hashes = {"metrics.jsonl": hashlib.sha256(data).hexdigest()}
        ref = None
        if reference is not None:
            refuse_go2_source(reference)
            if out.resolve() == reference.resolve():
                parser.error("--out would overwrite the reference log")
            if reference.suffix not in (".jsonl", ".pkl"):
                parser.error("--reference requires a JSONL log or a trusted Go1 metrics.pkl")
            data = reference.read_bytes()
            if reference.suffix == ".jsonl":
                ref = load_jsonl(data)
                hashes["reference/metrics.jsonl"] = hashlib.sha256(data).hexdigest()
            else:
                ref = load_wtw_metrics(data)
                hashes["metrics.pkl"] = hashlib.sha256(data).hexdigest()
        checkpoints = args.run_dir / "checkpoints"
        refuse_go2_source(checkpoints / "ac_weights_last.pt")
        iteration = checkpoint_iteration(checkpoints)
        report = score(rows, robot, ref, iteration)
        report["provenance"] = dict(
            criteria_version=CRITERIA_VERSION, run_dir=str(args.run_dir.resolve()), code=code_identity(ROOT),
            reference=str(reference.resolve()) if reference else None, sha256=hashes, checkpoint_iteration=iteration,
        )
        # DEVIATION: add regime diagnostics only after the verdict is final.
        report["regime"] = regime(rows, ref, clip_actions=_clip_actions(log),
                                  reference_clip_actions=_clip_actions(reference))
        report["term_table"] = term_table(rows, ref, robot=robot)
        write_report(out, report)
    except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
    display(report)
    print("Report", out)
    if args.strict and report["overall_status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
