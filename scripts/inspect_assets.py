"""Build and validate WTW robots on a local ground plane."""

import argparse
import json
import sys
from pathlib import Path
from pprint import pprint

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inspect_one(spec, args):
    """Spawn one robot and collect SI measurements after PhysX initialization."""
    import isaaclab.sim as sim
    from isaaclab.assets import Articulation
    from pxr import UsdGeom, UsdPhysics

    from wtw_isaaclab.assets.robots import build_robot_usd, check_robot, inspect_robot, robot_articulation_cfg
    from wtw_isaaclab.config.wtw_cfg import go1_cfg, mini_cheetah_cfg

    path = build_robot_usd(spec, force=args.force_rebuild)
    init = (go1_cfg() if spec.name == "go1" else mini_cheetah_cfg()).init_state
    with sim.build_simulation_context(device=args.device, dt=0.005) as context:
        plane = UsdGeom.Plane.Define(sim.get_current_stage(), "/World/Ground")
        plane.CreateAxisAttr("Z")
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        cfg = robot_articulation_cfg(
            spec, usd_path=path, init_pos=tuple(init.pos), default_joint_angles=init.default_joint_angles,
            prim_path="/World/Robot"
        )
        robot = Articulation(cfg)
        context.reset()
        report = inspect_robot(robot, spec, path)
        report["problems"] = check_robot(report, spec)
        pprint(report, sort_dicts=False, width=120)
        return report


def main() -> int:
    """Parse script and launcher options before starting headless Kit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("go1", "mini_cheetah", "all"), default="all")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--force-rebuild", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    sys.argv = [sys.argv[0]]  # ISSUE-007
    from wtw_isaaclab.app_utils import arm_exit_watchdog
    from wtw_isaaclab.assets.specs import get_spec

    names = ("go1", "mini_cheetah") if args.robot == "all" else (args.robot,)

    with launch_simulation(SimulationCfg(device=args.device), args):
        try:
            reports = {name: inspect_one(get_spec(name), args) for name in names}
            if args.json:
                args.json.write_text(json.dumps(reports, indent=2) + "\n")
            return int(any(report["problems"] for report in reports.values()))
        finally:
            arm_exit_watchdog()


if __name__ == "__main__":
    sys.exit(main())
