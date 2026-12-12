"""Enforce the simulator boundary for package code and CPU tests."""

import ast
from importlib.util import resolve_name
from pathlib import Path


def test_no_sim_imports():
    root = Path(__file__).resolve().parents[2]
    forbidden = {"isaaclab", "isaacsim", "omni", "pxr", "carb"}
    sim_modules = {"wtw_isaaclab.assets.robots", "wtw_isaaclab.assets.usd_tools"}
    sim_modules.update(f"wtw_isaaclab.envs.{name}" for name in (
        "wtw_env", "wtw_env_cfg", "go1_env_cfg", "mini_cheetah_env_cfg"
    ))
    for directory in (root / "wtw_isaaclab", root / "tests/unit"):
        for path in directory.rglob("*.py"):
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            if module in sim_modules:
                continue
            package = module.rpartition(".")[0]
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = resolve_name("." * node.level + (node.module or ""), package)
                    names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    assert name.partition(".")[0] not in forbidden, (path, node.lineno, name)
                    assert name not in sim_modules, (path, node.lineno, name)
