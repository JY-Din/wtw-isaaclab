"""Enforce the simulator boundary for package code and CPU tests."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"isaaclab", "isaacsim", "omni", "pxr", "carb"}
SIM_MODULES = {"wtw_isaaclab.assets.robots", "wtw_isaaclab.assets.usd_tools"}
SIM_MODULES.update(f"wtw_isaaclab.envs.{name}" for name in (
    "wtw_env", "wtw_env_cfg", "go1_env_cfg", "mini_cheetah_env_cfg", "go2_env_cfg"
))


def _pure_modules(directory):
    for path in directory.rglob("*.py"):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        if module not in SIM_MODULES:
            yield path, module


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Attribute) and node.func.attr in {"import_module", "__import__"}
            or isinstance(node.func, ast.Name) and node.func.id in {"import_module", "__import__"}
        ):
            arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                continue
            names = [arg.value]
        else:
            continue
        for name in names:
            yield node.lineno, name


def test_no_sim_imports():
    for directory in (ROOT / "wtw_isaaclab", ROOT / "tests/unit"):
        for path, module in _pure_modules(directory):
            for line, name in _imports(ast.parse(path.read_text()), module.rpartition(".")[0]):
                assert name.partition(".")[0] not in FORBIDDEN, (path, line, name)
                assert name not in SIM_MODULES, (path, line, name)


def test_literal_dynamic_imports():
    tree = ast.parse('importlib.import_module("isaaclab.sim")\n__import__("pxr")')
    assert list(_imports(tree, "")) == [(1, "isaaclab.sim"), (2, "pxr")]


def test_pure_modules_in_fresh_interpreter():
    modules = sorted(module.removesuffix(".__init__") for _, module in _pure_modules(ROOT / "wtw_isaaclab"))
    assert "wtw_isaaclab.eval.final_policy" in modules
    script = """
import importlib
import sys

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in forbidden:
            raise SystemExit(f'{module} attempted to load {fullname}')

forbidden = set(sys.argv[1].split(','))
sys.meta_path.insert(0, Blocker())
for module in sys.argv[2:]:
    importlib.import_module(module)
"""
    subprocess.run([sys.executable, "-c", script, ",".join(FORBIDDEN), *modules], cwd=ROOT, check=True)
