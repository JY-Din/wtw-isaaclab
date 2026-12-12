import ast
from pathlib import Path


def test_no_sim_imports():
    root = Path(__file__).resolve().parents[2]
    forbidden = {"isaaclab", "isaacsim", "omni", "pxr", "carb"}
    for directory in (root / "wtw_isaaclab", root / "tests/unit"):
        for path in directory.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                assert not forbidden.intersection(name.split(".")[0] for name in names), (path, node.lineno)
