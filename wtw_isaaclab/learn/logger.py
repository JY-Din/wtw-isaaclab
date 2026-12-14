"""Local WTW scalar summaries, parameters and curriculum records."""

import json
import pickle
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path

import yaml
from torch.utils.tensorboard import SummaryWriter


def load_pkl_stream(path: str | Path) -> list:
    """Read consecutive pickle records from a trusted WTW run."""
    records = []
    with Path(path).open("rb") as stream:
        while True:
            try:
                records.append(pickle.load(stream))
            except EOFError:
                return records


class Logger:
    """Accumulate scalar samples until the next JSONL and TensorBoard summary."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.run_dir / "tb"))
        self.samples = defaultdict(list)
        self.on_summary: Callable[[dict], None] | None = None

    def store_metrics(self, prefix: str | None = None, **values):
        """Record scalar numbers or single-element tensors under an optional prefix."""
        for key, value in values.items():
            self.samples[f"{prefix}/{key}" if prefix else key].append(float(value))

    def log_metrics_summary(self, step: int, key_values: dict):
        """Write sample means and counters at the given zero-based iteration."""
        row = {f"{key}/mean": sum(xs) / len(xs) for key, xs in self.samples.items()}
        row.update(key_values)
        with (self.run_dir / "metrics.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        for key, value in row.items():
            self.writer.add_scalar(key, value, step)
        self.writer.flush()
        self.samples.clear()
        if self.on_summary is not None:
            self.on_summary(row)

    def save_params(self, **dicts):
        """Write named configuration dataclasses or mappings as YAML."""
        params = {key: asdict(val) if is_dataclass(val) else val for key, val in dicts.items()}
        (self.run_dir / "parameters.yaml").write_text(yaml.safe_dump(params))

    def append_pkl(self, relpath: str | Path, obj):
        """Append one record relative to the run directory."""
        path = self.run_dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as stream:
            pickle.dump(obj, stream)

    load_pkl_stream = staticmethod(load_pkl_stream)

    def close(self):
        """Flush and close TensorBoard output."""
        self.writer.close()
