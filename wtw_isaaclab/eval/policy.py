"""WTW student inference from an exported pair or a numbered training checkpoint."""

import hashlib
import io
import json
import pickle
from pathlib import Path
from typing import Self

import torch
import yaml
from torch import Tensor

from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg

from .config import refuse_go2_source

FILES = ("adaptation_module_latest.jit", "body_latest.jit")


class _StudentPolicy:
    """Expose the raw mean and adaptation estimate from the same forward pass."""

    _modules: tuple[torch.nn.Module, ...]
    adapt: torch.nn.Module
    body: torch.nn.Module
    device: str | torch.device
    sha256: dict[str, str]
    latent: Tensor | None = None
    action_mean: Tensor | None = None

    def to(self, device: str | torch.device) -> Self:
        """Move the verified modules to the rollout device without reopening files."""
        for module in self._modules:
            module.to(device)
        self.latent = self.action_mean = None
        self.device = device
        return self

    def model_sha256(self) -> str:
        """Hash live parameters and buffers to detect weight changes during a rollout."""
        digest = hashlib.sha256()
        for module in self._modules:
            for name, value in module.state_dict().items():
                digest.update(name.encode())
                digest.update(value.cpu().contiguous().numpy())
        return digest.hexdigest()

    @torch.inference_mode()
    def __call__(self, obs: dict, info: dict | None = None) -> Tensor:
        history = obs["obs_history"].to(self.device)
        self.latent = self.adapt(history)
        if info is not None:
            info["latent"] = self.latent
        self.action_mean = self.body(torch.cat((history, self.latent), dim=-1))
        return self.action_mean


class JitPolicy(_StudentPolicy):
    """Run WTW's two-part TorchScript export."""

    def __init__(self, checkpoint_dir: Path, device: str | torch.device):
        # DEVIATION: keep both modules and history on the requested device instead of CPU.
        self.device = device
        self.sha256 = {}

        def load(name: str):
            refuse_go2_source(checkpoint_dir / name)
            data = (checkpoint_dir / name).read_bytes()
            self.sha256[name] = hashlib.sha256(data).hexdigest()
            return torch.jit.load(io.BytesIO(data), map_location=device).eval()

        self.adapt, self.body = map(load, FILES)
        self._modules = (self.adapt, self.body)


def load_jit_policy(checkpoint_dir: str | Path, device: str | torch.device) -> JitPolicy:
    """Load a trusted WTW or Runner checkpoint pair."""
    return JitPolicy(Path(checkpoint_dir), device)


def available_iterations(run_dir: str | Path) -> list[int]:
    """List numbered checkpoints in the run, excluding the unnumbered last copy."""
    folder = Path(run_dir) / "checkpoints"
    refuse_go2_source(folder)
    iterations = []
    for path in folder.glob("ac_weights_[0-9]*.pt"):
        suffix = path.stem.removeprefix("ac_weights_")
        if suffix.isdecimal() and suffix == f"{int(suffix):06d}":
            refuse_go2_source(path)
            if path.is_file():
                iterations.append(int(suffix))
    return sorted(iterations)


def checkpoint_path(run_dir: str | Path, iteration: int) -> Path:
    """Resolve an exact iteration and show the other choices on failure."""
    path = Path(run_dir) / "checkpoints" / f"ac_weights_{iteration:06d}.pt"
    refuse_go2_source(path)
    if iteration < 0 or not path.is_file():
        choices = ", ".join(map(str, available_iterations(run_dir))) or "none"
        raise FileNotFoundError(f"Missing checkpoint {path}. Available iterations: {choices}")
    return path


def _load_model(run_dir: Path, weights: Path | io.BytesIO) -> ActorCritic:
    """Rebuild the saved architecture on CPU without consuming the rollout RNG."""
    parameters, config = run_dir / "parameters.yaml", run_dir / "wtw_cfg.yaml"
    if isinstance(weights, Path):
        refuse_go2_source(weights)
    refuse_go2_source(parameters)
    refuse_go2_source(config)
    ac = ACCfg(**yaml.safe_load(parameters.read_text())["AC_Args"])
    env = yaml.safe_load(config.read_text())["env"]
    width = env["num_observations"] * env["num_observation_history"]
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = ActorCritic(env["num_observations"], env["num_privileged_obs"], width, env["num_actions"], ac)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


class CheckpointPolicy(_StudentPolicy):
    """Use the student's mean, or sample with its learned std and a caller-seeded generator."""

    def __init__(self, run_dir: str | Path, iteration: int, *, device: str | torch.device = "cpu",
                 generator: torch.Generator | None = None):
        path = checkpoint_path(run_dir, iteration)
        data = path.read_bytes()
        self.sha256 = {path.name: hashlib.sha256(data).hexdigest()}
        self.model = _load_model(Path(run_dir), io.BytesIO(data)).requires_grad_(False)
        self.adapt, self.body = self.model.adaptation_module, self.model.actor_body
        self._modules = (self.model,)
        self.generator = generator
        self.to(device)

    @torch.inference_mode()
    def __call__(self, obs: dict, info: dict | None = None) -> Tensor:
        mean = super().__call__(obs, info)
        if self.generator is None:
            return mean
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=self.generator.device, generator=self.generator)
        return mean + self.model.std * noise.to(mean.device)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_iteration(checkpoint_dir: str | Path) -> int | None:
    """Identify the numbered byte copy of last, requiring agreement with any sidecar."""
    folder = Path(checkpoint_dir)
    last = folder / "ac_weights_last.pt"
    refuse_go2_source(last)
    if not last.is_file():
        return None
    sidecar = last.with_suffix(".json")
    refuse_go2_source(sidecar)
    if sidecar.exists():
        try:
            iteration = json.loads(sidecar.read_text())["iteration"]
        except (KeyError, TypeError, ValueError):
            return None
        if type(iteration) is not int or iteration < 0:
            return None
        candidates = [folder / f"ac_weights_{iteration:06d}.pt"]
    else:
        # Older runs usually match the newest checkpoint. Check its bytes first.
        candidates = sorted(folder.glob("ac_weights_" + "[0-9]" * 6 + ".pt"), reverse=True)

    size = last.stat().st_size
    digest = None
    for path in candidates:
        refuse_go2_source(path)
        if path.is_file() and path.stat().st_size == size:
            if digest is None:
                digest = _sha256(last)
            if _sha256(path) == digest:
                return int(path.stem.removeprefix("ac_weights_"))
    return None


@torch.inference_mode()
def jit_matches_weights(run_dir: str | Path, checkpoint_dir: str | Path, *, policy: JitPolicy | None = None) -> bool:
    """Compare the exported actions with the saved student's on 16 seeded CPU histories.

    Pass a CPU policy to evaluate the same pair later without rereading it.
    """
    run_dir, checkpoint_dir = Path(run_dir), Path(checkpoint_dir)
    try:
        model = _load_model(run_dir, checkpoint_dir / "ac_weights_last.pt")
        if policy is None:
            policy = load_jit_policy(checkpoint_dir, "cpu")
        history = torch.randn(16, model.num_obs_history, generator=torch.Generator().manual_seed(1), device="cpu")
        expected = model.act_student(history)
        actual = policy({"obs_history": history})
        return actual.shape == expected.shape and torch.allclose(actual, expected, atol=1e-6)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, yaml.YAMLError):
        # Missing, unreadable or incompatible artifacts cannot establish identity.
        return False
