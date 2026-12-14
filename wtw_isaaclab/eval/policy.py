"""WTW's two-part TorchScript policy."""

from pathlib import Path

import torch
from torch import Tensor

FILES = ("adaptation_module_latest.jit", "body_latest.jit")


class JitPolicy:
    """Keep the most recent adaptation estimate available for inspection."""

    def __init__(self, checkpoint_dir: Path, device: str | torch.device):
        # DEVIATION: keep both modules and history on the requested device instead of CPU.
        self.device = device
        self.adapt, self.body = (torch.jit.load(checkpoint_dir / f, map_location=device).eval() for f in FILES)
        self.latent: Tensor | None = None

    @torch.inference_mode()
    def __call__(self, obs: dict, info: dict | None = None) -> Tensor:
        history = obs["obs_history"].to(self.device)
        self.latent = self.adapt(history)
        if info is not None:
            info["latent"] = self.latent
        return self.body(torch.cat((history, self.latent), dim=-1))


def load_jit_policy(checkpoint_dir: str | Path, device: str | torch.device) -> JitPolicy:
    """Load a trusted WTW or Runner checkpoint pair."""
    return JitPolicy(Path(checkpoint_dir), device)
