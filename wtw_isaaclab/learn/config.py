"""Training defaults from WTW ppo_cse."""

from dataclasses import InitVar, dataclass, field


@dataclass
class ACCfg:
    """Hidden widths and initial Gaussian action noise."""

    init_noise_std: float = 1.0
    actor_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    critic_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    activation: str = "elu"
    adaptation_module_branch_hidden_dims: list[int] = field(default_factory=lambda: [256, 128])
    use_decoder: bool = False

    def __post_init__(self):
        if self.use_decoder:
            raise ValueError("use_decoder=True is unsupported")


@dataclass
class PPOCfg:
    """PPO and supervised adaptation hyperparameters."""

    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    adaptation_module_learning_rate: float = 1e-3
    num_adaptation_module_substeps: int = 1
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float | None = 0.01
    max_grad_norm: float = 1.0
    selective_adaptation_module_loss: bool = False


@dataclass
class RunnerCfg:
    """Rollout length in policy steps and logging intervals in updates."""

    algorithm_class_name: str = "RMA"
    num_steps_per_env: int = 24
    max_iterations: int = 1500
    save_interval: int = 400
    save_video_interval: int = 100
    log_freq: int = 10
    resume: bool = False
    load_run: int = -1
    checkpoint: int = -1
    resume_path: str | None = None
    resume_curriculum: bool = True
    # DEVIATION: keep this runtime logging switch out of WTW's serialized RunnerArgs.
    health_metrics: InitVar[bool] = True

    def __post_init__(self, health_metrics: bool):
        self.health_metrics = health_metrics
