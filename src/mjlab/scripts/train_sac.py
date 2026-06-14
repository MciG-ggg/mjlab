"""Train MJLab tasks with Stable-Baselines3 SAC.

MJLab's native training path remains rsl_rl on-policy/PPO. This command keeps a
convenient ``train-sac`` entry point for tutorial experiments, but delegates the
SAC algorithm itself to Stable-Baselines3 instead of maintaining a fork-local
implementation.
"""

from __future__ import annotations

import inspect
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import torch
import tyro
import warp as wp
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
  BaseCallback,
  CallbackList,
  CheckpointCallback,
  EvalCallback,
)
from stable_baselines3.common.logger import HumanOutputFormat, KVWriter, Logger
from stable_baselines3.common.vec_env import VecMonitor

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import Sb3MjlabVecEnvWrapper
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends


@dataclass
class SacAgentCfg:
  seed: int = 42
  total_timesteps: int = 2_000_000
  buffer_size: int = 1_000_000
  learning_starts: int = 50_000
  batch_size: int = 1024
  gradient_steps: int = 8
  gamma: float = 0.99
  tau: float = 0.005
  learning_rate: float = 3.0e-4
  initial_alpha: float = 0.2
  target_entropy: float | None = None
  hidden_dims: tuple[int, ...] = (512, 512, 256)
  save_interval_timesteps: int = 500_000
  log_interval_steps: int = 50
  experiment_name: str = "so101_pick_cube_sac"
  run_name: str = ""
  disable_dt_reward_scaling: bool = True
  wandb_enable: bool = False
  wandb_project: str = "mjlab"
  wandb_entity: str | None = None
  wandb_tags: tuple[str, ...] = ()
  upload_model: bool = True
  eval_on_save: bool = True
  eval_num_envs: int = 1
  eval_episodes: int = 1
  eval_max_steps: int | None = None
  eval_video: bool = True
  eval_video_length: int = 300
  eval_seed: int = 1000


@dataclass(frozen=True)
class TrainSacConfig:
  env: ManagerBasedRlEnvCfg
  agent: SacAgentCfg = field(default_factory=SacAgentCfg)
  log_root: str = "logs/sac"
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainSacConfig":
    return TrainSacConfig(env=load_env_cfg(task_id))


def _init_wandb(
  *,
  task_id: str,
  cfg: TrainSacConfig,
  log_dir: Path,
  run_name: str,
) -> Any | None:
  if not cfg.agent.wandb_enable:
    return None
  import wandb

  return wandb.init(
    project=cfg.agent.wandb_project,
    entity=cfg.agent.wandb_entity,
    name=run_name,
    dir=str(log_dir),
    tags=cfg.agent.wandb_tags,
    config={
      "task_id": task_id,
      "num_envs": cfg.env.scene.num_envs,
      "agent": asdict(cfg.agent),
    },
  )


class WandbOutputFormat(KVWriter):
  """Stable-Baselines3 logger sink that writes scalar dumps directly to W&B."""

  def write(
    self,
    key_values: Mapping[str, Any],
    key_excluded: Mapping[str, tuple[str, ...]],
    step: int = 0,
  ) -> None:
    import wandb

    if wandb.run is None:
      return

    payload: dict[str, Any] = {}
    for key, value in key_values.items():
      if "wandb" in key_excluded.get(key, ()):
        continue
      normalized = self._normalize_value(value)
      if normalized is not None:
        payload[key] = normalized

    if payload:
      wandb.log(payload, step=step)

  def close(self) -> None:
    pass

  @staticmethod
  def _normalize_value(value: Any) -> Any | None:
    if isinstance(value, (bool, int, float, str)):
      return value
    if hasattr(value, "detach"):
      value = value.detach().cpu()
    if hasattr(value, "numel") and value.numel() != 1:
      return None
    if hasattr(value, "item"):
      item = value.item()
      if isinstance(item, (bool, int, float, str)):
        return item
    return None


def _set_sb3_wandb_logger(model: SAC, log_dir: Path) -> None:
  model.set_logger(
    Logger(
      folder=str(log_dir),
      output_formats=[HumanOutputFormat(sys.stdout), WandbOutputFormat()],
    )
  )


class EvalVideoCallback(BaseCallback):
  """Record one deterministic eval episode and optionally upload it to W&B."""

  def __init__(
    self,
    video_env: VecMonitor,
    *,
    video_dir: Path,
    eval_freq: int,
    max_frames: int,
    max_steps: int,
    wandb_enable: bool,
    fps: int = 30,
  ) -> None:
    super().__init__()
    if max_frames <= 0:
      raise ValueError("eval_video_length must be positive when eval_video=True.")
    if max_steps <= 0:
      raise ValueError("eval_max_steps must be positive when set.")
    self.video_env = video_env
    self.video_dir = video_dir
    self.eval_freq = eval_freq
    self.max_frames = max_frames
    self.max_steps = max_steps
    self.wandb_enable = wandb_enable
    self.fps = fps

  def _on_step(self) -> bool:
    if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
      return True
    video_path = self.video_dir / f"eval_step_{self.num_timesteps}.mp4"
    if not self._record_video(video_path):
      return True

    self.logger.record("eval/video_path", str(video_path))
    print(f"[INFO] Saved deterministic eval video: {video_path}", flush=True)
    if self.wandb_enable:
      self._log_wandb_video(video_path)
    return True

  def _record_video(self, video_path: Path) -> bool:
    import mediapy as media

    self.video_dir.mkdir(parents=True, exist_ok=True)
    obs = self.video_env.reset()
    frames: list[Any] = []
    for _step in range(self.max_steps):
      frame = self.video_env.render(mode="rgb_array")
      if frame is not None and len(frames) < self.max_frames:
        frames.append(frame)
      action, _state = self.model.predict(cast(Any, obs), deterministic=True)
      obs, _reward, dones, _infos = self.video_env.step(action)
      if bool(dones[0]):
        break
      if len(frames) >= self.max_frames:
        break

    if not frames:
      print("[WARN] Eval video requested but render() produced no frames.", flush=True)
      return False
    media.write_video(str(video_path), frames, fps=self.fps)
    return True

  def _log_wandb_video(self, video_path: Path) -> None:
    import wandb

    if wandb.run is None:
      return
    key = f"eval/video_step_{self.num_timesteps}"
    wandb.log(
      {
        key: wandb.Video(str(video_path), fps=self.fps, format="mp4"),
        "eval/video_path": str(video_path),
      },
      step=self.num_timesteps,
    )
    print(f"[INFO] Logged eval video to W&B key: {key}", flush=True)


def _prepare_sac_env_cfg(env_cfg: ManagerBasedRlEnvCfg, cfg: SacAgentCfg) -> None:
  env_cfg.seed = cfg.seed
  env_cfg.auto_reset = False
  env_cfg.scale_rewards_by_dt = not cfg.disable_dt_reward_scaling


def _prepare_sac_eval_env_cfg(
  env_cfg: ManagerBasedRlEnvCfg,
  cfg: SacAgentCfg,
  *,
  num_envs: int | None = None,
) -> None:
  _prepare_sac_env_cfg(env_cfg, cfg)
  env_cfg.scene.num_envs = cfg.eval_num_envs if num_envs is None else num_envs
  env_cfg.seed = cfg.eval_seed
  if cfg.eval_max_steps is not None:
    if cfg.eval_max_steps <= 0:
      raise ValueError("eval_max_steps must be positive when set.")
    env_cfg.episode_length_s = (
      cfg.eval_max_steps * env_cfg.sim.mujoco.timestep * env_cfg.decimation
    )
  env_cfg.curriculum = {}
  for group_cfg in env_cfg.observations.values():
    group_cfg.enable_corruption = False


def _copy_eval_curriculum_stage_selection(
  eval_env_cfg: ManagerBasedRlEnvCfg,
  train_env_cfg: ManagerBasedRlEnvCfg,
) -> None:
  """Mirror command-stage CLI overrides into freshly loaded eval configs."""
  for command_name, train_command_cfg in train_env_cfg.commands.items():
    eval_command_cfg = eval_env_cfg.commands.get(command_name)
    if eval_command_cfg is None:
      continue
    stage_name = getattr(train_command_cfg, "curriculum_stage_name", None)
    if stage_name is not None and hasattr(eval_command_cfg, "curriculum_stage_name"):
      setattr(eval_command_cfg, "curriculum_stage_name", stage_name)


def _make_sb3_env(
  env_cfg: ManagerBasedRlEnvCfg,
  *,
  device: torch.device,
  render_mode: str | None = None,
) -> VecMonitor:
  env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device), render_mode=render_mode)
  return VecMonitor(Sb3MjlabVecEnvWrapper(env))


def _callback_frequency(save_interval_timesteps: int, num_envs: int) -> int:
  return max(save_interval_timesteps // max(num_envs, 1), 1)


def _build_callbacks(
  *,
  task_id: str,
  cfg: TrainSacConfig,
  device: torch.device,
  log_dir: Path,
) -> tuple[BaseCallback | None, tuple[VecMonitor, ...]]:
  callbacks: list[BaseCallback] = []
  callback_envs: list[VecMonitor] = []
  save_freq = _callback_frequency(
    cfg.agent.save_interval_timesteps,
    cfg.env.scene.num_envs,
  )

  callbacks.append(
    CheckpointCallback(
      save_freq=save_freq,
      save_path=str(log_dir),
      name_prefix="sac_model",
      save_replay_buffer=False,
      save_vecnormalize=True,
    )
  )

  if cfg.agent.eval_on_save:
    eval_env_cfg = load_env_cfg(task_id, play=False)
    _copy_eval_curriculum_stage_selection(eval_env_cfg, cfg.env)
    _prepare_sac_eval_env_cfg(eval_env_cfg, cfg.agent)
    eval_env = _make_sb3_env(eval_env_cfg, device=device, render_mode=None)
    callback_envs.append(eval_env)
    callbacks.append(
      EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best_model"),
        log_path=str(log_dir / "eval"),
        eval_freq=save_freq,
        n_eval_episodes=cfg.agent.eval_episodes,
        deterministic=True,
        render=False,
      )
    )
    if cfg.agent.eval_video:
      video_env_cfg = load_env_cfg(task_id, play=False)
      _copy_eval_curriculum_stage_selection(video_env_cfg, cfg.env)
      _prepare_sac_eval_env_cfg(video_env_cfg, cfg.agent, num_envs=1)
      video_env = _make_sb3_env(video_env_cfg, device=device, render_mode="rgb_array")
      callback_envs.append(video_env)
      callbacks.append(
        EvalVideoCallback(
          video_env,
          video_dir=log_dir / "videos" / "eval",
          eval_freq=save_freq,
          max_frames=cfg.agent.eval_video_length,
          max_steps=cfg.agent.eval_max_steps or cfg.agent.eval_video_length,
          wandb_enable=cfg.agent.wandb_enable,
        )
      )

  if cfg.agent.wandb_enable:
    from wandb.integration.sb3 import WandbCallback

    callbacks.append(
      WandbCallback(
        model_save_path=str(log_dir / "wandb_models")
        if cfg.agent.upload_model
        else None,
        model_save_freq=save_freq if cfg.agent.upload_model else 0,
        gradient_save_freq=0,
      )
    )

  if len(callbacks) == 1:
    return callbacks[0], tuple(callback_envs)
  return CallbackList(callbacks), tuple(callback_envs)


def _policy_kwargs(cfg: SacAgentCfg) -> dict[str, Any]:
  return {
    "activation_fn": torch.nn.SiLU,
    "net_arch": list(cfg.hidden_dims),
  }


def _target_entropy(cfg: SacAgentCfg) -> str | float:
  return "auto" if cfg.target_entropy is None else cfg.target_entropy


def _ent_coef(cfg: SacAgentCfg) -> str:
  return f"auto_{cfg.initial_alpha}"


def _set_warp_mempool_enabled(device: torch.device, enable: bool) -> None:
  """Enable Warp's mempool across old and new Warp API signatures."""
  set_enabled = cast(Any, wp.set_mempool_enabled)
  try:
    num_parameters = len(inspect.signature(set_enabled).parameters)
  except (TypeError, ValueError):
    num_parameters = 2

  if num_parameters == 1:
    set_enabled(enable)
  else:
    set_enabled(str(device), enable)


def run_train_sac(task_id: str, cfg: TrainSacConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  device = torch.device("cpu" if cuda_visible == "" else "cuda:0")
  configure_torch_backends()
  # Enable Warp's CUDA memory pool so the simulation can capture and replay
  # CUDA graphs. Without this, Simulation._should_use_cuda_graph() falls back
  # to direct kernel launches and the GPU stays underutilized because
  # every step incurs full host-side dispatch overhead.
  if device.type == "cuda":
    _set_warp_mempool_enabled(device, True)
  torch.manual_seed(cfg.agent.seed)
  _prepare_sac_env_cfg(cfg.env, cfg.agent)

  print(f"[INFO] SB3 SAC training with: device={device}, seed={cfg.agent.seed}")
  print(f"[INFO] Logging experiment in directory: {log_dir}")
  wandb_run = _init_wandb(
    task_id=task_id,
    cfg=cfg,
    log_dir=log_dir,
    run_name=log_dir.name,
  )

  log_dir.mkdir(parents=True, exist_ok=True)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(cfg.agent))

  env = _make_sb3_env(cfg.env, device=device)
  callback, callback_envs = _build_callbacks(
    task_id=task_id,
    cfg=cfg,
    device=device,
    log_dir=log_dir,
  )

  model = SAC(
    "MlpPolicy",
    env,
    buffer_size=cfg.agent.buffer_size,
    learning_starts=cfg.agent.learning_starts,
    batch_size=cfg.agent.batch_size,
    tau=cfg.agent.tau,
    gamma=cfg.agent.gamma,
    train_freq=(1, "step"),
    gradient_steps=cfg.agent.gradient_steps,
    learning_rate=cfg.agent.learning_rate,
    ent_coef=_ent_coef(cfg.agent),
    target_entropy=_target_entropy(cfg.agent),
    policy_kwargs=_policy_kwargs(cfg.agent),
    seed=cfg.agent.seed,
    device=str(device),
    verbose=1,
  )
  if wandb_run is not None:
    _set_sb3_wandb_logger(model, log_dir)
  model.learn(
    total_timesteps=cfg.agent.total_timesteps,
    callback=callback,
    log_interval=cfg.agent.log_interval_steps,
  )

  final_model_path = log_dir / "sac_model_final"
  model.save(str(final_model_path))
  print(f"[INFO] Saved final SB3 SAC model: {final_model_path}.zip", flush=True)

  env.close()
  for callback_env in callback_envs:
    callback_env.close()
  if wandb_run is not None:
    wandb_run.finish()


def launch_training(task_id: str, args: TrainSacConfig | None = None) -> None:
  args = args or TrainSacConfig.from_task(task_id)
  log_root_path = (Path(args.log_root) / args.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  selected_gpus, num_gpus = select_gpus(args.gpu_ids)
  if num_gpus > 1:
    raise ValueError("SB3 SAC trainer currently supports one GPU; pass one --gpu-ids.")
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))

  run_train_sac(task_id, args, log_dir)


def main() -> None:
  maybe_print_top_level_help("train-sac")

  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainSacConfig,
    args=remaining_args,
    default=TrainSacConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
