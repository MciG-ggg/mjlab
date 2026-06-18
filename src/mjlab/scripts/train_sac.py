"""Train MJLab tasks with Stable-Baselines3 SAC.

MJLab's native training path remains rsl_rl on-policy/PPO. This command keeps a
convenient ``train-sac`` entry point for tutorial experiments, but delegates the
SAC algorithm itself to Stable-Baselines3 instead of maintaining a fork-local
implementation.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections.abc import Mapping
from csv import DictWriter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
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
from stable_baselines3.common.logger import (
  CSVOutputFormat,
  HumanOutputFormat,
  JSONOutputFormat,
  KVWriter,
  Logger,
  TensorBoardOutputFormat,
)
from stable_baselines3.common.vec_env import (
  VecMonitor,
  VecNormalize,
  sync_envs_normalization,
)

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
  total_timesteps: int = 500_000
  buffer_size: int = 100_000
  learning_starts: int = 1_000
  batch_size: int = 256
  gradient_steps: int = 1
  train_freq: int = 1
  gamma: float = 0.99
  tau: float = 0.005
  learning_rate: float = 3.0e-4
  initial_alpha: float | None = None
  target_entropy: float | None = None
  hidden_dims: tuple[int, ...] | None = None
  normalize_obs: bool = True
  normalize_reward: bool = True
  save_interval_timesteps: int = 50_000
  # SB3 off-policy `log_interval` is counted in episodes, not env steps.
  # pick-101 does not override it, so keep SB3's default of 4 episodes.
  log_interval_steps: int = 4
  experiment_name: str = "so101_pick_cube_sac"
  run_name: str = ""
  disable_dt_reward_scaling: bool = True
  wandb_enable: bool = True
  wandb_mode: Literal["online", "offline", "disabled"] = "online"
  wandb_project: str = "mjlab"
  wandb_entity: str | None = None
  wandb_tags: tuple[str, ...] = field(
    default_factory=lambda: ("so101", "pick-cube", "sac", "sb3")
  )
  upload_model: bool = True
  eval_on_save: bool = True
  eval_num_envs: int = 1
  eval_episodes: int = 1
  eval_max_steps: int | None = None
  eval_video: bool = True
  eval_video_length: int = 300
  eval_seed: int = 1000
  pretrained_model_path: str | None = None
  reset_replay_buffer_on_pretrained: bool = True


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
    mode=cfg.agent.wandb_mode,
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


def _set_sb3_logger(model: SAC, log_dir: Path, *, wandb_enable: bool) -> None:
  """Configure durable local SB3 logs, plus W&B scalar mirroring when enabled."""

  log_dir.mkdir(parents=True, exist_ok=True)
  output_formats: list[KVWriter] = [
    HumanOutputFormat(sys.stdout),
    HumanOutputFormat(str(log_dir / "train_sac.log")),
    CSVOutputFormat(str(log_dir / "progress.csv")),
    JSONOutputFormat(str(log_dir / "progress.json")),
    TensorBoardOutputFormat(str(log_dir / "tensorboard")),
  ]
  if wandb_enable:
    output_formats.append(WandbOutputFormat())
  model.set_logger(
    Logger(
      folder=str(log_dir),
      output_formats=output_formats,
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
    if self.training_env is not None:
      sync_envs_normalization(self.training_env, self.video_env)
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


class EveryNEnvTimesteps(BaseCallback):
  """Trigger a child callback every N aggregate environment transitions.

  Stable-Baselines3's built-in save/eval frequencies are callback-call based:
  with a VecEnv, one callback call advances ``num_envs`` environment
  transitions. This wrapper keeps the public SAC config in aggregate
  ``model.num_timesteps`` units, so ``save_interval_timesteps=50_000`` means
  roughly every 50k collected samples no matter how many parallel envs run.
  """

  def __init__(self, interval_timesteps: int, callback: BaseCallback) -> None:
    super().__init__()
    if interval_timesteps <= 0:
      raise ValueError("interval_timesteps must be positive.")
    self.interval_timesteps = interval_timesteps
    self.next_trigger_timesteps = interval_timesteps
    self.callback = callback
    self.callback.parent = self

  def _init_callback(self) -> None:
    self.callback.init_callback(self.model)

  def _on_training_start(self) -> None:
    self.callback.on_training_start(self.locals, self.globals)

  def _on_step(self) -> bool:
    if self.num_timesteps < self.next_trigger_timesteps:
      return True

    # If a very large VecEnv jumps over more than one interval, trigger once
    # at the current reachable timestep and advance past all skipped
    # thresholds. Replaying missed evals/checkpoints at the same policy state
    # would only create duplicate artifacts.
    while self.num_timesteps >= self.next_trigger_timesteps:
      self.next_trigger_timesteps += self.interval_timesteps
    return self.callback.on_step()

  def _on_training_end(self) -> None:
    self.callback.on_training_end()

  def update_child_locals(self, locals_: dict[str, Any]) -> None:
    self.callback.update_locals(locals_)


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
      cast(Any, eval_command_cfg).curriculum_stage_name = stage_name
    pin_stage = getattr(train_command_cfg, "pin_curriculum_stage", None)
    if pin_stage is not None and hasattr(eval_command_cfg, "pin_curriculum_stage"):
      cast(Any, eval_command_cfg).pin_curriculum_stage = pin_stage


def _stage_counter_for_timesteps(
  env_cfg: ManagerBasedRlEnvCfg,
  *,
  num_timesteps: int,
  step_unit: str,
) -> int:
  if step_unit in {"aggregate_env_steps", "sample_steps"}:
    return num_timesteps
  if step_unit in {"env_steps", "vector_steps"}:
    return num_timesteps // max(env_cfg.scene.num_envs, 1)
  raise ValueError(
    "Unsupported curriculum step_unit "
    f"{step_unit!r}; expected 'env_steps' or 'aggregate_env_steps'."
  )


def _selected_command_curriculum_stage(
  env_cfg: ManagerBasedRlEnvCfg,
  *,
  command_name: str,
  num_timesteps: int,
) -> Mapping[str, Any] | None:
  command_cfg = env_cfg.commands.get(command_name)
  if command_cfg is None:
    return None
  if getattr(command_cfg, "pin_curriculum_stage", False):
    stage_name = getattr(command_cfg, "curriculum_stage_name", "")
    for stage in getattr(command_cfg, "curriculum_stages", ()):
      if stage.name == stage_name:
        return {
          "curriculum_stage_name": stage.name,
          "difficulty": getattr(command_cfg, "difficulty", None),
          "resampling_time_range": command_cfg.resampling_time_range,
        }
    return None

  selected_stage: Mapping[str, Any] | None = None
  for term_cfg in env_cfg.curriculum.values():
    params = getattr(term_cfg, "params", {})
    if params.get("command_name") != command_name:
      continue
    stages = params.get("stages", ())
    step_unit = params.get("step_unit", "env_steps")
    stage_counter = _stage_counter_for_timesteps(
      env_cfg,
      num_timesteps=num_timesteps,
      step_unit=step_unit,
    )
    for stage in stages:
      if stage_counter >= stage["step"]:
        selected_stage = stage
  return selected_stage


def _set_nested_fields(target: Any, values: Mapping[str, Any]) -> None:
  for key, value in values.items():
    if hasattr(target, key):
      setattr(target, key, value)


def _apply_command_curriculum_stage(
  env: ManagerBasedRlEnv,
  *,
  command_name: str,
  stage: Mapping[str, Any],
) -> None:
  command_cfgs = getattr(env.command_manager, "cfg", None)
  if command_cfgs is None or command_name not in command_cfgs:
    return
  command_cfg = command_cfgs[command_name]
  for key, value in stage.items():
    if key in {"step", "params"} or value is None:
      continue
    if key == "object_pose_range" and hasattr(command_cfg, "object_pose_range"):
      _set_nested_fields(command_cfg.object_pose_range, cast(Mapping[str, Any], value))
    elif key == "target_position_range" and hasattr(
      command_cfg, "target_position_range"
    ):
      _set_nested_fields(
        command_cfg.target_position_range,
        cast(Mapping[str, Any], value),
      )
    elif hasattr(command_cfg, key):
      setattr(command_cfg, key, value)


def _unwrap_mjlab_env(vec_env: VecMonitor) -> ManagerBasedRlEnv | None:
  wrapped: Any = vec_env
  for _ in range(8):
    if isinstance(wrapped, ManagerBasedRlEnv):
      return wrapped
    env = getattr(wrapped, "env", None)
    if isinstance(env, ManagerBasedRlEnv):
      return env
    wrapped = getattr(wrapped, "venv", None)
    if wrapped is None:
      return None
  return None


class CurriculumStageSyncCallback(BaseCallback):
  """Keep SAC eval/video environments on the training curriculum stage."""

  def __init__(
    self,
    *,
    train_env_cfg: ManagerBasedRlEnvCfg,
    eval_envs: tuple[VecMonitor, ...],
    eval_freq: int,
  ) -> None:
    super().__init__()
    self.train_env_cfg = train_env_cfg
    self.eval_envs = eval_envs
    self.eval_freq = eval_freq

  def _on_step(self) -> bool:
    if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
      return True
    for command_name in self.train_env_cfg.commands:
      stage = _selected_command_curriculum_stage(
        self.train_env_cfg,
        command_name=command_name,
        num_timesteps=self.num_timesteps,
      )
      if stage is None:
        continue
      for vec_env in self.eval_envs:
        eval_env = _unwrap_mjlab_env(vec_env)
        if eval_env is not None:
          _apply_command_curriculum_stage(
            eval_env,
            command_name=command_name,
            stage=stage,
          )
    return True


def _make_sb3_env(
  env_cfg: ManagerBasedRlEnvCfg,
  *,
  device: torch.device,
  render_mode: str | None = None,
  normalize_obs: bool = True,
  normalize_reward: bool = True,
  training: bool = True,
  pretrained_vecnormalize_path: Path | None = None,
) -> VecMonitor:
  env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device), render_mode=render_mode)
  wrapped = Sb3MjlabVecEnvWrapper(env)
  if pretrained_vecnormalize_path is not None:
    normalized = VecNormalize.load(str(pretrained_vecnormalize_path), wrapped)
    normalized.norm_obs = normalize_obs
    normalized.norm_reward = normalize_reward
    normalized.training = training
  else:
    normalized = VecNormalize(
      wrapped,
      norm_obs=normalize_obs,
      norm_reward=normalize_reward,
      training=training,
    )
  return VecMonitor(normalized)


def _resolve_pretrained_vecnormalize_path(
  pretrained_model_path: Path,
) -> Path | None:
  """Find the matching VecNormalize snapshot for a pretrained SAC model.

  SB3 SAC checkpoints in this repo save matching ``sac_model_vecnormalize_*``
  files alongside the model zip. Stage-2/3 transfer should restore those
  statistics instead of starting from fresh normalization buffers, otherwise
  the warm-start policy sees a shifted observation scale.
  """

  if pretrained_model_path.suffix == ".pkl" and pretrained_model_path.exists():
    return pretrained_model_path

  run_dir = (
    pretrained_model_path.parent.parent
    if pretrained_model_path.name == "best_model.zip"
    and pretrained_model_path.parent.name == "best_model"
    else pretrained_model_path.parent
  )

  summary_path = run_dir / "eval_summary.json"
  if summary_path.exists():
    try:
      summary = json.loads(summary_path.read_text())
    except json.JSONDecodeError:
      summary = {}
    candidate_timesteps: list[int] = []
    if isinstance(summary, dict):
      selected_eval = summary.get("selected_eval")
      if isinstance(selected_eval, dict) and selected_eval.get("timestep") is not None:
        candidate_timesteps.append(int(selected_eval["timestep"]))
      if summary.get("num_timesteps") is not None:
        candidate_timesteps.append(int(summary["num_timesteps"]))
    for timestep in candidate_timesteps:
      candidate = run_dir / f"sac_model_vecnormalize_{timestep}_steps.pkl"
      if candidate.exists():
        return candidate

  if (
    pretrained_model_path.stem.startswith("sac_model_")
    and pretrained_model_path.stem.endswith("_steps")
  ):
    candidate = pretrained_model_path.with_name(
      pretrained_model_path.stem.replace("sac_model_", "sac_model_vecnormalize_")
      + ".pkl"
    )
    if candidate.exists():
      return candidate

  vecnormalize_candidates = sorted(run_dir.glob("sac_model_vecnormalize_*.pkl"))
  if len(vecnormalize_candidates) == 1:
    return vecnormalize_candidates[0]

  return None


def _build_callbacks(
  *,
  task_id: str,
  cfg: TrainSacConfig,
  device: torch.device,
  log_dir: Path,
) -> tuple[BaseCallback | None, tuple[VecMonitor, ...]]:
  callbacks: list[BaseCallback] = []
  callback_envs: list[VecMonitor] = []

  callbacks.append(
    EveryNEnvTimesteps(
      cfg.agent.save_interval_timesteps,
      CheckpointCallback(
        save_freq=1,
        save_path=str(log_dir),
        name_prefix="sac_model",
        save_replay_buffer=False,
        save_vecnormalize=True,
      ),
    )
  )

  if cfg.agent.eval_on_save:
    eval_env_cfg = load_env_cfg(task_id, play=False)
    _copy_eval_curriculum_stage_selection(eval_env_cfg, cfg.env)
    _prepare_sac_eval_env_cfg(eval_env_cfg, cfg.agent)
    eval_env = _make_sb3_env(
      eval_env_cfg,
      device=device,
      render_mode=None,
      normalize_obs=cfg.agent.normalize_obs,
      normalize_reward=False,
      training=False,
    )
    callback_envs.append(eval_env)
    eval_stage_envs = [eval_env]
    video_env: VecMonitor | None = None
    if cfg.agent.eval_video:
      video_env_cfg = load_env_cfg(task_id, play=False)
      _copy_eval_curriculum_stage_selection(video_env_cfg, cfg.env)
      _prepare_sac_eval_env_cfg(video_env_cfg, cfg.agent, num_envs=1)
      video_env = _make_sb3_env(
        video_env_cfg,
        device=device,
        render_mode="rgb_array",
        normalize_obs=cfg.agent.normalize_obs,
        normalize_reward=False,
        training=False,
      )
      callback_envs.append(video_env)
      eval_stage_envs.append(video_env)
    callbacks.append(
      EveryNEnvTimesteps(
        cfg.agent.save_interval_timesteps,
        CurriculumStageSyncCallback(
          train_env_cfg=cfg.env,
          eval_envs=tuple(eval_stage_envs),
          eval_freq=1,
        ),
      )
    )
    callbacks.append(
      EveryNEnvTimesteps(
        cfg.agent.save_interval_timesteps,
        EvalCallback(
          eval_env,
          best_model_save_path=str(log_dir / "best_model"),
          log_path=str(log_dir / "eval"),
          eval_freq=1,
          n_eval_episodes=cfg.agent.eval_episodes,
          deterministic=True,
          render=False,
        ),
      )
    )
    if video_env is not None:
      callbacks.append(
        EveryNEnvTimesteps(
          cfg.agent.save_interval_timesteps,
          EvalVideoCallback(
            video_env,
            video_dir=log_dir / "videos" / "eval",
            eval_freq=1,
            max_frames=cfg.agent.eval_video_length,
            max_steps=cfg.agent.eval_max_steps or cfg.agent.eval_video_length,
            wandb_enable=cfg.agent.wandb_enable,
          ),
        )
      )

  if cfg.agent.wandb_enable:
    from wandb.integration.sb3 import WandbCallback

    callbacks.append(
      EveryNEnvTimesteps(
        cfg.agent.save_interval_timesteps,
        WandbCallback(
          model_save_path=str(log_dir / "wandb_models")
          if cfg.agent.upload_model
          else None,
          model_save_freq=1 if cfg.agent.upload_model else 0,
          gradient_save_freq=0,
        ),
      )
    )

  if len(callbacks) == 1:
    return callbacks[0], tuple(callback_envs)
  return CallbackList(callbacks), tuple(callback_envs)


def _policy_kwargs(cfg: SacAgentCfg) -> dict[str, Any]:
  if cfg.hidden_dims is None:
    return {}
  return {"net_arch": list(cfg.hidden_dims)}


def _target_entropy(cfg: SacAgentCfg) -> str | float:
  return "auto" if cfg.target_entropy is None else cfg.target_entropy


def _ent_coef(cfg: SacAgentCfg) -> str:
  if cfg.initial_alpha is None:
    return "auto"
  return f"auto_{cfg.initial_alpha}"


def _mean_or_none(values: np.ndarray | None, idx: int) -> float | None:
  if values is None or len(values) == 0:
    return None
  return float(values[idx])


def _write_eval_curve_artifacts(
  *,
  log_dir: Path,
  timesteps: np.ndarray,
  mean_rewards: np.ndarray,
  success_rates: np.ndarray | None,
) -> dict[str, str]:
  """Write local CSV/PNG eval curves for quick notebook-free inspection."""

  artifacts: dict[str, str] = {}
  if len(timesteps) == 0:
    return artifacts

  curve_csv_path = log_dir / "eval_curve.csv"
  with curve_csv_path.open("w", encoding="utf-8", newline="") as f:
    writer = DictWriter(
      f,
      fieldnames=("timestep", "mean_reward", "success_rate"),
    )
    writer.writeheader()
    for idx, timestep in enumerate(timesteps):
      writer.writerow(
        {
          "timestep": int(timestep),
          "mean_reward": float(mean_rewards[idx]),
          "success_rate": _mean_or_none(success_rates, idx),
        }
      )
  artifacts["eval_curve_csv_path"] = str(curve_csv_path)

  curve_png_path = log_dir / "eval_curve.png"
  try:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, reward_ax = plt.subplots(figsize=(8.0, 4.0))
    reward_ax.plot(
      timesteps,
      mean_rewards,
      marker="o",
      color="tab:blue",
      label="mean_reward",
    )
    reward_ax.set_xlabel("aggregate env steps")
    reward_ax.set_ylabel("mean reward", color="tab:blue")
    reward_ax.tick_params(axis="y", labelcolor="tab:blue")
    handles, labels = reward_ax.get_legend_handles_labels()
    if success_rates is not None:
      success_ax = reward_ax.twinx()
      success_ax.plot(
        timesteps,
        success_rates,
        marker="s",
        color="tab:green",
        label="success_rate",
      )
      success_ax.set_ylabel("success rate", color="tab:green")
      success_ax.set_ylim(-0.05, 1.05)
      success_ax.tick_params(axis="y", labelcolor="tab:green")
      success_handles, success_labels = success_ax.get_legend_handles_labels()
      handles += success_handles
      labels += success_labels
    reward_ax.grid(True, alpha=0.3)
    reward_ax.set_title("SAC eval curve")
    if handles:
      reward_ax.legend(handles, labels, loc="best")
    fig.tight_layout()
    fig.savefig(curve_png_path, dpi=150)
    plt.close(fig)
    artifacts["eval_curve_png_path"] = str(curve_png_path)
  except Exception as exc:  # pragma: no cover - optional plotting backend guard.
    print(
      "[WARN] Could not write eval curve PNG "
      f"{curve_png_path}: {type(exc).__name__}: {exc}",
      flush=True,
    )

  return artifacts


def _write_eval_summary(
  *,
  log_dir: Path,
  final_model_path: Path,
  num_timesteps: int,
) -> dict[str, Any]:
  """Write a best-vs-final eval summary from SB3 EvalCallback history."""
  summary_path = log_dir / "eval_summary.json"
  eval_history_path = log_dir / "eval" / "evaluations.npz"
  best_model_path = log_dir / "best_model" / "best_model.zip"
  final_model_zip = final_model_path.with_suffix(".zip")

  summary: dict[str, Any] = {
    "selected_checkpoint": "best_model",
    "selection_rule": "SB3 EvalCallback best mean reward",
    "best_model_path": str(best_model_path),
    "final_model_path": str(final_model_zip),
    "eval_history_path": str(eval_history_path),
    "num_timesteps": int(num_timesteps),
  }

  if eval_history_path.exists():
    with np.load(eval_history_path, allow_pickle=True) as data:
      timesteps = np.asarray(data["timesteps"], dtype=np.int64)
      results = np.asarray(data["results"], dtype=np.float64)
      mean_rewards = results.mean(axis=1) if results.size else np.asarray([])
      successes = None
      success_rates = None
      if "successes" in data.files:
        successes = np.asarray(data["successes"], dtype=np.float64)
        if successes.size:
          success_rates = successes.mean(axis=1)

    if len(timesteps) > 0:
      summary.update(
        _write_eval_curve_artifacts(
          log_dir=log_dir,
          timesteps=timesteps,
          mean_rewards=mean_rewards,
          success_rates=success_rates,
        )
      )
      best_reward_idx = int(np.argmax(mean_rewards))
      last_idx = len(timesteps) - 1
      peak_success_idx = (
        int(np.argmax(success_rates)) if success_rates is not None else None
      )

      summary["selected_eval"] = {
        "timestep": int(timesteps[best_reward_idx]),
        "mean_reward": float(mean_rewards[best_reward_idx]),
        "success_rate": _mean_or_none(success_rates, best_reward_idx),
      }
      if peak_success_idx is not None:
        summary["peak_success_eval"] = {
          "timestep": int(timesteps[peak_success_idx]),
          "mean_reward": float(mean_rewards[peak_success_idx]),
          "success_rate": float(success_rates[peak_success_idx]),
        }
      summary["last_eval"] = {
        "timestep": int(timesteps[last_idx]),
        "mean_reward": float(mean_rewards[last_idx]),
        "success_rate": _mean_or_none(success_rates, last_idx),
      }

  summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

  selected = summary.get("selected_eval", {})
  peak = summary.get("peak_success_eval", {})
  last = summary.get("last_eval", {})
  print(
    "[INFO] Eval summary: "
    f"selected_checkpoint=best_model path={best_model_path} "
    f"selected_success={selected.get('success_rate')}@{selected.get('timestep')} "
    f"peak_success={peak.get('success_rate')}@{peak.get('timestep')} "
    f"last_eval_success={last.get('success_rate')}@{last.get('timestep')} "
    f"final_model={final_model_zip} summary={summary_path} "
    f"curve_csv={summary.get('eval_curve_csv_path')} "
    f"curve_png={summary.get('eval_curve_png_path')}",
    flush=True,
  )
  return summary


def _log_eval_summary_to_wandb(summary: Mapping[str, Any]) -> None:
  import wandb

  if wandb.run is None:
    return
  payload: dict[str, Any] = {
    "eval_summary/selected_checkpoint_is_best_model": 1.0,
  }
  selected = summary.get("selected_eval", {})
  peak = summary.get("peak_success_eval", {})
  last = summary.get("last_eval", {})
  for prefix, block in (
    ("selected", selected),
    ("peak", peak),
    ("last", last),
  ):
    if isinstance(block, Mapping):
      for key in ("success_rate", "mean_reward", "timestep"):
        value = block.get(key)
        if value is not None:
          payload[f"eval_summary/{prefix}_{key}"] = value
  eval_curve_png_path = summary.get("eval_curve_png_path")
  if isinstance(eval_curve_png_path, str) and Path(eval_curve_png_path).exists():
    payload["eval_summary/curve"] = wandb.Image(eval_curve_png_path)
  wandb.log(payload, step=int(summary.get("num_timesteps", 0)))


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

  pretrained_path: Path | None = None
  pretrained_vecnormalize_path: Path | None = None
  if cfg.agent.pretrained_model_path:
    pretrained_path = Path(cfg.agent.pretrained_model_path)
    if not pretrained_path.exists():
      raise ValueError(f"Pretrained SAC model not found: {pretrained_path}")
    pretrained_vecnormalize_path = _resolve_pretrained_vecnormalize_path(
      pretrained_path
    )
    if pretrained_vecnormalize_path is None:
      print(
        "[WARN] No matching VecNormalize snapshot found for pretrained model; "
        "warm-start may be mis-scaled.",
        flush=True,
      )

  print(f"[INFO] SB3 SAC training with: device={device}, seed={cfg.agent.seed}")
  print(f"[INFO] Logging experiment in directory: {log_dir}")
  log_dir.mkdir(parents=True, exist_ok=True)
  wandb_run = _init_wandb(
    task_id=task_id,
    cfg=cfg,
    log_dir=log_dir,
    run_name=log_dir.name,
  )
  dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(cfg.agent))

  env = _make_sb3_env(
    cfg.env,
    device=device,
    normalize_obs=cfg.agent.normalize_obs,
    normalize_reward=cfg.agent.normalize_reward,
    training=True,
    pretrained_vecnormalize_path=pretrained_vecnormalize_path,
  )
  if pretrained_vecnormalize_path is not None:
    print(
      "[INFO] Loaded pretrained VecNormalize statistics: "
      f"{pretrained_vecnormalize_path}",
      flush=True,
    )
  callback, callback_envs = _build_callbacks(
    task_id=task_id,
    cfg=cfg,
    device=device,
    log_dir=log_dir,
  )

  if pretrained_path is not None:
    model = SAC.load(str(pretrained_path), env=env, device=str(device))
    model.num_timesteps = 0
    model._episode_num = 0
    if cfg.agent.reset_replay_buffer_on_pretrained:
      model.replay_buffer.reset()
    print(
      "[INFO] Loaded pretrained SAC policy for curriculum transfer: "
      f"{pretrained_path}",
      flush=True,
    )
  else:
    model = SAC(
      "MlpPolicy",
      env,
      buffer_size=cfg.agent.buffer_size,
      learning_starts=cfg.agent.learning_starts,
      batch_size=cfg.agent.batch_size,
      tau=cfg.agent.tau,
      gamma=cfg.agent.gamma,
      train_freq=(cfg.agent.train_freq, "step"),
      gradient_steps=cfg.agent.gradient_steps,
      learning_rate=cfg.agent.learning_rate,
      ent_coef=_ent_coef(cfg.agent),
      target_entropy=_target_entropy(cfg.agent),
      policy_kwargs=_policy_kwargs(cfg.agent),
      seed=cfg.agent.seed,
      device=str(device),
      verbose=1,
    )
  _set_sb3_logger(model, log_dir, wandb_enable=wandb_run is not None)
  model.learn(
    total_timesteps=cfg.agent.total_timesteps,
    callback=callback,
    log_interval=cfg.agent.log_interval_steps,
  )

  final_model_path = log_dir / "sac_model_final"
  model.save(str(final_model_path))
  print(f"[INFO] Saved final SB3 SAC model: {final_model_path}.zip", flush=True)
  eval_summary = _write_eval_summary(
    log_dir=log_dir,
    final_model_path=final_model_path,
    num_timesteps=model.num_timesteps,
  )
  if wandb_run is not None:
    _log_eval_summary_to_wandb(eval_summary)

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
