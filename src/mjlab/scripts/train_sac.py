"""Experimental lightweight SAC trainer for MJLab vector environments.

Upstream MJLab trains through the rsl_rl on-policy/PPO path. This script is a
fork-local tutorial runner for SO-101 SAC experiments, not a general MJLab
algorithm backend.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch
import tyro
from torch import nn
from torch.nn import functional as F

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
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
  alpha_learning_rate: float = 3.0e-4
  initial_alpha: float = 0.2
  target_entropy: float | None = None
  hidden_dims: tuple[int, ...] = (512, 512, 256)
  log_std_bounds: tuple[float, float] = (-5.0, 2.0)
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


class ReplayBuffer:
  def __init__(
    self,
    *,
    capacity: int,
    obs_dim: int,
    action_dim: int,
    device: torch.device,
  ) -> None:
    self.capacity = capacity
    self.device = device
    self.obs = torch.empty((capacity, obs_dim), device=device)
    self.next_obs = torch.empty((capacity, obs_dim), device=device)
    self.actions = torch.empty((capacity, action_dim), device=device)
    self.rewards = torch.empty((capacity, 1), device=device)
    self.dones = torch.empty((capacity, 1), device=device)
    self.pos = 0
    self.size = 0

  def add_batch(
    self,
    obs: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    dones: torch.Tensor,
  ) -> None:
    batch_size = obs.shape[0]
    if batch_size >= self.capacity:
      obs = obs[-self.capacity :]
      actions = actions[-self.capacity :]
      rewards = rewards[-self.capacity :]
      next_obs = next_obs[-self.capacity :]
      dones = dones[-self.capacity :]
      batch_size = self.capacity

    end = self.pos + batch_size
    if end <= self.capacity:
      slc = slice(self.pos, end)
      self.obs[slc] = obs
      self.actions[slc] = actions
      self.rewards[slc, 0] = rewards
      self.next_obs[slc] = next_obs
      self.dones[slc, 0] = dones
    else:
      first = self.capacity - self.pos
      second = batch_size - first
      self.add_batch(
        obs[:first], actions[:first], rewards[:first], next_obs[:first], dones[:first]
      )
      self.add_batch(
        obs[first : first + second],
        actions[first : first + second],
        rewards[first : first + second],
        next_obs[first : first + second],
        dones[first : first + second],
      )
      return

    self.pos = end % self.capacity
    self.size = min(self.capacity, self.size + batch_size)

  def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
    indices = torch.randint(self.size, (batch_size,), device=self.device)
    return (
      self.obs[indices],
      self.actions[indices],
      self.rewards[indices],
      self.next_obs[indices],
      self.dones[indices],
    )


class Mlp(nn.Module):
  def __init__(self, input_dim: int, output_dim: int, hidden_dims: tuple[int, ...]):
    super().__init__()
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
      layers.append(nn.Linear(last_dim, hidden_dim))
      layers.append(nn.LayerNorm(hidden_dim))
      layers.append(nn.SiLU())
      last_dim = hidden_dim
    layers.append(nn.Linear(last_dim, output_dim))
    self.net = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


class TanhGaussianActor(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int, cfg: SacAgentCfg) -> None:
    super().__init__()
    self.action_dim = action_dim
    self.log_std_min, self.log_std_max = cfg.log_std_bounds
    self.net = Mlp(obs_dim, action_dim * 2, cfg.hidden_dims)

  def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean, log_std = self.net(obs).chunk(2, dim=-1)
    log_std = log_std.clamp(self.log_std_min, self.log_std_max)
    return mean, log_std

  def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean, log_std = self.forward(obs)
    std = log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    raw_action = dist.rsample()
    action = torch.tanh(raw_action)
    log_prob = dist.log_prob(raw_action)
    correction = torch.log(1.0 - action.square() + 1.0e-6)
    log_prob = (log_prob - correction).sum(dim=-1, keepdim=True)
    return action, log_prob

  def act(self, obs: torch.Tensor) -> torch.Tensor:
    action, _ = self.sample(obs)
    return action

  def deterministic_act(self, obs: torch.Tensor) -> torch.Tensor:
    mean, _log_std = self.forward(obs)
    return torch.tanh(mean)


class Critic(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int, cfg: SacAgentCfg) -> None:
    super().__init__()
    self.q = Mlp(obs_dim + action_dim, 1, cfg.hidden_dims)

  def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return self.q(torch.cat([obs, action], dim=-1))


def _actor_obs(obs: dict[str, Any]) -> torch.Tensor:
  actor_obs = obs["actor"]
  if not isinstance(actor_obs, torch.Tensor):
    raise TypeError("SAC trainer expects concatenated tensor actor observations.")
  return actor_obs.float()


def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
  with torch.no_grad():
    for source_param, target_param in zip(
      source.parameters(), target.parameters(), strict=True
    ):
      target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)


def _save_checkpoint(
  path: Path,
  *,
  global_step: int,
  actor: TanhGaussianActor,
  critic1: Critic,
  critic2: Critic,
  log_alpha: torch.Tensor,
  task_id: str,
  cfg: TrainSacConfig,
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "global_step": global_step,
      "actor_state_dict": actor.state_dict(),
      "critic1_state_dict": critic1.state_dict(),
      "critic2_state_dict": critic2.state_dict(),
      "log_alpha": log_alpha.detach().cpu(),
      "task_id": task_id,
      "agent_cfg": asdict(cfg.agent),
      "num_envs": cfg.env.scene.num_envs,
    },
    path,
  )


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


def _prepare_sac_eval_env_cfg(env_cfg: ManagerBasedRlEnvCfg, cfg: SacAgentCfg) -> None:
  env_cfg.scene.num_envs = cfg.eval_num_envs
  env_cfg.seed = cfg.eval_seed
  env_cfg.curriculum = {}
  env_cfg.scale_rewards_by_dt = not cfg.disable_dt_reward_scaling
  for group_cfg in env_cfg.observations.values():
    group_cfg.enable_corruption = False


def _write_eval_json(path: Path, result: dict[str, Any]) -> None:
  import json

  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _evaluate_sac_checkpoint(
  *,
  task_id: str,
  actor: TanhGaussianActor,
  cfg: TrainSacConfig,
  global_step: int,
  device: torch.device,
  log_dir: Path,
) -> dict[str, Any]:
  import mediapy as media

  eval_env_cfg = load_env_cfg(task_id, play=False)
  _prepare_sac_eval_env_cfg(eval_env_cfg, cfg.agent)
  render_mode = "rgb_array" if cfg.agent.eval_video else None
  eval_env = ManagerBasedRlEnv(
    cfg=eval_env_cfg,
    device=str(device),
    render_mode=render_mode,
  )
  eval_env.seed(cfg.agent.eval_seed)

  obs_dict, _extras = eval_env.reset()
  obs = _actor_obs(obs_dict)
  returns = torch.zeros(eval_env.num_envs, device=device)
  lengths = torch.zeros(eval_env.num_envs, device=device)
  frames = []
  completed = 0
  return_sum = 0.0
  length_sum = 0.0
  success_sum = 0.0
  success_samples = 0
  terminated_sum = 0
  timeout_sum = 0
  step_limit = cfg.agent.eval_max_steps or eval_env.max_episode_length

  actor_was_training = actor.training
  actor.eval()
  with torch.no_grad():
    for step in range(step_limit):
      if cfg.agent.eval_video and step < cfg.agent.eval_video_length:
        frame = eval_env.render()
        if frame is not None:
          frames.append(frame)

      actions = actor.deterministic_act(obs)
      next_obs_dict, rewards, terminated, time_outs, extras = eval_env.step(actions)
      obs = _actor_obs(next_obs_dict)
      returns += rewards
      lengths += 1

      done = torch.logical_or(terminated, time_outs)
      done_ids = done.nonzero(as_tuple=False).flatten()
      if len(done_ids) == 0:
        continue

      take = min(int(done_ids.numel()), cfg.agent.eval_episodes - completed)
      selected = done_ids[:take]
      return_sum += float(returns[selected].sum().detach().cpu().item())
      length_sum += float(lengths[selected].sum().detach().cpu().item())
      terminated_sum += int(terminated[selected].sum().detach().cpu().item())
      timeout_sum += int(time_outs[selected].sum().detach().cpu().item())

      log = extras.get("log", {})
      for key, value in log.items():
        if key.endswith("/episode_success"):
          success_sum += float(value) * take
          success_samples += take
          break

      returns[done_ids] = 0.0
      lengths[done_ids] = 0.0
      completed += take
      if completed >= cfg.agent.eval_episodes:
        break

  if actor_was_training:
    actor.train()

  video_path: Path | None = None
  if frames:
    video_path = log_dir / "eval_videos" / f"sac_model_{global_step}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_fps = eval_env.metadata.get("render_fps", 30)
    fps = float(raw_fps) if isinstance(raw_fps, int | float | str) else 30.0
    media.write_video(
      str(video_path),
      frames,
      fps=fps,
    )

  eval_env.close()
  result: dict[str, Any] = {
    "task_id": task_id,
    "global_step": global_step,
    "completed_episodes": completed,
    "requested_episodes": cfg.agent.eval_episodes,
    "eval_num_envs": cfg.agent.eval_num_envs,
    "eval_seed": cfg.agent.eval_seed,
    "eval_max_steps": step_limit,
    "mean_return": return_sum / completed if completed else None,
    "mean_episode_length": length_sum / completed if completed else None,
    "success_rate": success_sum / success_samples if success_samples else None,
    "terminated_rate": terminated_sum / completed if completed else None,
    "timeout_rate": timeout_sum / completed if completed else None,
    "video_file": str(video_path) if video_path is not None else None,
  }
  return result


def _log_save_artifacts(
  *,
  wandb_run: Any | None,
  ckpt: Path,
  eval_json: Path | None,
  video_path: Path | None,
  result: dict[str, Any] | None,
  global_step: int,
  cfg: SacAgentCfg,
) -> None:
  if wandb_run is None:
    return
  import wandb

  payload: dict[str, Any] = {}
  if result is not None:
    for key in (
      "mean_return",
      "mean_episode_length",
      "success_rate",
      "terminated_rate",
      "timeout_rate",
    ):
      if result.get(key) is not None:
        payload[f"eval/{key}"] = result[key]
  if video_path is not None:
    payload["eval/video"] = wandb.Video(str(video_path), format="mp4")
  if payload:
    wandb_run.log(payload, step=global_step)

  if cfg.upload_model:
    artifact = wandb.Artifact(f"sac-checkpoint-{global_step}", type="model")
    artifact.add_file(str(ckpt))
    if eval_json is not None:
      artifact.add_file(str(eval_json))
    if video_path is not None:
      artifact.add_file(str(video_path))
    wandb_run.log_artifact(artifact)


def _save_eval_and_log(
  *,
  task_id: str,
  global_step: int,
  ckpt: Path,
  actor: TanhGaussianActor,
  critic1: Critic,
  critic2: Critic,
  log_alpha: torch.Tensor,
  cfg: TrainSacConfig,
  device: torch.device,
  log_dir: Path,
  wandb_run: Any | None,
) -> None:
  _save_checkpoint(
    ckpt,
    global_step=global_step,
    actor=actor,
    critic1=critic1,
    critic2=critic2,
    log_alpha=log_alpha,
    task_id=task_id,
    cfg=cfg,
  )
  print(f"[INFO] Saved checkpoint: {ckpt}", flush=True)

  result: dict[str, Any] | None = None
  eval_json: Path | None = None
  video_path: Path | None = None
  if cfg.agent.eval_on_save:
    print(f"[INFO] Evaluating checkpoint at SAC step {global_step}", flush=True)
    result = _evaluate_sac_checkpoint(
      task_id=task_id,
      actor=actor,
      cfg=cfg,
      global_step=global_step,
      device=device,
      log_dir=log_dir,
    )
    eval_json = log_dir / "eval" / f"{ckpt.stem}.json"
    _write_eval_json(eval_json, result)
    if result.get("video_file") is not None:
      video_path = Path(str(result["video_file"]))
    print(
      "[INFO] Eval result: "
      f"success={result.get('success_rate')} "
      f"return={result.get('mean_return')} "
      f"video={result.get('video_file')}",
      flush=True,
    )

  _log_save_artifacts(
    wandb_run=wandb_run,
    ckpt=ckpt,
    eval_json=eval_json,
    video_path=video_path,
    result=result,
    global_step=global_step,
    cfg=cfg.agent,
  )


def _train_step(
  *,
  replay: ReplayBuffer,
  actor: TanhGaussianActor,
  critic1: Critic,
  critic2: Critic,
  target_critic1: Critic,
  target_critic2: Critic,
  actor_optim: torch.optim.Optimizer,
  critic_optim: torch.optim.Optimizer,
  alpha_optim: torch.optim.Optimizer,
  log_alpha: torch.Tensor,
  cfg: SacAgentCfg,
  target_entropy: float,
) -> dict[str, float]:
  obs, actions, rewards, next_obs, dones = replay.sample(cfg.batch_size)
  alpha = log_alpha.exp()

  with torch.no_grad():
    next_actions, next_log_prob = actor.sample(next_obs)
    target_q = torch.minimum(
      target_critic1(next_obs, next_actions),
      target_critic2(next_obs, next_actions),
    )
    target = rewards + (1.0 - dones) * cfg.gamma * (target_q - alpha * next_log_prob)

  current_q1 = critic1(obs, actions)
  current_q2 = critic2(obs, actions)
  critic_loss = F.mse_loss(current_q1, target) + F.mse_loss(current_q2, target)
  critic_optim.zero_grad(set_to_none=True)
  critic_loss.backward()
  critic_optim.step()

  sampled_actions, log_prob = actor.sample(obs)
  actor_q = torch.minimum(critic1(obs, sampled_actions), critic2(obs, sampled_actions))
  actor_loss = (alpha.detach() * log_prob - actor_q).mean()
  actor_optim.zero_grad(set_to_none=True)
  actor_loss.backward()
  actor_optim.step()

  alpha_loss = -(log_alpha * (log_prob.detach() + target_entropy)).mean()
  alpha_optim.zero_grad(set_to_none=True)
  alpha_loss.backward()
  alpha_optim.step()

  _soft_update(critic1, target_critic1, cfg.tau)
  _soft_update(critic2, target_critic2, cfg.tau)

  return {
    "critic_loss": float(critic_loss.detach().cpu()),
    "actor_loss": float(actor_loss.detach().cpu()),
    "alpha_loss": float(alpha_loss.detach().cpu()),
    "alpha": float(log_alpha.exp().detach().cpu()),
  }


def run_train_sac(task_id: str, cfg: TrainSacConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  device = torch.device("cpu" if cuda_visible == "" else "cuda:0")
  configure_torch_backends()
  torch.manual_seed(cfg.agent.seed)
  cfg.env.seed = cfg.agent.seed
  if cfg.agent.disable_dt_reward_scaling:
    cfg.env.scale_rewards_by_dt = False

  print(f"[INFO] SAC training with: device={device}, seed={cfg.agent.seed}")
  print(f"[INFO] Logging experiment in directory: {log_dir}")
  wandb_run = _init_wandb(
    task_id=task_id,
    cfg=cfg,
    log_dir=log_dir,
    run_name=log_dir.name,
  )

  env = ManagerBasedRlEnv(cfg=cfg.env, device=str(device), render_mode=None)
  obs_dict, _extras = env.reset()
  obs = _actor_obs(obs_dict)
  obs_dim = obs.shape[-1]
  action_dim = env.action_manager.total_action_dim

  actor = TanhGaussianActor(obs_dim, action_dim, cfg.agent).to(device)
  critic1 = Critic(obs_dim, action_dim, cfg.agent).to(device)
  critic2 = Critic(obs_dim, action_dim, cfg.agent).to(device)
  target_critic1 = Critic(obs_dim, action_dim, cfg.agent).to(device)
  target_critic2 = Critic(obs_dim, action_dim, cfg.agent).to(device)
  target_critic1.load_state_dict(critic1.state_dict())
  target_critic2.load_state_dict(critic2.state_dict())

  actor_optim = torch.optim.Adam(actor.parameters(), lr=cfg.agent.learning_rate)
  critic_optim = torch.optim.Adam(
    list(critic1.parameters()) + list(critic2.parameters()),
    lr=cfg.agent.learning_rate,
  )
  log_alpha = (
    torch.tensor(
      float(cfg.agent.initial_alpha),
      device=device,
    )
    .log()
    .requires_grad_()
  )
  alpha_optim = torch.optim.Adam([log_alpha], lr=cfg.agent.alpha_learning_rate)
  target_entropy = cfg.agent.target_entropy
  if target_entropy is None:
    target_entropy = -float(action_dim)

  replay = ReplayBuffer(
    capacity=cfg.agent.buffer_size,
    obs_dim=obs_dim,
    action_dim=action_dim,
    device=device,
  )

  dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(cfg.agent))

  last_save_step = 0
  global_step = 0
  env_step = 0
  last_metrics: dict[str, float] = {}
  start_time = time.time()

  while global_step < cfg.agent.total_timesteps:
    if global_step < cfg.agent.learning_starts:
      actions = torch.empty(env.num_envs, action_dim, device=device).uniform_(-1.0, 1.0)
    else:
      with torch.no_grad():
        actions = actor.act(obs)

    next_obs_dict, rewards, terminated, time_outs, extras = env.step(actions)
    next_obs = _actor_obs(next_obs_dict)
    dones = torch.logical_or(terminated, time_outs).float()
    replay.add_batch(obs, actions, rewards.float(), next_obs, dones)

    obs = next_obs
    env_step += 1
    global_step += env.num_envs

    train_metrics: dict[str, float] = {}
    if replay.size >= cfg.agent.learning_starts:
      for _ in range(cfg.agent.gradient_steps):
        train_metrics = _train_step(
          replay=replay,
          actor=actor,
          critic1=critic1,
          critic2=critic2,
          target_critic1=target_critic1,
          target_critic2=target_critic2,
          actor_optim=actor_optim,
          critic_optim=critic_optim,
          alpha_optim=alpha_optim,
          log_alpha=log_alpha,
          cfg=cfg.agent,
          target_entropy=target_entropy,
        )

    log_info = extras.get("log", {})
    if log_info:
      last_metrics = {
        key: float(value)
        for key, value in log_info.items()
        if isinstance(value, (int, float))
      }

    if env_step % cfg.agent.log_interval_steps == 0:
      elapsed = max(time.time() - start_time, 1.0e-6)
      sps = int(global_step / elapsed)
      reward_mean = float(rewards.mean().detach().cpu())
      success = last_metrics.get("Metrics/lift_height/episode_success", 0.0)
      collision = last_metrics.get("Episode_Termination/ee_ground_collision", 0.0)
      print(
        f"[SAC] step={global_step} env_step={env_step} sps={sps} "
        f"reward={reward_mean:.4f} success={success:.3f} "
        f"ee_ground_collision={collision:.3f} "
        f"actor_loss={train_metrics.get('actor_loss', 0.0):.4f} "
        f"critic_loss={train_metrics.get('critic_loss', 0.0):.4f} "
        f"alpha={train_metrics.get('alpha', cfg.agent.initial_alpha):.4f}",
        flush=True,
      )
      if wandb_run is not None:
        wandb_run.log(
          {
            "train/reward": reward_mean,
            "train/sps": sps,
            "train/success": success,
            "train/ee_ground_collision": collision,
            "train/actor_loss": train_metrics.get("actor_loss", 0.0),
            "train/critic_loss": train_metrics.get("critic_loss", 0.0),
            "train/alpha": train_metrics.get("alpha", cfg.agent.initial_alpha),
          },
          step=global_step,
        )

    if global_step - last_save_step >= cfg.agent.save_interval_timesteps:
      ckpt = log_dir / f"sac_model_{global_step}.pt"
      _save_eval_and_log(
        task_id=task_id,
        global_step=global_step,
        ckpt=ckpt,
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        log_alpha=log_alpha,
        cfg=cfg,
        device=device,
        log_dir=log_dir,
        wandb_run=wandb_run,
      )
      last_save_step = global_step

  _save_eval_and_log(
    task_id=task_id,
    global_step=global_step,
    ckpt=log_dir / "sac_model_final.pt",
    actor=actor,
    critic1=critic1,
    critic2=critic2,
    log_alpha=log_alpha,
    cfg=cfg,
    device=device,
    log_dir=log_dir,
    wandb_run=wandb_run,
  )
  env.close()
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
    raise ValueError("SAC trainer currently supports one GPU; pass a single --gpu-ids.")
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
