"""Stable-Baselines3 vector-environment adapter for MJLab."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from mjlab.envs import ManagerBasedRlEnv


class Sb3MjlabVecEnvWrapper(VecEnv):
  """Expose a MJLab vector environment through SB3's ``VecEnv`` API.

  The wrapper intentionally contains no RL algorithm logic. It only translates
  between MJLab's torch tensors and Stable-Baselines3's numpy-based VecEnv
  contract. MJLab should be configured with ``auto_reset=False`` so done
  environments can expose the true terminal observation before the wrapper
  resets them for the next SB3 step.
  """

  def __init__(self, env: ManagerBasedRlEnv, clip_actions: float | None = None) -> None:
    self.env = env
    self.clip_actions = clip_actions
    self.device = torch.device(env.device)
    self._pending_actions: np.ndarray | None = None

    obs_dict, extras = self.env.reset()
    obs = self._actor_obs(obs_dict)
    action_dim = self.env.action_manager.total_action_dim

    observation_space = spaces.Box(
      low=-np.inf,
      high=np.inf,
      shape=(obs.shape[-1],),
      dtype=np.float32,
    )
    action_space = spaces.Box(
      low=-1.0,
      high=1.0,
      shape=(action_dim,),
      dtype=np.float32,
    )
    super().__init__(self.env.num_envs, observation_space, action_space)
    self.reset_infos = [self._common_info(extras) for _ in range(self.num_envs)]

  def reset(self) -> np.ndarray:
    obs_dict, extras = self.env.reset()
    self.reset_infos = [self._common_info(extras) for _ in range(self.num_envs)]
    return self._to_numpy(self._actor_obs(obs_dict))

  def step_async(self, actions: np.ndarray) -> None:
    self._pending_actions = np.asarray(actions, dtype=np.float32)

  def step_wait(
    self,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if self._pending_actions is None:
      raise RuntimeError("step_async() must be called before step_wait().")

    actions = torch.as_tensor(
      self._pending_actions,
      dtype=torch.float32,
      device=self.device,
    )
    self._pending_actions = None
    if self.clip_actions is not None:
      actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

    obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
    obs = self._to_numpy(self._actor_obs(obs_dict))
    rewards_np = rewards.detach().cpu().numpy().astype(np.float32)
    terminated_np = terminated.detach().cpu().numpy().astype(bool)
    truncated_np = truncated.detach().cpu().numpy().astype(bool)
    dones_np = np.logical_or(terminated_np, truncated_np)
    infos = self._infos(extras, terminated_np, truncated_np)

    done_ids_np = np.flatnonzero(dones_np)
    if done_ids_np.size > 0:
      for env_id in done_ids_np:
        infos[int(env_id)]["terminal_observation"] = obs[int(env_id)].copy()

      done_ids = torch.as_tensor(done_ids_np, dtype=torch.long, device=self.device)
      reset_obs_dict, reset_extras = self.env.reset(env_ids=done_ids)
      reset_obs = self._to_numpy(self._actor_obs(reset_obs_dict))
      obs[done_ids_np] = reset_obs[done_ids_np]
      reset_info = self._common_info(reset_extras)
      if reset_info:
        for env_id in done_ids_np:
          infos[int(env_id)]["reset_info"] = reset_info

    return obs, rewards_np, dones_np, infos

  def close(self) -> None:
    self.env.close()

  def render(self, mode: str | None = None) -> np.ndarray | None:
    del mode
    return self.env.render()

  def get_attr(
    self,
    attr_name: str,
    indices: VecEnvIndices = None,
  ) -> list[Any]:
    selected = self._get_indices(indices)
    return [getattr(self.env, attr_name) for _ in selected]

  def set_attr(
    self,
    attr_name: str,
    value: Any,
    indices: VecEnvIndices = None,
  ) -> None:
    del indices
    setattr(self.env, attr_name, value)

  def env_method(
    self,
    method_name: str,
    *method_args: Any,
    indices: VecEnvIndices = None,
    **method_kwargs: Any,
  ) -> list[Any]:
    selected = self._get_indices(indices)
    result = getattr(self.env, method_name)(*method_args, **method_kwargs)
    return [result for _ in selected]

  def env_is_wrapped(
    self,
    wrapper_class: type,
    indices: VecEnvIndices = None,
  ) -> list[bool]:
    selected = self._get_indices(indices)
    return [False for _ in selected]

  @staticmethod
  def _actor_obs(obs: dict[str, Any]) -> torch.Tensor:
    actor_obs = obs["actor"]
    if not isinstance(actor_obs, torch.Tensor):
      raise TypeError("SB3 SAC expects concatenated tensor actor observations.")
    return actor_obs.float()

  @staticmethod
  def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32, copy=False)

  def _infos(
    self,
    extras: dict[str, Any],
    terminated: np.ndarray,
    truncated: np.ndarray,
  ) -> list[dict[str, Any]]:
    common = self._common_info(extras)
    # mjlab's LiftingCommand latches ``episode_success`` to 1 for the rest
    # of the episode once the cube reaches the lift target. SB3's
    # EvalCallback looks for the boolean ``is_success`` key when an episode
    # terminates; without it, ``eval/success_rate`` is never written and
    # ``evaluations.npz`` is missing the ``successes`` array, so the
    # training log cannot be aligned with mjlab PPO's
    # ``Episode_Success/mean`` metric.
    #
    # With ``auto_reset=False`` MJLab does not call ``_reset_idx()`` inside
    # ``env.step()``, so the step extras do not contain reset-prefixed episode
    # metrics such as ``Metrics/lift_height/episode_success`` yet. Read the
    # live per-env command metric before this wrapper performs the manual
    # reset below.
    success_metric = self._episode_successes()
    infos: list[dict[str, Any]] = []
    for env_id in range(self.num_envs):
      info = dict(common)
      info["TimeLimit.truncated"] = bool(truncated[env_id] and not terminated[env_id])
      if success_metric is not None:
        info["is_success"] = bool(success_metric[env_id])
      infos.append(info)
    return infos

  def _episode_successes(self) -> list[float] | None:
    get_term = getattr(self.env.command_manager, "get_term", None)
    if get_term is None:
      return None
    active_terms = getattr(self.env.command_manager, "active_terms", [])
    for term_name in active_terms:
      term = get_term(term_name)
      metric = getattr(term, "metrics", {}).get("episode_success")
      if metric is not None:
        return [float(value) for value in metric.detach().cpu().tolist()]
      latched = getattr(term, "episode_success", None)
      if latched is not None:
        return [float(value) for value in latched.detach().cpu().tolist()]

    return None

  @classmethod
  def _common_info(cls, extras: dict[str, Any]) -> dict[str, Any]:
    log = extras.get("log", {})
    if not log:
      return {}
    return {"log": {key: cls._python_value(value) for key, value in log.items()}}

  @staticmethod
  def _python_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
      tensor = value.detach().cpu()
      if tensor.numel() == 1:
        return tensor.item()
      return tensor.tolist()
    if isinstance(value, np.ndarray):
      if value.size == 1:
        return value.item()
      return value.tolist()
    return value
