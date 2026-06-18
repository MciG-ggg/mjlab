from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypedDict, cast

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg


# Stage schemas.


class _RewardCurriculumStageOptional(TypedDict, total=False):
  weight: float
  params: dict[str, Any]


class RewardCurriculumStage(_RewardCurriculumStageOptional):
  step: int


class _TerminationCurriculumStageOptional(TypedDict, total=False):
  params: dict[str, Any]
  time_out: bool


class TerminationCurriculumStage(_TerminationCurriculumStageOptional):
  step: int


class _CommandCurriculumStageOptional(TypedDict, total=False):
  curriculum_stage_name: str
  difficulty: str
  object_pose_range: dict[str, tuple[float, float]]
  reset_anchor_joint_pos: dict[str, float]
  reset_anchor_entity_name: str | None
  reset_object_geom_names: tuple[str, ...]
  reset_object_offset: tuple[float, float, float]
  reset_object_position_noise: tuple[float, float, float]
  reset_object_site_name: str | None
  reset_object_source: str
  reset_object_yaw_range: tuple[float, float]
  target_position_range: dict[str, tuple[float, float]]
  resampling_time_range: tuple[float, float]


class CommandCurriculumStage(_CommandCurriculumStageOptional):
  step: int


# Shared engine.  Stage dicts are passed directly from the public TypedDict
# schemas.  Any key that isn't "step" or "params" is treated as a top-level
# field on the target term config (e.g. "weight" on RewardTermCfg).

_RESERVED_KEYS = {"step", "params"}


def _validate_stages(
  term_cfg: Any,
  term_name: str,
  stages: Sequence[Any],
) -> None:
  """Validate stage ordering, field existence, and param keys."""
  for i in range(1, len(stages)):
    if stages[i]["step"] < stages[i - 1]["step"]:
      raise ValueError(
        f"Curriculum stages must be in nondecreasing step order,"
        f" but stage {i} has step"
        f" {stages[i]['step']} < {stages[i - 1]['step']}."
      )
  for stage in stages:
    for key in stage:
      if key not in _RESERVED_KEYS and not hasattr(term_cfg, key):
        raise AttributeError(
          f"Field '{key}' does not exist on the resolved term config for '{term_name}'."
        )
  for stage in stages:
    unknown = stage.get("params", {}).keys() - term_cfg.params.keys()
    if unknown:
      raise KeyError(
        f"Stage at step {stage['step']} sets unknown param(s)"
        f" {unknown} on term '{term_name}'. Check for typos."
      )


def _apply_stages(
  term_cfg: Any,
  step_counter: int,
  stages: Sequence[Any],
) -> dict[str, torch.Tensor]:
  """Apply staged updates and return a logging snapshot."""
  for stage in stages:
    if step_counter >= stage["step"]:
      for key, value in stage.items():
        if key not in _RESERVED_KEYS:
          setattr(term_cfg, key, value)
      if "params" in stage:
        term_cfg.params.update(stage["params"])
  # Only log values that stages actually reference.
  logged_fields: set[str] = set()
  logged_params: set[str] = set()
  for stage in stages:
    for key in stage:
      if key not in _RESERVED_KEYS:
        logged_fields.add(key)
    for key in stage.get("params", {}):
      logged_params.add(key)
  result: dict[str, torch.Tensor] = {}
  for key in logged_fields:
    value = getattr(term_cfg, key)
    if isinstance(value, (int, float, bool)):
      result[key] = torch.tensor(value)
    elif isinstance(value, torch.Tensor):
      result[key] = value
  for key in logged_params:
    v = term_cfg.params[key]
    if isinstance(v, (int, float, bool)):
      result[key] = torch.tensor(v)
    elif isinstance(v, torch.Tensor):
      result[key] = v
  return result


def _set_nested_dataclass_fields(target: Any, values: dict[str, Any]) -> None:
  for key, value in values.items():
    if not hasattr(target, key):
      raise AttributeError(f"Field '{key}' does not exist on {type(target).__name__}.")
    setattr(target, key, value)


def _num_envs(env: ManagerBasedRlEnv) -> int:
  num_envs = getattr(env, "num_envs", None)
  if num_envs is not None:
    return int(num_envs)
  scene = getattr(env, "scene", None)
  if scene is not None and getattr(scene, "num_envs", None) is not None:
    return int(scene.num_envs)
  cfg = getattr(env, "cfg", None)
  scene_cfg = getattr(cfg, "scene", None)
  if scene_cfg is not None and getattr(scene_cfg, "num_envs", None) is not None:
    return int(scene_cfg.num_envs)
  return 1


def _curriculum_step_counter(env: ManagerBasedRlEnv, step_unit: str) -> int:
  step_counter = int(env.common_step_counter)
  if step_unit in {"env_steps", "vector_steps"}:
    return step_counter
  if step_unit in {"aggregate_env_steps", "sample_steps"}:
    return step_counter * _num_envs(env)
  raise ValueError(
    "Unsupported curriculum step_unit "
    f"{step_unit!r}; expected 'env_steps' or 'aggregate_env_steps'."
  )


# Public wrappers.


class reward_curriculum:
  """Update a reward term's weight and/or params based on training steps.

  Each stage specifies a ``step`` threshold and optionally a ``weight``
  and/or ``params`` dict.  When ``env.common_step_counter`` reaches a
  stage's ``step``, the corresponding values are applied.  Later stages
  take precedence when multiple thresholds are reached.

  Example::

    CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "joint_vel_hinge",
        "stages": [
          {"step": 0, "weight": -0.01},
          {"step": 12000, "weight": -0.1},
          {"step": 24000, "weight": -1.0, "params": {"max_vel": 1.0}},
        ],
      },
    )
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    reward_name: str = cfg.params["reward_name"]
    stages: list[RewardCurriculumStage] = cfg.params["stages"]
    self._term_cfg = env.reward_manager.get_term_cfg(reward_name)
    self._stages = stages
    _validate_stages(self._term_cfg, reward_name, self._stages)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    stages: list[RewardCurriculumStage],
  ) -> dict[str, torch.Tensor]:
    del env_ids, reward_name, stages
    return _apply_stages(self._term_cfg, env.common_step_counter, self._stages)


class termination_curriculum:
  """Update a termination term's params based on training steps.

  Each stage specifies a ``step`` threshold and a ``params`` dict.  When
  ``env.common_step_counter`` reaches a stage's ``step``, the params are
  applied.  Later stages take precedence.

  Example::

    CurriculumTermCfg(
      func=mdp.termination_curriculum,
      params={
        "termination_name": "energy",
        "stages": [
          {"step": 12000, "params": {"threshold": 1000.0}},
          {"step": 24000, "params": {"threshold": 700.0}},
        ],
      },
    )
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    termination_name: str = cfg.params["termination_name"]
    stages: list[TerminationCurriculumStage] = cfg.params["stages"]
    self._term_cfg = env.termination_manager.get_term_cfg(termination_name)
    self._stages = stages
    _validate_stages(self._term_cfg, termination_name, self._stages)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    termination_name: str,
    stages: list[TerminationCurriculumStage],
  ) -> dict[str, torch.Tensor]:
    del env_ids, termination_name, stages
    return _apply_stages(self._term_cfg, env.common_step_counter, self._stages)


class command_curriculum:
  """Update a command term's task difficulty based on training steps.

  Stages may update top-level command fields such as ``difficulty`` or
  ``resampling_time_range`` plus nested range dataclasses such as
  ``object_pose_range`` and ``target_position_range``. Command configs may set
  ``pin_curriculum_stage=True`` to make an explicit CLI/YAML stage selection
  diagnosable without the progressive curriculum advancing it later. Set
  ``step_unit="aggregate_env_steps"`` when stage thresholds should match RL
  sample counts from a vectorized learner rather than full vector-environment
  step calls.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    command_name: str = cfg.params["command_name"]
    stages: list[CommandCurriculumStage] = cfg.params["stages"]
    self._command_name = command_name
    self._step_unit: str = cfg.params.get("step_unit", "env_steps")
    command_cfgs = env.command_manager.cfg
    if command_cfgs is None:
      raise ValueError("command_curriculum requires an active CommandManager.")
    self._term_cfg = command_cfgs[command_name]
    self._stages = stages
    for i in range(1, len(stages)):
      if stages[i]["step"] < stages[i - 1]["step"]:
        raise ValueError(
          "Curriculum stages must be in nondecreasing step order, "
          f"but stage {i} has step {stages[i]['step']} < "
          f"{stages[i - 1]['step']}."
        )
    for stage in stages:
      for key in stage:
        if key not in _RESERVED_KEYS and not hasattr(self._term_cfg, key):
          raise AttributeError(
            f"Field '{key}' does not exist on the resolved command config "
            f"for '{command_name}'."
          )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    stages: list[CommandCurriculumStage],
    step_unit: str = "env_steps",
  ) -> dict[str, torch.Tensor]:
    del env_ids, command_name, stages, step_unit
    if getattr(self._term_cfg, "pin_curriculum_stage", False):
      return {"pinned": torch.tensor(True)}

    step_counter = _curriculum_step_counter(env, self._step_unit)
    stage_index = 0
    for i, stage in enumerate(self._stages):
      if step_counter < stage["step"]:
        continue
      stage_index = i
      for key, value in stage.items():
        if key in _RESERVED_KEYS:
          continue
        if key == "object_pose_range":
          _set_nested_dataclass_fields(
            self._term_cfg.object_pose_range,  # type: ignore[attr-defined]
            cast(dict[str, Any], value),
          )
        elif key == "target_position_range":
          _set_nested_dataclass_fields(
            self._term_cfg.target_position_range,  # type: ignore[attr-defined]
            cast(dict[str, Any], value),
          )
        else:
          setattr(self._term_cfg, key, value)
    return {"stage": torch.tensor(stage_index), "step": torch.tensor(step_counter)}
