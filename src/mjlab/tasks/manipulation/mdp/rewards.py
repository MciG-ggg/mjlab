from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.manipulation.mdp.commands import (
  LiftingCommand,
  MultiCubeLiftingCommand,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _contact_found(sensor: ContactSensor, force_threshold: float) -> torch.Tensor:
  """Return per-primary contact flags for a contact sensor."""
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).any(dim=-1)
  if data.force is not None:
    force_mag = torch.norm(data.force, dim=-1)
    return force_mag > force_threshold
  assert data.found is not None
  return data.found > 0


def _two_jaw_contact(sensor: ContactSensor, force_threshold: float) -> torch.Tensor:
  contact = _contact_found(sensor, force_threshold)
  primary_names = sensor.primary_names
  fixed_ids = [
    i for i, name in enumerate(primary_names) if name.startswith("fixed_jaw")
  ]
  moving_ids = [
    i for i, name in enumerate(primary_names) if name.startswith("moving_jaw")
  ]
  if fixed_ids and moving_ids:
    fixed = contact[:, fixed_ids].any(dim=-1)
    moving = contact[:, moving_ids].any(dim=-1)
    return fixed & moving
  return contact.any(dim=-1)


def staged_position_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_name: str,
  reaching_std: float,
  bringing_std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Curriculum reward that gates lifting bonus on reaching progress.

  Returns reaching * (1 + bringing), where both terms are Gaussian kernels
  over position error. Ensures learning signal for approach before lift.
  """
  robot: Entity = env.scene[asset_cfg.name]
  obj: Entity = env.scene[object_name]
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  obj_pos_w = obj.data.root_link_pos_w
  reach_error = torch.sum(torch.square(ee_pos_w - obj_pos_w), dim=-1)
  reaching = torch.exp(-reach_error / reaching_std**2)
  position_error = torch.sum(torch.square(command.target_pos - obj_pos_w), dim=-1)
  bringing = torch.exp(-position_error / bringing_std**2)
  return reaching * (1.0 + bringing)


def bring_object_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_name: str,
  std: float,
) -> torch.Tensor:
  obj: Entity = env.scene[object_name]
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  position_error = torch.sum(
    torch.square(command.target_pos - obj.data.root_link_pos_w), dim=-1
  )
  return torch.exp(-position_error / std**2)


def gripper_object_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  require_both_jaws: bool = True,
  force_threshold: float = 1.0e-4,
) -> torch.Tensor:
  """Reward stable jaw-object contact.

  If the sensor resolves fixed and moving jaw primaries, ``require_both_jaws``
  grants reward only when both sides touch the object. This follows the
  pick-101-style idea of rewarding a real grasp signal before lift progress.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  if require_both_jaws:
    return _two_jaw_contact(sensor, force_threshold).float()
  return _contact_found(sensor, force_threshold).any(dim=-1).float()


def object_lift_height_reward(
  env: ManagerBasedRlEnv,
  object_name: str,
  min_height: float = 0.02,
  target_height: float = 0.16,
) -> torch.Tensor:
  """Linear lift-progress reward from tabletop height to target height."""
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  denom = max(target_height - min_height, 1.0e-6)
  return ((height - min_height) / denom).clamp(0.0, 1.0)


def grasped_lift_height_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  object_name: str,
  min_height: float = 0.02,
  target_height: float = 0.16,
  force_threshold: float = 1.0e-4,
) -> torch.Tensor:
  """Lift progress gated by two-sided jaw contact."""
  grasped = _two_jaw_contact(env.scene[sensor_name], force_threshold).float()
  lift = object_lift_height_reward(
    env,
    object_name=object_name,
    min_height=min_height,
    target_height=target_height,
  )
  return grasped * lift


def object_below_height_penalty(
  env: ManagerBasedRlEnv,
  object_name: str,
  min_height: float = 0.018,
  margin: float = 0.02,
) -> torch.Tensor:
  """Penalty magnitude when the object is pushed below its expected rest height."""
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  return ((min_height - height).clamp_min(0.0) / max(margin, 1.0e-6)).square()


def multi_cube_staged_position_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  reaching_std: float,
  bringing_std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Staged reward for the target cube selected by MultiCubeLiftingCommand."""
  robot: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_term(command_name)
  if not isinstance(command, MultiCubeLiftingCommand):
    raise TypeError(
      f"Command '{command_name}' must be a MultiCubeLiftingCommand, got {type(command)}"
    )
  ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  obj_pos_w = command.target_object_pos()
  reach_error = torch.sum(torch.square(ee_pos_w - obj_pos_w), dim=-1)
  reaching = torch.exp(-reach_error / reaching_std**2)
  position_error = torch.sum(torch.square(command.target_pos - obj_pos_w), dim=-1)
  bringing = torch.exp(-position_error / bringing_std**2)
  return reaching * (1.0 + bringing)


def multi_cube_bring_object_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  """Gaussian reward for bringing the selected target cube to goal."""
  command = env.command_manager.get_term(command_name)
  if not isinstance(command, MultiCubeLiftingCommand):
    raise TypeError(
      f"Command '{command_name}' must be a MultiCubeLiftingCommand, got {type(command)}"
    )
  obj_pos_w = command.target_object_pos()
  position_error = torch.sum(torch.square(command.target_pos - obj_pos_w), dim=-1)
  return torch.exp(-position_error / std**2)


def joint_velocity_hinge_penalty(
  env: ManagerBasedRlEnv,
  max_vel: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Quadratic hinge penalty on joint velocities exceeding a symmetric limit.

  Penalizes only the amount by which |v| exceeds max_vel. Returns a negative
  penalty, shaped as the negative squared L2 norm of the excess velocities.
  """
  robot: Entity = env.scene[asset_cfg.name]
  joint_vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  excess = (joint_vel.abs() - max_vel).clamp_min(0.0)
  return (excess**2).sum(dim=-1)
