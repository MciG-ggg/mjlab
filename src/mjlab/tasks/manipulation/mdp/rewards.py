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


def _joint_below_threshold(
  env: ManagerBasedRlEnv,
  entity_name: str | None,
  joint_name: str,
  threshold: float | None,
) -> torch.Tensor:
  if entity_name is None or threshold is None:
    return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  entity: Entity = env.scene[entity_name]
  joint_id = entity.joint_names.index(joint_name)
  return entity.data.joint_pos[:, joint_id] <= threshold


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


def pick101_reach_reward(
  env: ManagerBasedRlEnv,
  object_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  scale: float = 10.0,
) -> torch.Tensor:
  """ggand0/pick-101 v11 reach reward: ``1 - tanh(scale * ||ee-cube||)``."""
  robot: Entity = env.scene[asset_cfg.name]
  obj: Entity = env.scene[object_name]
  ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  obj_pos_w = obj.data.root_link_pos_w
  distance = torch.norm(ee_pos_w - obj_pos_w, dim=-1)
  return 1.0 - torch.tanh(scale * distance)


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
  closed_entity_name: str | None = None,
  closed_joint_name: str = "gripper",
  closed_threshold: float | None = None,
) -> torch.Tensor:
  """Reward stable jaw-object contact.

  If the sensor resolves fixed and moving jaw primaries, ``require_both_jaws``
  grants reward only when both sides touch the object. When a gripper joint
  threshold is provided, the reward also requires the gripper to be physically
  closed, matching ggando/pick-101's ``is_grasping`` definition instead of
  rewarding transient contacts while the policy commands the jaw open.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  if require_both_jaws:
    contact = _two_jaw_contact(sensor, force_threshold)
  else:
    contact = _contact_found(sensor, force_threshold).any(dim=-1)
  closed = _joint_below_threshold(
    env, closed_entity_name, closed_joint_name, closed_threshold
  )
  return (contact & closed).float()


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


def object_height_threshold_bonus(
  env: ManagerBasedRlEnv,
  object_name: str,
  threshold: float,
) -> torch.Tensor:
  """Binary bonus when an object is at or above a height threshold."""
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  return (height >= threshold).to(height.dtype)


def object_height_above_bonus(
  env: ManagerBasedRlEnv,
  object_name: str,
  threshold: float,
) -> torch.Tensor:
  """Binary pick-101 bonus when an object is strictly above a height."""
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  return (height > threshold).to(height.dtype)


def grasped_lift_height_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  object_name: str,
  min_height: float = 0.02,
  target_height: float = 0.16,
  force_threshold: float = 1.0e-4,
  closed_entity_name: str | None = None,
  closed_joint_name: str = "gripper",
  closed_threshold: float | None = None,
) -> torch.Tensor:
  """Lift progress gated by two-sided jaw contact."""
  closed = _joint_below_threshold(
    env, closed_entity_name, closed_joint_name, closed_threshold
  )
  grasped = (_two_jaw_contact(env.scene[sensor_name], force_threshold) & closed).float()
  lift = object_lift_height_reward(
    env,
    object_name=object_name,
    min_height=min_height,
    target_height=target_height,
  )
  return grasped * lift


def pick101_grasped_lift_progress_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  object_name: str,
  min_height: float = 0.015,
  force_threshold: float = 1.0e-4,
  closed_entity_name: str | None = None,
  closed_joint_name: str = "gripper",
  closed_threshold: float | None = None,
) -> torch.Tensor:
  """ggand0/pick-101 v11 continuous lift progress while grasping.

  Mirrors ``max(0, cube_z - 0.015) / (env.lift_height - 0.015)`` from
  ``LiftCubeCartesianEnv.reward_v11``. The value is intentionally not capped
  above 1.0, matching the reference implementation.
  """
  closed = _joint_below_threshold(
    env, closed_entity_name, closed_joint_name, closed_threshold
  )
  grasped = (_two_jaw_contact(env.scene[sensor_name], force_threshold) & closed).float()
  obj: Entity = env.scene[object_name]
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  height = obj.data.root_link_pos_w[:, 2]
  denom = max(command.cfg.lift_success_height - min_height, 1.0e-6)
  lift_progress = ((height - min_height).clamp_min(0.0)) / denom
  return grasped * lift_progress


def grasp_drop_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  """V11 drop penalty when a two-jaw grasp is lost after being established."""
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  return command.metrics["drop_contact"]


def command_success_bonus(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  """Bonus for the active command success condition."""
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  return command.compute_success().to(torch.float32)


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


def pick101_push_down_penalty(
  env: ManagerBasedRlEnv,
  object_name: str,
  min_height: float = 0.01,
  scale: float = 50.0,
) -> torch.Tensor:
  """ggand0/pick-101 v11 push-down penalty magnitude.

  The reference subtracts ``(0.01 - cube_z) * 50`` only below 1 cm.
  """
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  return (min_height - height).clamp_min(0.0) * scale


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


def conditional_action_rate_l2(
  env: ManagerBasedRlEnv,
  object_name: str,
  min_height: float,
  coefficient: float = 0.01,
) -> torch.Tensor:
  """V11 / V18 conditional action-rate penalty.

  Penalises ``||a_t - a_{t-1}||^2`` only when the object has been lifted
  above ``min_height``. Without the gate the agent learns to hold the
  policy still at mid-air heights to avoid the rate cost (ggando devlog
  2026-01-02 observed the agent parking at z=0.054 m). With the gate the
  penalty only fires when the object is close to the target and the
  agent has no incentive to hold still.

  Reads the previous raw action from the manager-level history, so the
  penalty is applied in policy-output space (task-space deltas under
  DifferentialIKAction, joint deltas under JointPositionAction).
  """
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  gate = (height > min_height).to(height.dtype)
  action = env.action_manager.action
  prev_action = env.action_manager.prev_action
  delta_sq = (action - prev_action).square().sum(dim=-1)
  return -coefficient * gate * delta_sq


def held_at_target_bonus(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_name: str,
  target_height: float,
  hold_steps: int,
  per_step_bonus: float = 0.5,
) -> torch.Tensor:
  """V19-style escalating hold bonus.

  Each step where the object is at or above ``target_height`` adds
  ``per_step_bonus * min(hold_count, hold_steps)`` to the reward, where
  ``hold_count`` is the number of consecutive steps the object has
  stayed at or above the target. The counter is reset on resample and
  maintained by ``LiftingCommand._update_metrics``.

  Without the escalating term the agent oscillates around the target
  threshold (each dip resets the success counter) and never accumulates
  enough hold_steps for EvalCallback to record a success.
  """
  obj: Entity = env.scene[object_name]
  height = obj.data.root_link_pos_w[:, 2]
  at_target = (height >= target_height).to(height.dtype)
  command = cast(LiftingCommand, env.command_manager.get_term(command_name))
  hold_count = command.hold_count.clamp(max=hold_steps).to(height.dtype)
  return at_target * per_step_bonus * hold_count
