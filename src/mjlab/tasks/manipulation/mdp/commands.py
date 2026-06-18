from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  quat_from_euler_xyz,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def _contact_found(sensor: ContactSensor, force_threshold: float) -> torch.Tensor:
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).any(dim=-1)
  if data.force is not None:
    force_mag = torch.norm(data.force, dim=-1)
    return force_mag > force_threshold
  assert data.found is not None
  return data.found > 0


def _two_jaw_contact(
  contact: torch.Tensor,
  primary_names: Sequence[str],
) -> torch.Tensor:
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


@dataclass(kw_only=True)
class LiftCurriculumStageCfg:
  """Typed reset/success contract for a SO-101 lift curriculum stage.

  The command implementation remains generic: it copies a selected stage into
  the existing reset/success fields before resampling. Robot-specific numbers
  live in task config, not in reward or command logic.
  """

  stage_id: int
  name: str
  description: str = ""
  reset_robot_joint_pos: dict[str, float] = field(default_factory=dict)
  reset_gripper_target: float | None = None
  reset_object_source: Literal["range", "geom_midpoint", "site"] = "range"
  reset_anchor_entity_name: str | None = None
  reset_object_geom_names: tuple[str, ...] = ()
  reset_object_site_name: str | None = None
  reset_object_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
  reset_object_position_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)
  reset_object_yaw_range: tuple[float, float] = (0.0, 0.0)
  object_pose_range: dict[str, tuple[float, float]] | None = None
  target_position_range: dict[str, tuple[float, float]] | None = None
  lift_success_height: float = 0.08
  lift_success_hold_steps: int = 10
  expect_reset_gripper_closed: bool = False
  expect_reset_two_jaw_contact: bool = False
  expect_reset_below_success_height: bool = False


class LiftingCommand(CommandTerm):
  cfg: LiftingCommandCfg

  def __init__(self, cfg: LiftingCommandCfg, env: ManagerBasedRlEnv):
    self._apply_curriculum_stage_cfg(cfg)
    super().__init__(cfg, env)

    self.object: Entity = env.scene[cfg.entity_name]
    self._success_gripper_entity: Entity | None = None
    self._success_gripper_joint_id: int | None = None
    if (
      cfg.success_gripper_entity_name is not None
      and cfg.success_gripper_closed_threshold is not None
    ):
      gripper_entity: Entity = env.scene[cfg.success_gripper_entity_name]
      self._success_gripper_entity = gripper_entity
      self._success_gripper_joint_id = gripper_entity.joint_names.index(
        cfg.success_gripper_joint_name
      )
    self._reset_anchor_entity: Entity | None = None
    if cfg.reset_anchor_entity_name is not None:
      anchor_entity = env.scene[cfg.reset_anchor_entity_name]
      self._reset_anchor_entity = anchor_entity
      if cfg.reset_object_source == "geom_midpoint":
        if len(cfg.reset_object_geom_names) == 0:
          raise ValueError(
            "reset_object_geom_names must be set when "
            "reset_object_source='geom_midpoint'."
          )
        for name in cfg.reset_object_geom_names:
          anchor_entity.geom_names.index(name)
      elif cfg.reset_object_source == "site":
        if cfg.reset_object_site_name is None:
          raise ValueError(
            "reset_object_site_name must be set when reset_object_source='site'."
          )
        anchor_entity.site_names.index(cfg.reset_object_site_name)

    self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
    self.episode_success = torch.zeros(self.num_envs, device=self.device)
    self._prev_success_contact = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    # V19: number of consecutive steps the object has stayed at or above
    # the lift target. Reset to 0 on resample. Read by the
    # held_at_target_bonus reward term and exposed as a metric so the
    # training log shows the per-env hold streak.
    self.hold_count = torch.zeros(self.num_envs, device=self.device)

    self.metrics["object_height"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_goal"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_lift_success_height"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["success_contact"] = torch.ones(self.num_envs, device=self.device)
    self.metrics["drop_contact"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["lift_hold_success"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["episode_success"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["hold_count"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["curriculum_stage_id"] = torch.full(
      (self.num_envs,),
      float(self._active_curriculum_stage_id()),
      device=self.device,
    )

  @property
  def command(self) -> torch.Tensor:
    return self.target_pos

  def _update_metrics(self) -> None:
    object_pos_w = self.object.data.root_link_pos_w
    object_height = object_pos_w[:, 2]
    position_error = torch.norm(self.target_pos - object_pos_w, dim=-1)
    position_success = position_error < self.cfg.success_threshold

    at_lift_success_height = object_height >= self.cfg.lift_success_height
    success_contact = self._success_contact()
    drop_contact = self._prev_success_contact & ~success_contact
    lift_hold_step = at_lift_success_height & success_contact

    # Increment the pick-101 lift streak while at/above the lift target and,
    # when configured, still in two-sided jaw contact. Reset to zero the
    # moment either requirement drops. This makes SO-101 stage success match
    # ggand0/pick-101: grasp + lift + 150-step hold, not 3D target placement.
    self.hold_count = torch.where(
      lift_hold_step,
      self.hold_count + 1.0,
      torch.zeros_like(self.hold_count),
    )
    lift_hold_success = self.hold_count >= float(self.cfg.lift_success_hold_steps)
    if self.cfg.success_mode == "lift_hold":
      at_goal = lift_hold_success
    else:
      at_goal = position_success

    # Latch episode_success to 1 once the configured success condition is met.
    self.episode_success = torch.maximum(self.episode_success, at_goal.float())
    self._prev_success_contact = success_contact

    self.metrics["object_height"] = object_height
    self.metrics["position_error"] = position_error
    self.metrics["at_goal"] = at_goal.float()
    self.metrics["at_lift_success_height"] = at_lift_success_height.float()
    self.metrics["success_contact"] = success_contact.float()
    self.metrics["drop_contact"] = drop_contact.float()
    self.metrics["lift_hold_success"] = lift_hold_success.float()
    self.metrics["episode_success"] = self.episode_success
    self.metrics["hold_count"] = self.hold_count

  def compute_success(self) -> torch.Tensor:
    """Return the active success condition for termination/evaluation metrics."""
    if self.cfg.success_mode == "lift_hold":
      return self.metrics["lift_hold_success"] > 0
    return self.metrics["position_error"] < self.cfg.success_threshold

  def _success_contact(self) -> torch.Tensor:
    if self.cfg.success_contact_sensor_name is None:
      contact_found = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    else:
      sensor: ContactSensor = self._env.scene[self.cfg.success_contact_sensor_name]
      contact = _contact_found(sensor, self.cfg.success_force_threshold)
      if self.cfg.success_requires_both_jaws:
        contact_found = _two_jaw_contact(contact, sensor.primary_names)
      else:
        contact_found = contact.any(dim=-1)
    return contact_found & self._success_gripper_closed()

  def _success_gripper_closed(self) -> torch.Tensor:
    if (
      self._success_gripper_entity is None
      or self._success_gripper_joint_id is None
      or self.cfg.success_gripper_closed_threshold is None
    ):
      return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    joint_pos = self._success_gripper_entity.data.joint_pos[
      :, self._success_gripper_joint_id
    ]
    return joint_pos <= self.cfg.success_gripper_closed_threshold

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._apply_curriculum_stage_cfg(self.cfg)
    n = len(env_ids)

    # Reset episode success and hold streak for resampled envs.
    self.episode_success[env_ids] = 0.0
    self.hold_count[env_ids] = 0.0
    self._prev_success_contact[env_ids] = False
    self.metrics["curriculum_stage_id"][env_ids] = float(
      self._active_curriculum_stage_id()
    )

    # Set target position based on difficulty mode.
    if self.cfg.difficulty == "fixed":
      target_pos = torch.tensor(
        [0.4, 0.0, 0.3], device=self.device, dtype=torch.float32
      ).expand(n, 3)
      self.target_pos[env_ids] = target_pos + self._env.scene.env_origins[env_ids]
    else:
      assert self.cfg.difficulty == "dynamic"
      r = self.cfg.target_position_range
      lower = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
      upper = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
      target_pos = sample_uniform(lower, upper, (n, 3), device=self.device)
      self.target_pos[env_ids] = target_pos + self._env.scene.env_origins[env_ids]

    # Reset robot to the selected stage posture before placing the object.  The
    # stage posture is used by both anchor-based resets (stage 1/2) and
    # range-based near-cube resets (stage 3).
    reset_anchor = self._current_reset_anchor()
    if reset_anchor is not None and self.cfg.reset_anchor_joint_pos:
      self._write_reset_anchor_joint_state(reset_anchor, env_ids)
      self._env.scene.write_data_to_sim()
      self._env.sim.forward()
      self._env.scene.update(dt=0.0)
      self._sync_action_posture_targets(env_ids)

    # Reset object to new position.
    if self.cfg.reset_object_source != "range":
      self._resample_object_from_reset_anchor(env_ids)
    elif self.cfg.object_pose_range is not None:
      r = self.cfg.object_pose_range
      lower = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
      upper = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
      pos = sample_uniform(lower, upper, (n, 3), device=self.device)
      pos = pos + self._env.scene.env_origins[env_ids]

      # Sample orientation (yaw only, keep upright).
      yaw = sample_uniform(r.yaw[0], r.yaw[1], (n,), device=self.device)
      quat = quat_from_euler_xyz(
        torch.zeros(n, device=self.device),  # roll
        torch.zeros(n, device=self.device),  # pitch
        yaw,
      )
      pose = torch.cat([pos, quat], dim=-1)

      velocity = torch.zeros(n, 6, device=self.device)

      self.object.write_root_link_pose_to_sim(pose, env_ids=env_ids)
      self.object.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)

    # Refresh entity buffers after the reset pose write so contact sensors and
    # immediate post-reset observations see the staged already-grasped state.
    self._env.scene.write_data_to_sim()
    self._env.sim.forward()
    self._env.scene.update(dt=0.0)

  def _update_command(self) -> None:
    pass

  def _resample_object_from_reset_anchor(self, env_ids: torch.Tensor) -> None:
    """Place the object from a robot-relative reset anchor.

    This supports ggando/pick-101-style lift curricula: stage 1 can start with
    the cube already between the SO-101 fingertip pads at lift height, while
    later stages can switch back to the table-top random ``object_pose_range``
    path. The mechanism is generic (anchor entity + named geoms/site + offset)
    so robot-specific constants stay in the task config.
    """
    anchor = self._current_reset_anchor()
    if anchor is None:
      raise ValueError(
        "reset_anchor_entity_name must be set when reset_object_source is not 'range'."
      )

    n = len(env_ids)

    # The object anchor depends on the selected robot joints. Refresh
    # kinematics locally so anchor geoms/sites are current before placing the
    # cube. ManagerBasedRlEnv still performs its normal post-reset forward pass.
    self._env.scene.write_data_to_sim()
    self._env.sim.forward()
    self._env.scene.update(dt=0.0)

    if self.cfg.reset_object_source == "geom_midpoint":
      if len(self.cfg.reset_object_geom_names) == 0:
        raise ValueError("reset_object_geom_names resolved to no geoms.")
      geom_ids = torch.tensor(
        [anchor.geom_names.index(name) for name in self.cfg.reset_object_geom_names],
        device=self.device,
        dtype=torch.long,
      )
      anchor_pos = anchor.data.geom_pos_w[env_ids][:, geom_ids].mean(dim=1)
    elif self.cfg.reset_object_source == "site":
      if self.cfg.reset_object_site_name is None:
        raise ValueError(
          "reset_object_site_name must be set when reset_object_source='site'."
        )
      site_id = anchor.site_names.index(self.cfg.reset_object_site_name)
      anchor_pos = anchor.data.site_pos_w[env_ids, site_id]
    else:
      raise ValueError(
        f"Unsupported reset_object_source={self.cfg.reset_object_source}"
      )

    offset = torch.tensor(self.cfg.reset_object_offset, device=self.device)
    pos = anchor_pos + offset
    if self.cfg.reset_object_position_noise != (0.0, 0.0, 0.0):
      noise = torch.tensor(
        self.cfg.reset_object_position_noise, device=self.device
      ).abs()
      pos += sample_uniform(-noise, noise, (n, 3), device=self.device)

    yaw_range = self.cfg.reset_object_yaw_range
    yaw = sample_uniform(yaw_range[0], yaw_range[1], (n,), device=self.device)
    quat = quat_from_euler_xyz(
      torch.zeros(n, device=self.device),
      torch.zeros(n, device=self.device),
      yaw,
    )
    pose = torch.cat([pos, quat], dim=-1)
    velocity = torch.zeros(n, 6, device=self.device)
    self.object.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    self.object.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)

  def _current_reset_anchor(self) -> Entity | None:
    if self.cfg.reset_anchor_entity_name is not None:
      return self._env.scene[self.cfg.reset_anchor_entity_name]
    return self._reset_anchor_entity

  def _active_curriculum_stage_id(self) -> int:
    if not self.cfg.curriculum_stage_name:
      return 0
    stage = self._find_curriculum_stage(self.cfg.curriculum_stage_name)
    return stage.stage_id

  def _find_curriculum_stage(self, name: str) -> LiftCurriculumStageCfg:
    for stage in self.cfg.curriculum_stages:
      if stage.name == name:
        return stage
    available = ", ".join(stage.name for stage in self.cfg.curriculum_stages)
    raise ValueError(
      f"Unknown lift curriculum stage {name!r}. Available stages: {available}"
    )

  @staticmethod
  def _apply_curriculum_stage_cfg(cfg: LiftingCommandCfg) -> None:
    if not cfg.curriculum_stage_name:
      return
    stage = None
    for candidate in cfg.curriculum_stages:
      if candidate.name == cfg.curriculum_stage_name:
        stage = candidate
        break
    if stage is None:
      available = ", ".join(candidate.name for candidate in cfg.curriculum_stages)
      raise ValueError(
        f"Unknown lift curriculum stage {cfg.curriculum_stage_name!r}. "
        f"Available stages: {available}"
      )

    reset_joint_pos = dict(stage.reset_robot_joint_pos)
    if stage.reset_gripper_target is not None:
      reset_joint_pos["gripper"] = stage.reset_gripper_target
    cfg.reset_anchor_joint_pos = reset_joint_pos
    cfg.reset_object_source = stage.reset_object_source
    cfg.reset_anchor_entity_name = stage.reset_anchor_entity_name
    cfg.reset_object_geom_names = stage.reset_object_geom_names
    cfg.reset_object_site_name = stage.reset_object_site_name
    cfg.reset_object_offset = stage.reset_object_offset
    cfg.reset_object_position_noise = stage.reset_object_position_noise
    cfg.reset_object_yaw_range = stage.reset_object_yaw_range
    cfg.lift_success_height = stage.lift_success_height
    cfg.lift_success_hold_steps = stage.lift_success_hold_steps
    if stage.object_pose_range is not None:
      if cfg.object_pose_range is None:
        cfg.object_pose_range = LiftingCommandCfg.ObjectPoseRangeCfg()
      _set_range_fields(cfg.object_pose_range, stage.object_pose_range)
    if stage.target_position_range is not None:
      _set_range_fields(cfg.target_position_range, stage.target_position_range)

  def _write_reset_anchor_joint_state(
    self,
    anchor: Entity,
    env_ids: torch.Tensor,
  ) -> None:
    if not self.cfg.reset_anchor_joint_pos:
      return
    joint_names = list(self.cfg.reset_anchor_joint_pos)
    joint_ids = torch.tensor(
      [anchor.joint_names.index(name) for name in joint_names],
      device=self.device,
      dtype=torch.long,
    )
    joint_pos = anchor.data.joint_pos[env_ids].clone()
    joint_vel = anchor.data.joint_vel[env_ids].clone()
    values = torch.tensor(
      [self.cfg.reset_anchor_joint_pos[name] for name in joint_names],
      device=self.device,
      dtype=joint_pos.dtype,
    )
    joint_pos[:, joint_ids] = values
    joint_vel[:, joint_ids] = 0.0
    anchor.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    anchor.set_joint_position_target(joint_pos, env_ids=env_ids)

  def _sync_action_posture_targets(self, env_ids: torch.Tensor) -> None:
    """Align IK posture regularization with the active reset posture.

    SO-101 stage 2/3 resets intentionally start away from the XML default
    posture. Without this sync, a zero Cartesian action can still move the arm
    through the IK null-space toward the default posture and disturb the reset
    grasp before the policy has acted.
    """
    if self.cfg.reset_anchor_entity_name is None or not self.cfg.reset_anchor_joint_pos:
      return
    action_manager = getattr(self._env, "action_manager", None)
    if action_manager is None:
      return
    stage = None
    if self.cfg.curriculum_stage_name:
      try:
        stage = self._find_curriculum_stage(self.cfg.curriculum_stage_name)
      except ValueError:
        stage = None
    lock_gripper = bool(stage.expect_reset_gripper_closed) if stage else False
    for action_name in action_manager.active_terms:
      action_term = action_manager.get_term(action_name)
      action_cfg = getattr(action_term, "cfg", None)
      if getattr(action_cfg, "entity_name", None) != self.cfg.reset_anchor_entity_name:
        continue
      set_posture_target = getattr(action_term, "set_posture_target", None)
      if callable(set_posture_target):
        set_posture_target(self.cfg.reset_anchor_joint_pos, env_ids=env_ids)
      reset_desired_pose = getattr(action_term, "reset_desired_pose_from_current", None)
      if callable(reset_desired_pose):
        reset_desired_pose(env_ids=env_ids)
      set_fixed_position_target = getattr(action_term, "set_fixed_position_target", None)
      if callable(set_fixed_position_target) and "gripper" in self.cfg.reset_anchor_joint_pos:
        set_fixed_position_target(
          {"gripper": self.cfg.reset_anchor_joint_pos["gripper"]},
          env_ids=env_ids,
          enabled=lock_gripper,
        )

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    for batch in env_indices:
      target_pos = self.target_pos[batch].cpu().numpy()
      visualizer.add_sphere(
        center=target_pos,
        radius=0.03,
        color=self.cfg.viz.target_color,
        label=f"target_position_{batch}",
      )


class MultiCubeLiftingCommand(CommandTerm):
  """Selects one of N cubes as the target at each reset."""

  cfg: MultiCubeLiftingCommandCfg

  def __init__(
    self,
    cfg: MultiCubeLiftingCommandCfg,
    env: ManagerBasedRlEnv,
  ):
    super().__init__(cfg, env)

    self.cubes = [env.scene[name] for name in cfg.entity_names]
    self._num_cubes = len(self.cubes)

    geom_ids = [c.indexing.geom_ids for c in self.cubes]
    max_geoms = max(g.shape[0] for g in geom_ids)
    self._padded_geom_ids = torch.full(
      (self._num_cubes, max_geoms),
      -999,
      device=self.device,
      dtype=geom_ids[0].dtype,
    )
    for i, g in enumerate(geom_ids):
      self._padded_geom_ids[i, : g.shape[0]] = g

    self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
    self.episode_success = torch.zeros(self.num_envs, device=self.device)
    self.target_selection = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )

    self._env_arange = torch.arange(self.num_envs, device=self.device)
    self._cached_target_obj_pos = torch.zeros(self.num_envs, 3, device=self.device)

    self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_goal"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["episode_success"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target_pos

  @property
  def target_geom_ids(self) -> torch.Tensor:
    """Geom IDs of the target cube per env. Shape: (B, K)."""
    return self._padded_geom_ids[self.target_selection]

  def target_object_pos(self) -> torch.Tensor:
    """Position of the target cube per env.

    Cached per step — updated in _update_metrics which runs before rewards.
    """
    return self._cached_target_obj_pos

  def _update_metrics(self) -> None:
    all_pos = torch.stack([c.data.root_link_pos_w for c in self.cubes])
    self._cached_target_obj_pos = all_pos[self.target_selection, self._env_arange]
    obj_pos = self._cached_target_obj_pos
    error = torch.norm(self.target_pos - obj_pos, dim=-1)
    at_goal = (error < self.cfg.success_threshold).float()
    self.episode_success = torch.maximum(self.episode_success, at_goal)
    self.metrics["position_error"] = error
    self.metrics["at_goal"] = at_goal
    self.metrics["episode_success"] = self.episode_success

  def compute_success(self) -> torch.Tensor:
    return self.metrics["position_error"] < self.cfg.success_threshold

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    self.episode_success[env_ids] = 0.0

    self.target_selection[env_ids] = torch.randint(
      0, self._num_cubes, (n,), device=self.device
    )

    if self.cfg.difficulty == "fixed":
      target = torch.tensor([0.4, 0.0, 0.3], device=self.device).expand(n, 3)
      self.target_pos[env_ids] = target + self._env.scene.env_origins[env_ids]
    else:
      r = self.cfg.target_position_range
      lo = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
      hi = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
      target = sample_uniform(lo, hi, (n, 3), device=self.device)
      self.target_pos[env_ids] = target + self._env.scene.env_origins[env_ids]

    r = self.cfg.object_pose_range
    lo = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
    hi = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
    for cube in self.cubes:
      pos = sample_uniform(lo, hi, (n, 3), device=self.device)
      pos = pos + self._env.scene.env_origins[env_ids]
      yaw = sample_uniform(r.yaw[0], r.yaw[1], (n,), device=self.device)
      quat = quat_from_euler_xyz(
        torch.zeros(n, device=self.device),
        torch.zeros(n, device=self.device),
        yaw,
      )
      pose = torch.cat([pos, quat], dim=-1)
      velocity = torch.zeros(n, 6, device=self.device)
      cube.write_root_link_pose_to_sim(pose, env_ids=env_ids)
      cube.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)

  def _update_command(self) -> None:
    pass

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    for batch in env_indices:
      target_pos = self.target_pos[batch].cpu().numpy()
      visualizer.add_sphere(
        center=target_pos,
        radius=0.03,
        color=(1.0, 0.5, 0.0, 0.3),
        label=f"target_position_{batch}",
      )
      cube_pos = self.target_object_pos()[batch].cpu().numpy()
      marker = cube_pos.copy()
      marker[2] += 0.04
      visualizer.add_sphere(
        center=marker,
        radius=0.01,
        color=(1.0, 0.0, 0.0, 1.0),
        label=f"target_cube_marker_{batch}",
      )


@dataclass(kw_only=True)
class MultiCubeLiftingCommandCfg(CommandTermCfg):
  entity_names: tuple[str, ...] = ()
  success_threshold: float = 0.05
  difficulty: Literal["fixed", "dynamic"] = "fixed"

  @dataclass
  class TargetPositionRangeCfg:
    x: tuple[float, float] = (0.3, 0.5)
    y: tuple[float, float] = (-0.2, 0.2)
    z: tuple[float, float] = (0.2, 0.4)

  target_position_range: TargetPositionRangeCfg = field(
    default_factory=TargetPositionRangeCfg
  )

  @dataclass
  class ObjectPoseRangeCfg:
    x: tuple[float, float] = (0.25, 0.40)
    y: tuple[float, float] = (-0.15, 0.15)
    z: tuple[float, float] = (0.02, 0.05)
    yaw: tuple[float, float] = (-math.pi, math.pi)

  object_pose_range: ObjectPoseRangeCfg = field(default_factory=ObjectPoseRangeCfg)

  def build(self, env: ManagerBasedRlEnv) -> MultiCubeLiftingCommand:
    return MultiCubeLiftingCommand(self, env)


@dataclass(kw_only=True)
class LiftingCommandCfg(CommandTermCfg):
  entity_name: str
  success_threshold: float = 0.05
  success_mode: Literal["position", "lift_hold"] = "position"
  lift_success_height: float = 0.08
  lift_success_hold_steps: int = 1
  success_contact_sensor_name: str | None = None
  success_requires_both_jaws: bool = False
  success_force_threshold: float = 1.0e-4
  success_gripper_entity_name: str | None = None
  success_gripper_joint_name: str = "gripper"
  success_gripper_closed_threshold: float | None = None
  difficulty: Literal["fixed", "dynamic"] = "fixed"
  reset_object_source: Literal["range", "geom_midpoint", "site"] = "range"
  reset_anchor_entity_name: str | None = None
  reset_anchor_joint_pos: dict[str, float] = field(default_factory=dict)
  reset_object_geom_names: tuple[str, ...] = ()
  reset_object_site_name: str | None = None
  reset_object_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
  reset_object_position_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)
  reset_object_yaw_range: tuple[float, float] = (0.0, 0.0)
  curriculum_stage_name: str = ""
  pin_curriculum_stage: bool = False
  curriculum_stages: tuple[LiftCurriculumStageCfg, ...] = ()

  @dataclass
  class TargetPositionRangeCfg:
    """Configuration for target position sampling in dynamic mode."""

    x: tuple[float, float] = (0.3, 0.5)
    y: tuple[float, float] = (-0.2, 0.2)
    z: tuple[float, float] = (0.2, 0.4)

  # Only used in dynamic mode.
  target_position_range: TargetPositionRangeCfg = field(
    default_factory=TargetPositionRangeCfg
  )

  @dataclass
  class ObjectPoseRangeCfg:
    """Configuration for object pose sampling when resampling commands."""

    x: tuple[float, float] = (0.3, 0.35)
    y: tuple[float, float] = (-0.1, 0.1)
    z: tuple[float, float] = (0.02, 0.05)
    yaw: tuple[float, float] = (-math.pi, math.pi)

  object_pose_range: ObjectPoseRangeCfg | None = field(
    default_factory=ObjectPoseRangeCfg
  )

  @dataclass
  class VizCfg:
    target_color: tuple[float, float, float, float] = (1.0, 0.5, 0.0, 0.3)

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> LiftingCommand:
    return LiftingCommand(self, env)


def _set_range_fields(target: object, values: dict[str, tuple[float, float]]) -> None:
  for key, value in values.items():
    if not hasattr(target, key):
      raise AttributeError(f"Field '{key}' does not exist on {type(target).__name__}.")
    setattr(target, key, value)
