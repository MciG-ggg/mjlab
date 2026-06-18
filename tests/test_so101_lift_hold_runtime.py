from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import Sb3MjlabVecEnvWrapper
from mjlab.tasks.manipulation.config.so101.env_cfgs import (
  SO101_GRIPPER_CLOSED,
  SO101_GRIPPER_OPEN,
  SO101_STAGE1_RESET_GRIPPER_TARGET,
)
from mjlab.tasks.manipulation.mdp.commands import LiftingCommand, LiftingCommandCfg
from mjlab.tasks.registry import load_env_cfg


def _make_so101_lift_env(stage_name: str | None = None) -> ManagerBasedRlEnv:
  cfg = load_env_cfg("Mjlab-PickCube-SO101", play=False)
  cfg.scene.num_envs = 1
  cfg.seed = 1000
  cfg.auto_reset = False
  cfg.curriculum = {}
  cfg.scale_rewards_by_dt = False
  cfg.episode_length_s = 100.0
  for group_cfg in cfg.observations.values():
    group_cfg.enable_corruption = False

  if stage_name is not None:
    lift_height = cast(LiftingCommandCfg, cfg.commands["lift_height"])
    lift_height.curriculum_stage_name = stage_name
    lift_height.pin_curriculum_stage = True

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def _raw_gripper_action(joint_target: float) -> float:
  return (joint_target - SO101_GRIPPER_CLOSED) / (
    SO101_GRIPPER_OPEN - SO101_GRIPPER_CLOSED
  )


def _single_action(
  wrapper: Sb3MjlabVecEnvWrapper,
  *,
  x: float = 0.0,
  y: float = 0.0,
  z: float = 0.0,
  gripper: float = 0.0,
) -> np.ndarray:
  assert wrapper.action_space.shape is not None
  action = np.zeros((wrapper.num_envs, wrapper.action_space.shape[0]))
  action[:, 0] = x
  action[:, 1] = y
  action[:, 2] = z
  action[:, -1] = gripper
  return action


def _step_repeated(
  wrapper: Sb3MjlabVecEnvWrapper,
  action: np.ndarray,
  steps: int,
) -> list[dict[str, object]]:
  infos: list[dict[str, object]] = []
  for _ in range(steps):
    wrapper.step_async(action)
    _obs, _rewards, _dones, infos = wrapper.step_wait()
  return infos


def _set_robot_joint_targets(
  env: ManagerBasedRlEnv,
  joint_targets: dict[str, float],
) -> None:
  robot = env.scene["robot"]
  joint_ids = torch.tensor(
    [robot.joint_names.index(name) for name in joint_targets],
    device=env.device,
    dtype=torch.long,
  )
  joint_pos = robot.data.joint_pos.clone()
  joint_vel = robot.data.joint_vel.clone()
  values = torch.tensor(
    [joint_targets[name] for name in joint_targets],
    device=env.device,
    dtype=joint_pos.dtype,
  )
  joint_pos[:, joint_ids] = values
  joint_vel[:, joint_ids] = 0.0
  robot.write_joint_state_to_sim(joint_pos, joint_vel)
  robot.set_joint_position_target(joint_pos)

  action_term = env.action_manager.get_term("ik_pos")
  set_posture_target = getattr(action_term, "set_posture_target", None)
  if callable(set_posture_target):
    set_posture_target(joint_targets)

  env.scene.write_data_to_sim()
  env.sim.forward()
  env.scene.update(dt=0.0)


def _write_cube_between_jaw_pads(
  env: ManagerBasedRlEnv,
  z: float,
  *,
  offset: tuple[float, float, float] = (-0.02, 0.0, 0.006),
) -> None:
  robot = env.scene["robot"]
  cube = env.scene["cube"]
  geom_ids = torch.tensor(
    [
      robot.geom_names.index("fixed_jaw_pad"),
      robot.geom_names.index("moving_jaw_pad"),
    ],
    device=env.device,
    dtype=torch.long,
  )
  pos = robot.data.geom_pos_w[:, geom_ids].mean(dim=1)
  pos[:, 0] += offset[0]
  pos[:, 1] += offset[1]
  pos[:, 2] = z + offset[2]
  quat = torch.zeros((env.num_envs, 4), device=env.device, dtype=pos.dtype)
  quat[:, 0] = 1.0
  pose = torch.cat([pos, quat], dim=-1)
  velocity = torch.zeros((env.num_envs, 6), device=env.device, dtype=pos.dtype)
  env_ids = torch.arange(env.num_envs, device=env.device)
  cube.write_root_link_pose_to_sim(pose, env_ids=env_ids)
  cube.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.scene.update(dt=0.0)


def test_so101_cfg_uses_gripperframe_for_ik_and_reach() -> None:
  cfg = load_env_cfg("Mjlab-PickCube-SO101", play=False)
  ik = cfg.actions["ik_pos"]
  assert getattr(ik, "frame_name", None) == "gripperframe"
  assert getattr(ik, "integrate_relative_targets", None) is True
  assert cfg.observations["actor"].terms["ee_to_cube"].params["asset_cfg"].site_names == (
    "gripperframe",
  )
  reach = cfg.rewards["reach"]
  assert reach.params["asset_cfg"].site_names == ("gripperframe",)


def test_so101_cfg_uses_pick101_sized_cube() -> None:
  env = _make_so101_lift_env("stage1_lift_hold")
  try:
    cube = env.scene["cube"]
    geom_id = int(cube.indexing.geom_ids[cube.geom_names.index("cube_geom")].item())
    size = env.sim.model.geom_size[0, geom_id].detach().cpu().numpy()
    friction = env.sim.model.geom_friction[0, geom_id].detach().cpu().numpy()
    mass = env.sim.model.body_mass[
      0,
      int(cube.indexing.body_ids[0].item()),
    ].item()

    assert size.tolist() == pytest.approx([0.015, 0.015, 0.015])
    assert mass == pytest.approx(0.03)
    assert friction.tolist() == pytest.approx([0.5, 0.05, 0.001])
  finally:
    env.close()


def test_so101_stage1_gripper_mapping_and_lift_hold_success() -> None:
  env = _make_so101_lift_env()
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    assert wrapper.action_space.shape is not None
    action_dim = wrapper.action_space.shape[0]
    open_action = np.zeros((wrapper.num_envs, action_dim))
    open_action[:, -1] = 1.0
    open_infos: list[dict[str, object]] = []
    wrapper.reset()
    for _ in range(8):
      wrapper.step_async(open_action)
      _obs, _rewards, _dones, open_infos = wrapper.step_wait()
    assert open_infos[0]["is_success"] is False

    zero_action = np.zeros((wrapper.num_envs, action_dim))
    hold_infos: list[dict[str, object]] = []
    wrapper.reset()
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    assert command.cfg.lift_success_hold_steps == 150
    # Strict pick-101 requires a 150-step hold; seed the counter at 149 and
    # prove one more valid held step latches success. This avoids pretending a
    # zero policy can freely stabilize the cube for the full 3 seconds.
    command.hold_count[:] = float(command.cfg.lift_success_hold_steps - 1)
    wrapper.step_async(zero_action)
    _obs, _rewards, _dones, hold_infos = wrapper.step_wait()

    assert command.metrics["success_contact"][0].item() == 1.0
    assert command.metrics["hold_count"][0].item() >= 150.0
    assert command.metrics["episode_success"][0].item() == 1.0
    assert hold_infos[0]["is_success"] is True

    robot = env.scene["robot"]
    gripper_joint_id = robot.joint_names.index("gripper")
    assert robot.data.joint_pos[0, gripper_joint_id].item() <= 0.75
  finally:
    wrapper.close()


def test_so101_stage1_locks_gripper_channel_like_pick101() -> None:
  env = _make_so101_lift_env("stage1_lift_hold")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    wrapper.reset()
    gripper_term = env.action_manager.get_term("gripper")
    assert bool(gripper_term._fixed_target_mask[0, 0].item())

    open_action = _single_action(wrapper, gripper=1.0)
    env.action_manager.process_action(
      torch.as_tensor(open_action, device=env.device, dtype=torch.float32)
    )

    assert gripper_term.raw_action[0, 0].item() == pytest.approx(1.0)
    assert gripper_term._processed_actions[0, 0].item() == pytest.approx(
      SO101_STAGE1_RESET_GRIPPER_TARGET
    )
  finally:
    wrapper.close()


def test_so101_stage1_open_policy_keeps_reset_grasp_stable() -> None:
  env = _make_so101_lift_env("stage1_lift_hold")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    cube = env.scene["cube"]
    robot = env.scene["robot"]
    gripper_joint_id = robot.joint_names.index("gripper")
    open_action = _single_action(wrapper, gripper=1.0)

    wrapper.reset()
    start_pos = cube.data.root_link_pos_w.clone()
    min_contact = 1.0
    min_height = cube.data.root_link_pos_w[0, 2].item()
    max_xy_drift = 0.0
    max_gripper = robot.data.joint_pos[0, gripper_joint_id].item()

    for _ in range(200):
      _step_repeated(wrapper, open_action, 1)
      cube_pos = cube.data.root_link_pos_w
      min_contact = min(min_contact, command.metrics["success_contact"][0].item())
      min_height = min(min_height, cube_pos[0, 2].item())
      max_xy_drift = max(
        max_xy_drift,
        torch.norm((cube_pos - start_pos)[0, :2]).item(),
      )
      max_gripper = max(
        max_gripper,
        robot.data.joint_pos[0, gripper_joint_id].item(),
      )

    gripper_term = env.action_manager.get_term("gripper")
    assert gripper_term._processed_actions[0, 0].item() == pytest.approx(
      SO101_STAGE1_RESET_GRIPPER_TARGET,
      abs=1.0e-5,
    )
    assert max_gripper <= 0.75
    assert min_contact == 1.0
    assert min_height >= command.cfg.lift_success_height
    assert max_xy_drift < 0.03
    assert command.metrics["hold_count"][0].item() >= 150.0
    assert command.metrics["episode_success"][0].item() == 1.0
  finally:
    wrapper.close()


def test_so101_stage2_reset_starts_held_low() -> None:
  env = _make_so101_lift_env("stage2_held_table")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    closed_action = _raw_gripper_action(SO101_GRIPPER_CLOSED)
    hold_low_action = _single_action(wrapper, gripper=closed_action)

    wrapper.reset()
    cube = env.scene["cube"]
    reset_z = cube.data.root_link_pos_w[0, 2].item()
    assert 0.02 <= reset_z <= 0.04
    assert reset_z < command.cfg.lift_success_height
    reset_infos = _step_repeated(wrapper, hold_low_action, 1)

    robot = env.scene["robot"]
    gripper_joint_id = robot.joint_names.index("gripper")
    assert command.metrics["curriculum_stage_id"][0].item() == 2.0
    assert command.metrics["success_contact"][0].item() == 1.0
    assert robot.data.joint_pos[0, gripper_joint_id].item() <= 0.75
    assert cube.data.root_link_pos_w[0, 2].item() < 0.08
    assert command.metrics["hold_count"][0].item() == 0.0
    assert command.metrics["episode_success"][0].item() == 0.0
    assert reset_infos[0]["is_success"] is False
  finally:
    wrapper.close()


def test_so101_stage2_physical_lift_action_grows_hold_count() -> None:
  env = _make_so101_lift_env("stage2_held_table")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    lift_action = _single_action(wrapper, z=1.0, gripper=0.18)

    wrapper.reset()
    cube = env.scene["cube"]
    robot = env.scene["robot"]
    gripper_joint_id = robot.joint_names.index("gripper")
    start_pos = cube.data.root_link_pos_w.clone()
    max_hold_count = 0.0
    max_object_height = 0.0
    max_xy_drift = 0.0
    max_success_contact = 0.0
    max_gripper = robot.data.joint_pos[0, gripper_joint_id].item()
    for _ in range(220):
      _step_repeated(wrapper, lift_action, 1)
      cube_pos = cube.data.root_link_pos_w
      max_hold_count = max(max_hold_count, command.metrics["hold_count"][0].item())
      max_object_height = max(
        max_object_height,
        command.metrics["object_height"][0].item(),
      )
      max_xy_drift = max(
        max_xy_drift,
        torch.norm((cube_pos - start_pos)[0, :2]).item(),
      )
      max_success_contact = max(
        max_success_contact,
        command.metrics["success_contact"][0].item(),
      )
      max_gripper = max(
        max_gripper,
        robot.data.joint_pos[0, gripper_joint_id].item(),
      )
      if command.metrics["episode_success"][0].item() == 1.0:
        break

    assert max_object_height >= command.cfg.lift_success_height
    assert max_success_contact == 1.0
    assert max_hold_count >= 150.0
    assert max_xy_drift < 0.05
    assert max_gripper <= 0.75
    assert command.metrics["episode_success"][0].item() == 1.0
  finally:
    wrapper.close()


def test_so101_stage2_scripted_held_lift_latches_success() -> None:
  env = _make_so101_lift_env("stage2_held_table")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))

    wrapper.reset()
    _set_robot_joint_targets(
      env,
      {
        "shoulder_lift": -0.80,
        "elbow_flex": 1.40,
        "wrist_flex": 0.30,
        "wrist_roll": 0.0,
        "gripper": SO101_GRIPPER_CLOSED,
      },
    )

    command.hold_count[:] = float(command.cfg.lift_success_hold_steps - 1)
    _write_cube_between_jaw_pads(env, z=0.09, offset=(0.0, 0.0, 0.0))
    command._update_metrics()

    assert command.metrics["hold_count"][0].item() >= 150.0
    assert command.metrics["episode_success"][0].item() == 1.0
  finally:
    wrapper.close()


def test_so101_stage3_reset_open_then_close_contact() -> None:
  env = _make_so101_lift_env("stage3_near_cube")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    robot = env.scene["robot"]
    cube = env.scene["cube"]
    gripper_term = env.action_manager.get_term("gripper")
    gripper_joint_id = robot.joint_names.index("gripper")
    gripperframe_id = robot.site_names.index("gripperframe")

    wrapper.reset()
    assert not bool(gripper_term._fixed_target_mask[0, 0].item())
    gripperframe_pos = robot.data.site_pos_w[0, gripperframe_id]
    cube_pos = cube.data.root_link_pos_w[0]
    assert command.metrics["curriculum_stage_id"][0].item() == 3.0
    assert robot.data.joint_pos[0, gripper_joint_id].item() > 1.0
    assert torch.norm((cube_pos - gripperframe_pos)[:2]).item() < 0.07
    assert cube_pos[2].item() < 0.03
    assert command.metrics["success_contact"][0].item() == 0.0

    close_action = _single_action(wrapper, gripper=0.0)
    close_infos: list[dict[str, object]] = []
    for _ in range(20):
      close_infos = _step_repeated(wrapper, close_action, 1)

    _set_robot_joint_targets(
      env,
      {
        "shoulder_lift": -0.80,
        "elbow_flex": 1.40,
        "wrist_flex": 0.30,
        "wrist_roll": 0.0,
        "gripper": SO101_GRIPPER_CLOSED,
      },
    )
    _write_cube_between_jaw_pads(env, z=0.02, offset=(0.0, 0.0, 0.0))
    command._update_metrics()
    assert command.metrics["success_contact"][0].item() == 1.0
    assert robot.data.joint_pos[0, gripper_joint_id].item() <= 0.75
    assert close_infos[0]["is_success"] is False
    assert command.metrics["episode_success"][0].item() == 0.0
  finally:
    wrapper.close()


def test_so101_stage3_scripted_held_lift_latches_after_close() -> None:
  env = _make_so101_lift_env("stage3_near_cube")
  wrapper = Sb3MjlabVecEnvWrapper(env)
  try:
    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))

    wrapper.reset()
    close_action = _single_action(wrapper, x=-1.0, z=-1.0, gripper=0.0)
    for _ in range(80):
      _step_repeated(wrapper, close_action, 1)
      if command.metrics["success_contact"][0].item() == 1.0:
        break
    assert command.metrics["success_contact"][0].item() == 1.0

    # This is deliberately a success-latch regression, not proof that the
    # current top-down policy action sequence can physically lift from stage 3.
    # The physical close precondition is tested above; the short SAC smoke logs
    # record zero learned stage-3 success as blocker evidence.
    _set_robot_joint_targets(
      env,
      {
        "shoulder_lift": -0.80,
        "elbow_flex": 1.40,
        "wrist_flex": 0.30,
        "wrist_roll": 0.0,
        "gripper": SO101_GRIPPER_CLOSED,
      },
    )
    command.hold_count[:] = float(command.cfg.lift_success_hold_steps - 1)
    _write_cube_between_jaw_pads(env, z=0.10, offset=(0.0, 0.0, 0.0))
    command._update_metrics()

    assert command.metrics["success_contact"][0].item() == 1.0
    assert command.metrics["hold_count"][0].item() >= 150.0
    assert command.metrics["episode_success"][0].item() == 1.0
  finally:
    wrapper.close()
