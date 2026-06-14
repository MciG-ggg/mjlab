from __future__ import annotations

from typing import cast

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import Sb3MjlabVecEnvWrapper
from mjlab.tasks.manipulation.mdp.commands import LiftingCommand
from mjlab.tasks.registry import load_env_cfg


def _make_so101_lift_env() -> ManagerBasedRlEnv:
  cfg = load_env_cfg("Mjlab-PickCube-SO101", play=False)
  cfg.scene.num_envs = 1
  cfg.seed = 1000
  cfg.auto_reset = False
  cfg.curriculum = {}
  cfg.scale_rewards_by_dt = False
  cfg.episode_length_s = 100.0
  for group_cfg in cfg.observations.values():
    group_cfg.enable_corruption = False

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  return ManagerBasedRlEnv(cfg=cfg, device=device)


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
    for _ in range(10):
      wrapper.step_async(zero_action)
      _obs, _rewards, _dones, hold_infos = wrapper.step_wait()

    command = cast(LiftingCommand, env.command_manager.get_term("lift_height"))
    assert command.metrics["success_contact"][0].item() == 1.0
    assert command.metrics["hold_count"][0].item() >= 10.0
    assert command.metrics["episode_success"][0].item() == 1.0
    assert hold_infos[0]["is_success"] is True

    robot = env.scene["robot"]
    gripper_joint_id = robot.joint_names.index("gripper")
    assert robot.data.joint_pos[0, gripper_joint_id].item() <= 0.75
  finally:
    wrapper.close()
