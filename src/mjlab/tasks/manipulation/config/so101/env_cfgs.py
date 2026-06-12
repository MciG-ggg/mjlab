"""SO-101 manipulation environment configurations."""

from mjlab.asset_zoo.robots import SO101_ACTION_SCALE, get_so101_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.manipulation.config.yam.env_cfgs import get_cube_spec
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.tasks.manipulation.mdp import LiftingCommandCfg


def so101_pick_cube_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create a single-cube lifting task for the SO-101 follower."""
  cfg = make_lift_cube_env_cfg()

  cfg.scene.entities = {
    "robot": get_so101_robot_cfg(),
    "cube": EntityCfg(spec_fn=get_cube_spec),
  }

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = SO101_ACTION_SCALE

  cfg.observations["actor"].terms["ee_to_cube"].params["asset_cfg"].site_names = (
    "grasp_site",
  )
  cfg.rewards["lift"].params["asset_cfg"].site_names = ("grasp_site",)

  jaw_geoms = r"(fixed_jaw|moving_jaw)_collision"
  cfg.events["fingertip_friction_slide"].params["asset_cfg"].geom_names = jaw_geoms
  cfg.events["fingertip_friction_spin"].params["asset_cfg"].geom_names = jaw_geoms
  cfg.events["fingertip_friction_roll"].params["asset_cfg"].geom_names = jaw_geoms

  assert cfg.scene.sensors is not None
  for sensor in cfg.scene.sensors:
    if sensor.name == "ee_ground_collision":
      assert isinstance(sensor, ContactSensorCfg)
      sensor.primary.pattern = "gripper"

  lift_height = cfg.commands["lift_height"]
  assert isinstance(lift_height, LiftingCommandCfg)
  object_pose_range = lift_height.object_pose_range
  assert object_pose_range is not None
  object_pose_range.x = (0.12, 0.28)
  object_pose_range.y = (-0.16, 0.16)
  object_pose_range.z = (0.02, 0.05)

  cfg.viewer.body_name = "gripper"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    lift_height.resampling_time_range = (4.0, 4.0)

  return cfg
