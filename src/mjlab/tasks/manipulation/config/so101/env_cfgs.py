"""SO-101 manipulation environment configurations."""

from mjlab.asset_zoo.robots import SO101_ACTION_SCALE, get_so101_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.manipulation import mdp as manipulation_mdp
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

  jaw_geoms = r"(fixed_jaw|moving_jaw)(_collision|_pad)"
  cfg.events["fingertip_friction_slide"].params["asset_cfg"].geom_names = jaw_geoms
  cfg.events["fingertip_friction_spin"].params["asset_cfg"].geom_names = jaw_geoms
  cfg.events["fingertip_friction_roll"].params["asset_cfg"].geom_names = jaw_geoms

  gripper_cube_contact_cfg = ContactSensorCfg(
    name="gripper_cube_contact",
    primary=ContactMatch(mode="geom", pattern=jaw_geoms, entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="cube_geom", entity="cube"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (gripper_cube_contact_cfg,)

  cfg.rewards["lift"].weight = 1.5
  cfg.rewards["lift"].params["reaching_std"] = 0.18
  cfg.rewards["lift"].params["bringing_std"] = 0.25
  cfg.rewards["lift_precise"].weight = 2.0
  cfg.rewards["gripper_cube_contact"] = RewardTermCfg(
    func=manipulation_mdp.gripper_object_contact_reward,
    weight=1.5,
    params={
      "sensor_name": "gripper_cube_contact",
      "require_both_jaws": True,
      "force_threshold": 1.0e-4,
    },
  )
  cfg.rewards["lift_height"] = RewardTermCfg(
    func=manipulation_mdp.object_lift_height_reward,
    weight=4.0,
    params={
      "object_name": "cube",
      "min_height": 0.02,
      "target_height": 0.16,
    },
  )
  cfg.rewards["grasped_lift_height"] = RewardTermCfg(
    func=manipulation_mdp.grasped_lift_height_reward,
    weight=4.0,
    params={
      "sensor_name": "gripper_cube_contact",
      "object_name": "cube",
      "min_height": 0.02,
      "target_height": 0.16,
      "force_threshold": 1.0e-4,
    },
  )
  cfg.rewards["push_down_penalty"] = RewardTermCfg(
    func=manipulation_mdp.object_below_height_penalty,
    weight=-2.0,
    params={"object_name": "cube", "min_height": 0.018, "margin": 0.02},
  )
  cfg.rewards["action_rate_l2"].weight = -0.002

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
  object_pose_range.yaw = (-0.35, 0.35)
  lift_height.difficulty = "dynamic"
  lift_height.resampling_time_range = (10.0, 10.0)
  lift_height.target_position_range.x = (0.34, 0.40)
  lift_height.target_position_range.y = (-0.06, 0.06)
  lift_height.target_position_range.z = (0.14, 0.20)

  cfg.curriculum["task_difficulty"] = CurriculumTermCfg(
    func=manipulation_mdp.command_curriculum,
    params={
      "command_name": "lift_height",
      "stages": [
        {
          "step": 0,
          "difficulty": "dynamic",
          "resampling_time_range": (10.0, 10.0),
          "object_pose_range": {
            "x": (0.18, 0.22),
            "y": (-0.04, 0.04),
            "z": (0.02, 0.025),
            "yaw": (-0.15, 0.15),
          },
          "target_position_range": {
            "x": (0.34, 0.40),
            "y": (-0.06, 0.06),
            "z": (0.14, 0.20),
          },
        },
        {
          "step": 200_000,
          "difficulty": "dynamic",
          "resampling_time_range": (8.0, 10.0),
          "object_pose_range": {
            "x": (0.16, 0.25),
            "y": (-0.08, 0.08),
            "z": (0.02, 0.035),
            "yaw": (-0.35, 0.35),
          },
          "target_position_range": {
            "x": (0.32, 0.42),
            "y": (-0.08, 0.08),
            "z": (0.14, 0.24),
          },
        },
        {
          "step": 600_000,
          "difficulty": "dynamic",
          "resampling_time_range": (8.0, 12.0),
          "object_pose_range": {
            "x": (0.12, 0.28),
            "y": (-0.16, 0.16),
            "z": (0.02, 0.05),
            "yaw": (-3.14, 3.14),
          },
          "target_position_range": {
            "x": (0.28, 0.46),
            "y": (-0.16, 0.16),
            "z": (0.14, 0.30),
          },
        },
      ],
    },
  )

  cfg.viewer.body_name = "gripper"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    lift_height.resampling_time_range = (4.0, 4.0)

  return cfg
