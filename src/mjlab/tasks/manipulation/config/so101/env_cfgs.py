"""SO-101 manipulation environment configurations."""

import mujoco

from mjlab.asset_zoo.robots import get_so101_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import (
  DifferentialIKActionCfg,
  JointPositionActionCfg,
)
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.manipulation import mdp as manipulation_mdp
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.tasks.manipulation.mdp import LiftCurriculumStageCfg, LiftingCommandCfg

# 5 arm joints (excludes the gripper, which is controlled by a separate
# 1D ``JointPositionAction`` so the policy can command open/close
# independently of the IK position residual).
SO101_ARM_JOINT_NAMES: tuple[str, ...] = (
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
)
SO101_GRIPPER_CLOSED = -0.17453
SO101_GRIPPER_PINCH = 0.10
SO101_GRIPPER_OPEN = 1.74533
SO101_GRIPPER_OPEN_SCALE = SO101_GRIPPER_OPEN - SO101_GRIPPER_CLOSED
SO101_GRIPPER_GRASPED_THRESHOLD = 0.75
SO101_LIFT_SUCCESS_HOLD_STEPS = 150
SO101_STAGE1_RESET_GRIPPER_TARGET = 0.25
SO101_STAGE2_RESET_GRIPPER_TARGET = 0.25


def get_so101_cube_spec(
  cube_half_size: float = 0.015,
  mass: float = 0.03,
  rgba: tuple[float, float, float, float] = (0.8, 0.2, 0.2, 1.0),
) -> mujoco.MjSpec:
  """Return the SO-101 cube spec aligned with ggand0/pick-101.

  MuJoCo box ``size`` is a half-extent, so ``0.015`` is a 3 cm cube. Keep this
  local to SO-101 so YAM remains on its existing cube geometry.
  """
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="cube")
  body.add_freejoint(name="cube_joint")
  body.add_geom(
    name="cube_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(cube_half_size,) * 3,
    mass=mass,
    friction=(0.5, 0.05, 0.001),
    rgba=rgba,
  )
  return spec

SO101_STAGE1_LIFT_HOLD = LiftCurriculumStageCfg(
  stage_id=1,
  name="stage1_lift_hold",
  description=(
    "Already-grasped lift/hold bootstrap: cube starts between the SO-101 "
    "fingertip pads above the lift threshold and the policy learns to keep "
    "the closed grasp stable."
  ),
  reset_robot_joint_pos={},
  # Offline vectorized reset sweep found that a pick-101-style partially
  # closed reset grasp is stable, while teleporting the 3 cm cube into the XML
  # closed stop causes interpenetration impulses. Lock this reset grasp action
  # for stage 1 instead of forcing the fully closed joint limit.
  reset_gripper_target=SO101_STAGE1_RESET_GRIPPER_TARGET,
  reset_object_source="geom_midpoint",
  reset_anchor_entity_name="robot",
  reset_object_geom_names=("fixed_jaw_pad", "moving_jaw_pad"),
  reset_object_offset=(-0.01, 0.0, 0.012),
  reset_object_position_noise=(0.0, 0.0, 0.0),
  reset_object_yaw_range=(0.0, 0.0),
  object_pose_range={
    "x": (0.18, 0.22),
    "y": (-0.04, 0.04),
    "z": (0.02, 0.025),
    "yaw": (-0.15, 0.15),
  },
  target_position_range={
    "x": (0.34, 0.40),
    "y": (-0.06, 0.06),
    "z": (0.14, 0.20),
  },
  lift_success_height=0.08,
  lift_success_hold_steps=SO101_LIFT_SUCCESS_HOLD_STEPS,
  expect_reset_gripper_closed=True,
  expect_reset_two_jaw_contact=True,
  expect_reset_below_success_height=False,
)

SO101_STAGE2_HELD_TABLE = LiftCurriculumStageCfg(
  stage_id=2,
  name="stage2_held_table",
  description=(
    "Held-at-table lift: cube starts pinched by both fingertip pads at a "
    "lower/table-adjacent lift start below z=0.08, then must be raised and "
    "held with the same lift/hold success semantics."
  ),
  reset_robot_joint_pos={
    "shoulder_lift": -0.80,
    "elbow_flex": 1.40,
    "wrist_flex": 0.30,
    "wrist_roll": 0.0,
  },
  # Stage-2 is also a grasp bootstrap: lock the same stored reset grasp action
  # concept from pick-101, not the XML closed stop.
  reset_gripper_target=SO101_STAGE2_RESET_GRIPPER_TARGET,
  reset_object_source="geom_midpoint",
  reset_anchor_entity_name="robot",
  reset_object_geom_names=("fixed_jaw_pad", "moving_jaw_pad"),
  # Tuned against the runtime regression and pick-101's stage-2 contract: the
  # cube starts held in the gripper at table level (~3 cm), not merely just
  # below the 8 cm success gate.
  reset_object_offset=(-0.005, 0.0, 0.006),
  reset_object_position_noise=(0.0, 0.0, 0.0),
  reset_object_yaw_range=(0.0, 0.0),
  object_pose_range={
    "x": (0.18, 0.24),
    "y": (-0.06, 0.06),
    "z": (0.02, 0.035),
    "yaw": (-0.20, 0.20),
  },
  target_position_range={
    "x": (0.32, 0.42),
    "y": (-0.08, 0.08),
    "z": (0.14, 0.24),
  },
  lift_success_height=0.08,
  lift_success_hold_steps=SO101_LIFT_SUCCESS_HOLD_STEPS,
  expect_reset_gripper_closed=True,
  expect_reset_two_jaw_contact=True,
  expect_reset_below_success_height=True,
)

SO101_STAGE3_NEAR_CUBE = LiftCurriculumStageCfg(
  stage_id=3,
  name="stage3_near_cube",
  description=(
    "Near-cube open-gripper reset: SO-101 starts near/above the table cube in "
    "a ggando/pick-101 top-down grasp posture with the gripper open; the "
    "policy must close, grasp with both pads, then lift/hold to z>=0.08."
  ),
  reset_robot_joint_pos={
    "wrist_flex": 1.5708,
    "wrist_roll": 1.5708,
  },
  reset_gripper_target=SO101_GRIPPER_OPEN,
  # Use the fingertip TCP as the reset anchor and offset the table cube into
  # the asymmetric SO-101 top-down grasp corridor. This mirrors pick-101's
  # "target gripperframe, not the rear graspframe" lesson while keeping this
  # stage diagnosable as open-gripper -> close -> lift/hold.
  reset_object_source="site",
  reset_anchor_entity_name="robot",
  reset_object_geom_names=(),
  reset_object_site_name="gripperframe",
  reset_object_offset=(0.02, 0.0, -0.014),
  reset_object_position_noise=(0.02, 0.02, 0.0),
  reset_object_yaw_range=(0.0, 0.0),
  object_pose_range={
    # Top-down table cube under the open jaws. The y offset accounts for the
    # SO-101 asymmetric fixed/moving finger geometry described in pick-101.
    "x": (0.095, 0.105),
    "y": (-0.044, -0.036),
    "z": (0.019, 0.021),
    "yaw": (-0.10, 0.10),
  },
  target_position_range={
    "x": (0.30, 0.42),
    "y": (-0.08, 0.08),
    "z": (0.14, 0.24),
  },
  lift_success_height=0.08,
  lift_success_hold_steps=SO101_LIFT_SUCCESS_HOLD_STEPS,
  expect_reset_gripper_closed=False,
  expect_reset_two_jaw_contact=False,
  expect_reset_below_success_height=True,
)

SO101_LIFT_CURRICULUM_STAGES: tuple[LiftCurriculumStageCfg, ...] = (
  SO101_STAGE1_LIFT_HOLD,
  SO101_STAGE2_HELD_TABLE,
  SO101_STAGE3_NEAR_CUBE,
)


def _apply_so101_lift_stage_to_command(
  lift_height: LiftingCommandCfg,
  stage: LiftCurriculumStageCfg,
) -> None:
  lift_height.curriculum_stage_name = stage.name
  lift_height.curriculum_stages = SO101_LIFT_CURRICULUM_STAGES
  reset_joint_pos = dict(stage.reset_robot_joint_pos)
  if stage.reset_gripper_target is not None:
    reset_joint_pos["gripper"] = stage.reset_gripper_target
  lift_height.reset_anchor_joint_pos = reset_joint_pos
  lift_height.reset_object_source = stage.reset_object_source
  lift_height.reset_anchor_entity_name = stage.reset_anchor_entity_name
  lift_height.reset_object_geom_names = stage.reset_object_geom_names
  lift_height.reset_object_site_name = stage.reset_object_site_name
  lift_height.reset_object_offset = stage.reset_object_offset
  lift_height.reset_object_position_noise = stage.reset_object_position_noise
  lift_height.reset_object_yaw_range = stage.reset_object_yaw_range
  lift_height.lift_success_height = stage.lift_success_height
  lift_height.lift_success_hold_steps = stage.lift_success_hold_steps
  if stage.object_pose_range is not None:
    object_pose_range = lift_height.object_pose_range
    assert object_pose_range is not None
    for key, value in stage.object_pose_range.items():
      setattr(object_pose_range, key, value)
  if stage.target_position_range is not None:
    for key, value in stage.target_position_range.items():
      setattr(lift_height.target_position_range, key, value)


def so101_pick_cube_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create a single-cube lifting task for the SO-101 follower.

  Action space is task-space, mirroring the V11 pick-101 SAC recipe
  (ggando 2026-01-02): a 3D ``DifferentialIKAction`` on the
  ``gripperframe`` fingertip/TCP site for the 5 arm joints, plus a 1D
  ``JointPositionAction`` for the gripper, total action_dim 4.
  """
  cfg = make_lift_cube_env_cfg()

  cfg.scene.entities = {
    "robot": get_so101_robot_cfg(),
    "cube": EntityCfg(spec_fn=get_so101_cube_spec),
  }

  # --- Action space: 3D IK + 1D gripper ----------------------------------
  cfg.actions.pop("joint_pos", None)
  cfg.actions["ik_pos"] = DifferentialIKActionCfg(
    entity_name="robot",
    actuator_names=SO101_ARM_JOINT_NAMES,
    frame_type="site",
    frame_name="gripperframe",
    use_relative_mode=True,
    integrate_relative_targets=True,
    delta_pos_scale=0.02,  # 1.0 policy output unit == 2 cm of EE motion
    delta_ori_scale=0.0,  # position-only — orientation is task-irrelevant
    target_position_lower=(0.10, -0.30, 0.01),
    target_position_upper=(0.50, 0.30, 0.40),
    position_weight=1.0,
    orientation_weight=0.0,
    damping=0.05,
    max_dq=0.5,
    joint_limit_weight=1.0,
    # Position-only IK is under-constrained for the 5-DoF SO-101 arm. A light
    # home-posture term keeps the wrist from drifting while still allowing the
    # policy to move the fingertip midpoint to the cube.
    posture_weight=0.05,
  )
  cfg.actions["gripper"] = JointPositionActionCfg(
    entity_name="robot",
    actuator_names=("gripper",),
    # The arm joints use conservative residual scales, but the SO-101 gripper
    # is asymmetric and needs most of its XML control range. Stage-1 lift
    # resets start with the cube pinched, but the cube pries the moving finger
    # open unless the controller targets the closed stop. Map raw action 0 to
    # the XML closed limit and raw +1 to fully open, with raw negatives clipped
    # at closed. Without this recentering, SAC's near-zero initial policy
    # immediately opens the pre-grasp curriculum reset.
    scale={"gripper": SO101_GRIPPER_OPEN_SCALE},
    offset={"gripper": SO101_GRIPPER_CLOSED},
    clip={"gripper": (SO101_GRIPPER_CLOSED, SO101_GRIPPER_OPEN)},
    use_default_offset=False,
  )

  cfg.observations["actor"].terms["ee_to_cube"].params["asset_cfg"].site_names = (
    "gripperframe",
  )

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

  # --- V11 reward (ggand0/pick-101 state-based SAC) + SO-101 hold stabilizer
  # Replace the base lift-cube reward set with the reference V11 chain:
  #   reach = 1 - tanh(10 * ||gripperframe - cube||)
  #   + push-down penalty + drop penalty
  #   + grasp bonus + continuous lift while grasped
  #   + binary lift + target-height bonus
  #   + conditional action-rate penalty + success bonus.
  #
  # The physical SO-101 fork showed a late-SAC failure mode where a policy that
  # initially lifted high and held the cube degraded into low/loose holds after
  # continued off-policy updates. Add one dense, success-aligned stabilizer:
  # ``hold_bonus`` grows with the same consecutive hold counter used by the
  # success condition, so dropping the cube or dipping below z>=0.08 resets the
  # bonus immediately instead of letting the agent collect low-height reward.
  cfg.rewards = {
    "reach": RewardTermCfg(
      func=manipulation_mdp.pick101_reach_reward,
      weight=1.0,
      params={
        "object_name": "cube",
        "asset_cfg": SceneEntityCfg("robot", site_names=("gripperframe",)),
        "scale": 10.0,
      },
    ),
    "push_down": RewardTermCfg(
      func=manipulation_mdp.pick101_push_down_penalty,
      weight=-1.0,
      params={"object_name": "cube", "min_height": 0.01, "scale": 50.0},
    ),
    "drop": RewardTermCfg(
      func=manipulation_mdp.grasp_drop_penalty,
      weight=-2.0,  # V11 drop_penalty when a previously stable grasp is lost
      params={"command_name": "lift_height"},
    ),
    "grasp": RewardTermCfg(
      func=manipulation_mdp.gripper_object_contact_reward,
      weight=0.25,  # V11 grasp_bonus; small so lift dominates
      params={
        "sensor_name": "gripper_cube_contact",
        "require_both_jaws": True,
        "force_threshold": 1.0e-4,
        "closed_entity_name": "robot",
        "closed_joint_name": "gripper",
        "closed_threshold": SO101_GRIPPER_GRASPED_THRESHOLD,
      },
    ),
    "lift_while_grasped": RewardTermCfg(
      func=manipulation_mdp.pick101_grasped_lift_progress_reward,
      weight=2.0,  # V11 continuous_lift = lift_progress * 2.0
      params={
        "command_name": "lift_height",
        "sensor_name": "gripper_cube_contact",
        "object_name": "cube",
        "min_height": 0.015,
        "force_threshold": 1.0e-4,
        "closed_entity_name": "robot",
        "closed_joint_name": "gripper",
        "closed_threshold": SO101_GRIPPER_GRASPED_THRESHOLD,
      },
    ),
    "binary_lift": RewardTermCfg(
      func=manipulation_mdp.object_height_above_bonus,
      weight=1.0,  # V11 binary_lift bonus at tabletop clearance
      params={"object_name": "cube", "threshold": 0.02},
    ),
    "target_height": RewardTermCfg(
      func=manipulation_mdp.object_height_above_bonus,
      weight=1.0,  # V11 target bonus = +1.0
      params={"object_name": "cube", "threshold": 0.08},
    ),
    "action_rate_cond": RewardTermCfg(
      func=manipulation_mdp.conditional_action_rate_l2,
      weight=1.0,
      params={
        "object_name": "cube",
        "min_height": 0.08,
        "coefficient": 0.01,
      },
    ),
    "hold_bonus": RewardTermCfg(
      func=manipulation_mdp.held_at_target_bonus,
      weight=1.0,
      params={
        "command_name": "lift_height",
        "object_name": "cube",
        "target_height": 0.08,
        "hold_steps": SO101_LIFT_SUCCESS_HOLD_STEPS,
        "per_step_bonus": 0.02,
      },
    ),
    "success_bonus": RewardTermCfg(
      func=manipulation_mdp.command_success_bonus,
      weight=10.0,
      params={"command_name": "lift_height"},
    ),
  }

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
  # Stage 1 follows ggando/pick-101 lift semantics: success is a stable
  # two-jaw grasp held at or above 8 cm, not placing the cube inside the
  # sampled 3D target sphere. The sampled target remains available for
  # diagnostics and later place-stage curriculum work.
  lift_height.success_mode = "lift_hold"
  lift_height.lift_success_height = 0.08
  lift_height.lift_success_hold_steps = SO101_LIFT_SUCCESS_HOLD_STEPS
  lift_height.success_contact_sensor_name = "gripper_cube_contact"
  lift_height.success_requires_both_jaws = True
  lift_height.success_force_threshold = 1.0e-4
  lift_height.success_gripper_entity_name = "robot"
  lift_height.success_gripper_joint_name = "gripper"
  lift_height.success_gripper_closed_threshold = SO101_GRIPPER_GRASPED_THRESHOLD
  # Stage-1 reset mirrors ggando/pick-101 curriculum_stage=1. Stage 2 and
  # Stage 3 are explicit typed reset contracts in
  # SO101_LIFT_CURRICULUM_STAGES, selectable by
  # --env.commands.lift-height.curriculum-stage-name.
  _apply_so101_lift_stage_to_command(lift_height, SO101_STAGE1_LIFT_HOLD)

  # The base lift-cube cfg also carries reward-weight curricula for reward
  # terms that the strict pick-101 V11 chain intentionally removes (for
  # example joint_vel_hinge). Replace, don't merge, so training env
  # construction never references inactive reward terms.
  cfg.curriculum = {}
  cfg.curriculum["task_difficulty"] = CurriculumTermCfg(
    func=manipulation_mdp.command_curriculum,
    params={
      "command_name": "lift_height",
      # SAC counts total transitions as vector_steps * num_envs. Use the same
      # aggregate-timestep unit here so 200k/600k means SB3 timesteps, not
      # 200k/600k full 4096-env vector steps.
      "step_unit": "aggregate_env_steps",
      "stages": [
        {
          "step": 0,
          "curriculum_stage_name": SO101_STAGE1_LIFT_HOLD.name,
          "difficulty": "dynamic",
          "resampling_time_range": (10.0, 10.0),
        },
        {
          "step": 200_000,
          "curriculum_stage_name": SO101_STAGE2_HELD_TABLE.name,
          "difficulty": "dynamic",
          "resampling_time_range": (8.0, 10.0),
        },
        {
          "step": 600_000,
          "curriculum_stage_name": SO101_STAGE3_NEAR_CUBE.name,
          "difficulty": "dynamic",
          "resampling_time_range": (8.0, 12.0),
        },
      ],
    },
  )

  # Keep qualitative eval/play videos focused on the small SO-101 workspace.
  # The base lift-cube viewer is tuned for larger arms; from that distance the
  # SO-101 robot appears too small in offscreen recordings.
  cfg.viewer.body_name = "gripper"
  cfg.viewer.distance = 0.7
  cfg.viewer.elevation = -25.0
  cfg.viewer.azimuth = 135.0
  cfg.viewer.max_extra_envs = 0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    lift_height.resampling_time_range = (4.0, 4.0)

  return cfg
