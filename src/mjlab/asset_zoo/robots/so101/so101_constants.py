"""SO-101 follower constants and asset configuration."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

SO101_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "so101" / "xmls" / "so101.xml"
)
assert SO101_XML.exists()

SO101_JOINT_NAMES: tuple[str, ...] = (
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
)


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(SO101_XML))


HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.01),
  joint_pos={
    "shoulder_pan": 0.0,
    "shoulder_lift": -0.65,
    "elbow_flex": 1.15,
    "wrist_flex": -0.45,
    "wrist_roll": 0.0,
    "gripper": 1.20,
  },
  joint_vel={".*": 0.0},
)

ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=SO101_JOINT_NAMES,
      command_field="position",
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)

# Use the same real SO-101 mesh geometry for visual rendering and collisions so
# training, evaluation, and play mode see the same robot shape.
MESH_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision", "(fixed_jaw|moving_jaw)_pad"),
  condim={
    "(fixed_jaw|moving_jaw)(_collision|_pad)": 6,
    ".*_collision": 3,
  },
  friction={
    "fixed_jaw_collision": (1.0, 5.0e-3, 5.0e-4),
    "moving_jaw_collision": (1.0, 5.0e-3, 5.0e-4),
    "(fixed_jaw|moving_jaw)_pad": (1.2, 5.0e-3, 5.0e-4),
    ".*_collision": (0.8, 5.0e-3, 1.0e-4),
  },
  solref={
    "(fixed_jaw|moving_jaw)(_collision|_pad)": (0.008, 1.0),
  },
  priority={
    "(fixed_jaw|moving_jaw)(_collision|_pad)": 1,
    ".*_collision": 0,
  },
)

# Conservative position-target deltas around the default posture. Values are in
# radians per unit policy action because the SO-101 XML exposes position motors.
SO101_ACTION_SCALE: dict[str, float] = {
  "shoulder_pan": 0.08,
  "shoulder_lift": 0.08,
  "elbow_flex": 0.08,
  "wrist_flex": 0.08,
  "wrist_roll": 0.12,
  "gripper": 0.10,
}


def get_so101_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(MESH_COLLISION,),
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_so101_robot_cfg())
  viewer.launch(robot.spec.compile())
