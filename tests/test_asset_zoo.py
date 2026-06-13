import mujoco
import pytest

from mjlab.asset_zoo.robots import (
  get_g1_robot_cfg,
  get_go1_robot_cfg,
  get_so101_robot_cfg,
)
from mjlab.entity import Entity


@pytest.mark.parametrize(
  "robot_name,robot_cfg_fn",
  [
    ("G1", get_g1_robot_cfg),
    ("GO1", get_go1_robot_cfg),
    ("SO101", get_so101_robot_cfg),
  ],
)
def test_robot_compiles_parametrized(robot_name: str, robot_cfg_fn) -> None:
  """Tests that all robots in the asset zoo compile without errors."""
  robot_cfg = robot_cfg_fn()
  assert isinstance(Entity(robot_cfg).compile(), mujoco.MjModel)


def test_so101_uses_mesh_visuals_and_collisions() -> None:
  """SO-101 should train and play with the same real mesh geometry."""
  model = Entity(get_so101_robot_cfg()).compile()
  mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
  box_type = int(mujoco.mjtGeom.mjGEOM_BOX)

  visual_ids = [
    geom_id
    for geom_id in range(model.ngeom)
    if int(model.geom_group[geom_id]) == 2
    and not int(model.geom_contype[geom_id])
    and not int(model.geom_conaffinity[geom_id])
  ]
  collision_ids = [
    geom_id
    for geom_id in range(model.ngeom)
    if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").endswith(
      "_collision"
    )
  ]
  collision_names = {
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    for geom_id in collision_ids
  }

  assert visual_ids
  assert collision_ids
  assert {"fixed_jaw_collision", "moving_jaw_collision"}.issubset(collision_names)
  assert all(int(model.geom_type[geom_id]) == mesh_type for geom_id in visual_ids)
  assert all(int(model.geom_dataid[geom_id]) >= 0 for geom_id in visual_ids)
  assert all(int(model.geom_type[geom_id]) == mesh_type for geom_id in collision_ids)
  assert all(int(model.geom_dataid[geom_id]) >= 0 for geom_id in collision_ids)

  pad_ids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    for name in ("fixed_jaw_pad", "moving_jaw_pad")
  ]
  assert all(geom_id >= 0 for geom_id in pad_ids)
  assert all(int(model.geom_type[geom_id]) == box_type for geom_id in pad_ids)
  assert all(int(model.geom_condim[geom_id]) == 6 for geom_id in pad_ids)
