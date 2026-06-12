"""RL configuration for the SO-101 pick-cube task."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg


def so101_pick_cube_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = yam_lift_cube_ppo_runner_cfg()
  cfg.experiment_name = "so101_pick_cube"
  return cfg
