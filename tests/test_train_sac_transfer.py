from __future__ import annotations

import json

from mjlab.scripts.train_sac import _resolve_pretrained_vecnormalize_path


def test_resolves_best_model_vecnormalize_from_eval_summary(tmp_path) -> None:
  """Best-model transfer must restore the VecNormalize stats from the same eval.

  SB3's ``best_model.zip`` is stored below ``best_model/`` while
  ``CheckpointCallback(save_vecnormalize=True)`` stores normalization snapshots
  in the run directory. Use ``eval_summary.json`` to pair the best model with
  the selected evaluation timestep instead of silently starting with fresh
  observation statistics.
  """

  run_dir = tmp_path / "run"
  best_dir = run_dir / "best_model"
  best_dir.mkdir(parents=True)
  best_model = best_dir / "best_model.zip"
  best_model.write_bytes(b"model")
  expected = run_dir / "sac_model_vecnormalize_512_steps.pkl"
  expected.write_bytes(b"vecnormalize")
  (run_dir / "sac_model_vecnormalize_1024_steps.pkl").write_bytes(b"later")
  (run_dir / "eval_summary.json").write_text(
    json.dumps(
      {
        "selected_eval": {"timestep": 512, "success_rate": 0.875},
        "num_timesteps": 1024,
      }
    )
  )

  assert _resolve_pretrained_vecnormalize_path(best_model) == expected


def test_resolves_checkpoint_vecnormalize_by_step_suffix(tmp_path) -> None:
  run_dir = tmp_path / "run"
  run_dir.mkdir()
  checkpoint = run_dir / "sac_model_1024_steps.zip"
  checkpoint.write_bytes(b"model")
  expected = run_dir / "sac_model_vecnormalize_1024_steps.pkl"
  expected.write_bytes(b"vecnormalize")

  assert _resolve_pretrained_vecnormalize_path(checkpoint) == expected
