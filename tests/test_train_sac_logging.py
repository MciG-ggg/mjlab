from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mjlab.scripts.train_sac import _set_sb3_logger, _write_eval_summary


class _ModelStub:
  def __init__(self) -> None:
    self.logger = None

  def set_logger(self, logger) -> None:
    self.logger = logger


def test_set_sb3_logger_writes_local_artifact_formats(tmp_path: Path) -> None:
  model = _ModelStub()

  _set_sb3_logger(model, tmp_path, wandb_enable=False)

  assert model.logger is not None
  try:
    format_names = {type(fmt).__name__ for fmt in model.logger.output_formats}
    assert "HumanOutputFormat" in format_names
    assert "CSVOutputFormat" in format_names
    assert "JSONOutputFormat" in format_names
    assert "TensorBoardOutputFormat" in format_names
    assert "WandbOutputFormat" not in format_names
  finally:
    model.logger.close()


def test_write_eval_summary_emits_curve_csv_and_png(tmp_path: Path) -> None:
  eval_dir = tmp_path / "eval"
  eval_dir.mkdir(parents=True)
  np.savez(
    eval_dir / "evaluations.npz",
    timesteps=np.array([50_000, 100_000], dtype=np.int64),
    results=np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64),
    successes=np.array([[True, False], [True, True]], dtype=bool),
  )
  final_model = tmp_path / "sac_model_final"

  summary = _write_eval_summary(
    log_dir=tmp_path,
    final_model_path=final_model,
    num_timesteps=100_000,
  )

  assert summary["selected_eval"]["timestep"] == 100_000
  assert summary["selected_eval"]["success_rate"] == 1.0
  assert summary["peak_success_eval"]["success_rate"] == 1.0
  assert (tmp_path / "eval_summary.json").is_file()
  assert (tmp_path / "eval_curve.csv").read_text(encoding="utf-8").splitlines() == [
    "timestep,mean_reward,success_rate",
    "50000,15.0,0.5",
    "100000,35.0,1.0",
  ]
  assert (tmp_path / "eval_curve.png").is_file()

  persisted = json.loads((tmp_path / "eval_summary.json").read_text())
  assert persisted["eval_curve_csv_path"] == str(tmp_path / "eval_curve.csv")
  assert persisted["eval_curve_png_path"] == str(tmp_path / "eval_curve.png")
