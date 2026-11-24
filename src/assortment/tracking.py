"""Thin MLflow wrapper so every module logs the same lineage fields.

Lineage logged on every run:
  data_version     content hash of the raw files
  fit_until_week   information cut-off (None = full panel)
  assumptions.*    judgement calls from config (market size, OOS rule, ...)
  git_sha          code version, when run inside a git repo
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import mlflow
import pandas as pd

from .config import Config


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


@contextmanager
def module_run(cfg: Config, module: str, run_name: str, *, data_version: str,
               fit_until_week: int | None, extra_params: dict[str, Any] | None = None,
               nested: bool = False) -> Iterator[mlflow.ActiveRun]:
    mlflow.set_tracking_uri(cfg.paths.mlflow_uri)
    name = f"{cfg.experiment_prefix}/{module}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(cfg.paths.mlflow_artifacts / module).as_uri())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags({"module": module, "git_sha": _git_sha()})
        mlflow.log_params({
            "data_version": data_version,
            "fit_until_week": "full" if fit_until_week is None else fit_until_week,
            **{f"assumptions.{k}": v for k, v in cfg.assumptions().items()},
            **(extra_params or {}),
        })
        yield run


def log_frame(df: pd.DataFrame, name: str) -> None:
    """Log a DataFrame as a CSV artifact (small tables only)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"{name}.csv"
        df.to_csv(p, index=False)
        mlflow.log_artifact(str(p))


def log_json(obj: Any, name: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"{name}.json"
        p.write_text(json.dumps(obj, indent=2, default=str))
        mlflow.log_artifact(str(p))
