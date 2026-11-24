"""Typed configuration. Loaded once, passed explicitly; no module reads YAML itself."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    raw: Path
    processed: Path
    ground_truth: Path
    mlflow_uri: str
    mlflow_artifacts: Path


@dataclass(frozen=True)
class Config:
    paths: Paths
    experiment_prefix: str
    n_weeks: int
    category_penetration: float
    revenue_tolerance: float
    price_outlier_ratio: tuple[float, float]
    max_promo_share: float
    oos_ratio: float
    oos_min_typical_units: float
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    def section(self, name: str) -> dict[str, Any]:
        """Module-level settings (diagnostics, demand, optimise, ...)."""
        return dict(self.raw.get(name, {}))

    def assumptions(self) -> dict[str, Any]:
        """Values that are judgement calls, not data. Logged with every run."""
        return {
            "category_penetration": self.category_penetration,
            "oos_ratio": self.oos_ratio,
            "oos_min_typical_units": self.oos_min_typical_units,
        }


def load_config(path: str | Path = REPO_ROOT / "conf" / "config.yaml") -> Config:
    cfg = yaml.safe_load(Path(path).read_text())

    def _p(key: str) -> Path:
        p = Path(cfg["paths"][key])
        return p if p.is_absolute() else REPO_ROOT / p

    return Config(
        paths=Paths(
            raw=_p("raw"),
            processed=_p("processed"),
            ground_truth=_p("ground_truth"),
            mlflow_uri=f"sqlite:///{_p('mlflow_db')}",
            mlflow_artifacts=_p("mlflow_artifacts"),
        ),
        experiment_prefix=cfg["mlflow"]["experiment_prefix"],
        n_weeks=int(cfg["calendar"]["n_weeks"]),
        category_penetration=float(cfg["market"]["category_penetration"]),
        revenue_tolerance=float(cfg["checks"]["revenue_tolerance"]),
        price_outlier_ratio=tuple(cfg["checks"]["price_outlier_ratio"]),
        max_promo_share=float(cfg["checks"]["max_promo_share"]),
        oos_ratio=float(cfg["stockout"]["ratio"]),
        oos_min_typical_units=float(cfg["stockout"]["min_typical_units"]),
        raw=cfg,
    )
