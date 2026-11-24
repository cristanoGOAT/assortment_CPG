"""Pipeline entry point. One sub-command per module.

    python -m assortment.pipeline m01                       # full panel
    python -m assortment.pipeline m01 --fit-until-week 17   # back-test fold A
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow

from . import m01_readiness as m01
from .config import Config, load_config
from .io import load_raw
from .tracking import log_frame, log_json, module_run

log = logging.getLogger("assortment")


def fold_tag(fit_until_week: int | None) -> str:
    return "full" if fit_until_week is None else f"fit{fit_until_week:02d}"


def processed_dir(cfg: Config, fit_until_week: int | None) -> Path:
    d = cfg.paths.processed / fold_tag(fit_until_week)
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_m01(cfg: Config, fit_until_week: int | None = None) -> dict:
    raw = load_raw(cfg.paths.raw)
    report = m01.validate(raw, cfg)
    with module_run(cfg, "m01_readiness", fold_tag(fit_until_week),
                    data_version=raw.data_version, fit_until_week=fit_until_week):
        log_frame(report.to_frame(), "validation_report")
        report.raise_if_errors()  # run is logged as FAILED with the report attached

        panel = m01.build_panel(raw, cfg, fit_until_week)
        events = m01.build_range_events(raw, panel, fit_until_week)
        summary = m01.summarise(panel, events, raw)

        out = processed_dir(cfg, fit_until_week)
        panel.to_parquet(out / "panel.parquet", index=False)
        events.to_parquet(out / "events.parquet", index=False)

        mlflow.log_metrics({
            "n_rows": summary["n_rows"],
            "zero_unit_share": summary["zero_unit_share"],
            "oos_suspect_share": summary["oos_suspect_share"],
            "promo_week_share": summary["promo_week_share"],
            "n_delist_events": int((events.event_type == "delist").sum()),
            "n_warnings": sum(1 for i in report.issues if i.severity == "warning" and i.n > 0),
        })
        log_json(summary, "readiness_summary")
        log_frame(events, "range_events")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("module", choices=["m01"])
    ap.add_argument("--fit-until-week", type=int, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_config(a.config) if a.config else load_config()
    if a.module == "m01":
        import json
        print(json.dumps(run_m01(cfg, a.fit_until_week), indent=2))


if __name__ == "__main__":
    main()
