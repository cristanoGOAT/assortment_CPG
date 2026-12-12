"""Pipeline entry point. One sub-command per module, or `all`.

    python -m assortment.pipeline all                      # 01 -> 08 on the full panel
    python -m assortment.pipeline m01 --fit-until-week 17  # one module, one fold
    python -m assortment.pipeline m07 --no-truth           # skip synthetic-only checks

Every module reads its inputs from data/processed/<fold>/ and writes its
outputs there, so modules can be re-run independently. Every run is an
MLflow run carrying data version, cut-off, assumptions and git sha.
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from . import m01_readiness as m01
from . import m02_diagnostics as m02
from . import m03_substitutes as m03
from . import m04_elasticity as m04
from . import m05_demand as m05
from . import m06_incremental as m06
from . import m07_optimise as m07
from . import m08_backtest as m08
from . import nested_logit as nl
from .config import Config, load_config
from .io import load_raw
from .tracking import log_frame, log_json, module_run

log = logging.getLogger("assortment")
MODULES = ["m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08"]


def fold_tag(fit_until_week: int | None) -> str:
    return "full" if fit_until_week is None else f"fit{fit_until_week:02d}"


def processed_dir(cfg: Config, fit_until_week: int | None) -> Path:
    d = cfg.paths.processed / fold_tag(fit_until_week)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _truth(cfg, raw, use_truth: bool):
    if not use_truth:
        return None
    from .validation import true_model
    return true_model(cfg, raw.product, raw.store)


# --------------------------------------------------------------------------
def run_m01(cfg: Config, w: int | None = None, **_) -> dict:
    raw = load_raw(cfg.paths.raw)
    report = m01.validate(raw, cfg)
    with module_run(cfg, "m01_readiness", fold_tag(w), data_version=raw.data_version, fit_until_week=w):
        log_frame(report.to_frame(), "validation_report")
        report.raise_if_errors()  # run is logged as FAILED with the report attached
        panel = m01.build_panel(raw, cfg, w)
        events = m01.build_range_events(raw, panel, w)
        summary = m01.summarise(panel, events, raw)
        out = processed_dir(cfg, w)
        panel.to_parquet(out / "panel.parquet", index=False)
        events.to_parquet(out / "events.parquet", index=False)
        mlflow.log_metrics({
            "n_rows": summary["n_rows"], "zero_unit_share": summary["zero_unit_share"],
            "oos_suspect_share": summary["oos_suspect_share"],
            "promo_week_share": summary["promo_week_share"],
            "n_delist_events": int((events.event_type == "delist").sum()),
            "n_warnings": sum(1 for i in report.issues if i.severity == "warning" and i.n > 0)})
        log_json(summary, "readiness_summary")
        log_frame(events, "range_events")
    return summary


def _load(cfg, w):
    d = processed_dir(cfg, w)
    return load_raw(cfg.paths.raw), pd.read_parquet(d / "panel.parquet"), pd.read_parquet(d / "events.parquet"), d


def run_m02(cfg: Config, w: int | None = None, **_) -> dict:
    raw, panel, _, out = _load(cfg, w)
    with module_run(cfg, "m02_diagnostics", fold_tag(w), data_version=raw.data_version, fit_until_week=w,
                    extra_params=cfg.section("diagnostics")):
        r = m02.run(panel, cfg)
        for k, df in r.items():
            df.to_parquet(out / f"m02_{k}.parquet", index=False)
            log_frame(df, f"m02_{k}")
        ch = r["chain"]
        mlflow.log_metrics({"n_shortlist": len(r["shortlist"]),
                            "n_shortlist_unique": int(r["shortlist"].reason.str.contains("UNIQUE").sum()),
                            "pareto_tail_skus": int(ch.pareto_tail.sum()),
                            "max_rank_shift": int(ch.rank_shift.abs().max())})
    return {"shortlist": len(r["shortlist"])}


def run_m03(cfg: Config, w: int | None = None, **_) -> dict:
    raw, panel, events, out = _load(cfg, w)
    with module_run(cfg, "m03_substitutes", fold_tag(w), data_version=raw.data_version, fit_until_week=w):
        r = m03.run(panel, events, raw.product, cfg)
        r["tests"].to_parquet(out / "m03_tests.parquet", index=False)
        r["nest_map"].to_parquet(out / "nest_map.parquet", index=False)
        log_frame(r["tests"], "grouping_tests")
        mlflow.set_tag("chosen_grouping", r["chosen"])
        for t in r["tests"].itertuples():
            mlflow.log_metric(f"t_diff_del_{t.grouping}", t.t_diff_del)
    return {"chosen": r["chosen"], "tests": r["tests"].round(3).to_dict("records")}


def run_m04(cfg: Config, w: int | None = None, use_truth: bool = True, **_) -> dict:
    raw, panel, _, out = _load(cfg, w)
    with module_run(cfg, "m04_elasticity", fold_tag(w), data_version=raw.data_version,
                    fit_until_week=w) as parent:
        r = m04.run(panel, cfg)
        table = r["table"]
        if use_truth:
            from .validation import true_elasticity_estimands
            est = true_elasticity_estimands(cfg, nl.panel_probs(_truth(cfg, raw, True), panel))
            table = m04.add_truth(table, est)
        table.to_parquet(out / "m04_ladder.parquet", index=False)
        log_frame(table, "spec_ladder")
        log_json(r["diagnostics"], "diagnostics")
        for spec in table.spec.unique():  # one nested run per spec: compare in the MLflow UI
            with mlflow.start_run(run_name=spec, nested=True):
                mlflow.log_params({"spec": spec, "estimator": m04.SPECS[spec][0],
                                   "formula": m04.SPECS[spec][1], "estimand": m04.SPECS[spec][2]})
                for t in table[table.spec == spec].itertuples():
                    name = t.term.replace(":", "_").replace("::", "_").replace("'", "")
                    mlflow.log_metric(f"coef_{name}", t.coef)
                    if np.isfinite(t.se):
                        mlflow.log_metric(f"se_{name}", t.se)
                    if use_truth and np.isfinite(getattr(t, "bias", np.nan)):
                        mlflow.log_metric(f"bias_{name}", t.bias)
    return {"table": table.round(3).to_dict("records"), **r["diagnostics"]}


def run_m05(cfg: Config, w: int | None = None, use_truth: bool = True, register: bool = True, **_) -> dict:
    raw, panel, _, out = _load(cfg, w)
    nm_path = out / "nest_map.parquet"
    nest_map = pd.read_parquet(nm_path) if nm_path.exists() else None
    with module_run(cfg, "m05_demand", fold_tag(w), data_version=raw.data_version, fit_until_week=w,
                    extra_params={"n_bootstrap": cfg.section("demand")["n_bootstrap"]}):
        r = m05.run(panel, raw.product, raw.store, cfg, nest_map)
        model_dir = out / "demand_model"
        r["model"].save(model_dir)
        r["mnl_model"].save(out / "mnl_model")
        r["draws"].to_parquet(out / "m05_draws.parquet", index=False)
        th = r["theta"]
        mlflow.log_params({"gamma_identified": r["identification"]["gamma_space"],
                           "instruments": ",".join(r["identification"]["instruments"])})
        metrics = {**{k: v for k, v in th.items()}, "lambda": 1 - th["sigma"],
                   **{f"boot_sd_{k}": float(v) for k, v in r["draws"].drop(columns="draw").std().items()},
                   **r["first_stage"],
                   "delta_imputed_share": float(r["model"].delta.imputed.mean()),
                   "implied_within_nest_price_elasticity": th["beta_price"] / (1 - th["sigma"])}
        if "sigma_cat" in th:
            metrics["lambda_cat"] = 1 - th["sigma"] - th["sigma_cat"]
        mlflow.log_metrics(metrics)
        res = {"theta": th, "first_stage": r["first_stage"]}
        if use_truth:
            from .validation import load_truth
            gt = load_truth(cfg)
            truth = {"beta_price": gt["b_price"], "gamma_space": gt["g_space"],
                     "beta_promo": gt["b_promo"], "sigma": 1 - gt["lambda_nest"]}
            if "lambda_cat" in gt and "sigma_cat" in th:
                truth["sigma_cat"] = gt["lambda_nest"] - gt["lambda_cat"]
            mlflow.log_metrics({f"bias_{k}": th[k] - truth[k] for k in truth if k in th})
            res["truth"] = truth
        mlflow.log_artifacts(str(model_dir), "demand_model")
        if register:
            info = mlflow.pyfunc.log_model(
                name="demand_model_pyfunc", python_model=m05.DemandModelPyfunc(),
                artifacts={"model_dir": str(model_dir)},
                registered_model_name=cfg.section("demand")["register_model_name"] if w is None else None)
            res["model_uri"] = info.model_uri
    return res


def _models_and_ctx(cfg, w, raw, panel, out, with_draws=False):
    model = nl.NestedLogitModel.load(out / "demand_model")
    ctx = nl.build_context(model, raw.product, raw.store, panel)
    draws = []
    if with_draws:
        dr = pd.read_parquet(out / "m05_draws.parquet")
        nest_map = pd.read_parquet(out / "nest_map.parquet") if (out / "nest_map.parquet").exists() else None
        d = m05.prepare(panel, nest_map)
        nest_of = pd.Series(model.nests, index=model.skus)
        draws = [m05.model_from_draw(model, d, row, raw.product, raw.store.store_id.tolist(), nest_of)
                 for row in dr.to_dict("records")]
    return model, ctx, draws


def run_m06(cfg: Config, w: int | None = None, use_truth: bool = True, **_) -> dict:
    raw, panel, _, out = _load(cfg, w)
    model, ctx, _ = _models_and_ctx(cfg, w, raw, panel, out)
    chain = pd.read_parquet(out / "m02_chain.parquet") if (out / "m02_chain.parquet").exists() else None
    with module_run(cfg, "m06_incremental", fold_tag(w), data_version=raw.data_version, fit_until_week=w,
                    extra_params=cfg.section("incremental")):
        r = m06.run(model, ctx, panel, cfg, chain)
        for k, df in r.items():
            df.to_parquet(out / f"m06_{k}.parquet", index=False)
        log_frame(r["scorecard"], "true_sku_value_scorecard")
        log_frame(r["incremental"], "incremental_by_store")
        inc = r["incremental"]
        met = {"mean_walk_rate": float(inc.walk_rate.mean()),
               "mean_within_nest_recapture": float(inc.within_nest_recapture.mean()),
               **{f"share_{c}": float((inc.sku_class == c).mean()) for c in
                  ["essential", "substitutable", "low_incremental"]}}
        if "cross_nest_recapture" in inc.columns:
            met["mean_cross_nest_recapture"] = float(inc.cross_nest_recapture.mean())
        if "cross_category_recapture" in inc.columns:
            met["mean_cross_category_recapture"] = float(inc.cross_category_recapture.mean())
        if chain is not None:
            sc = r["scorecard"].dropna(subset=["rank_raw_gm"])
            met["rank_corr_raw_vs_true_value"] = float(sc[["rank_raw_gm", "rank_true_value"]].corr("spearman").iloc[0, 1])
        if use_truth:
            rt = m06.run(_truth(cfg, raw, True), ctx, panel, cfg)["incremental"]
            x = inc.merge(rt, on=["store_id", "sku_id"], suffixes=("", "_true"))
            met.update({"corr_walk_rate_vs_truth": float(np.corrcoef(x.walk_rate, x.walk_rate_true)[0, 1]),
                        "class_agreement_vs_truth": float((x.sku_class == x.sku_class_true).mean())})
        mlflow.log_metrics(met)
    return met


def run_m07(cfg: Config, w: int | None = None, use_truth: bool = True, **_) -> dict:
    raw, panel, events, out = _load(cfg, w)
    model, ctx, draws = _models_and_ctx(cfg, w, raw, panel, out, with_draws=True)
    formats = raw.store.set_index("store_id").loc[model.stores].format.astype(str).to_numpy()
    with module_run(cfg, "m07_optimise", fold_tag(w), data_version=raw.data_version, fit_until_week=w,
                    extra_params={k: str(v) for k, v in cfg.section("optimise").items()}):
        r = m07.run(model, ctx, panel, events, cfg, formats, draws, _truth(cfg, raw, use_truth))
        for k in ["sweep", "summary", "plans", "stability", "frontier"]:
            r[k].to_parquet(out / f"m07_{k}.parquet", index=False)
            log_frame(r[k], f"m07_{k}")
        for s in r["summary"].itertuples():  # one child run per cluster scenario
            with mlflow.start_run(run_name=s.cluster, nested=True):
                mlflow.log_params({"cluster": s.cluster, "stores": s.stores, "shelf_in": s.shelf_in})
                mlflow.log_metrics({k: float(v) for k, v in s._asdict().items()
                                    if isinstance(v, (int, float, np.floating)) and np.isfinite(v)})
        sm = r["summary"]
        mlflow.log_metrics({"gm_current": float(sm.gm_current.sum()),
                            "gm_opt_predicted": float(sm.gm_opt_predicted.sum()),
                            "uplift_pred_share": float(sm.uplift_pred.sum() / sm.gm_current.sum())})
        if use_truth:
            mlflow.log_metrics({"regret_gm_wk": float(sm.regret_gm_wk.sum()),
                                "true_uplift_share": float((sm.true_gm_of_est_plan.sum() - sm.true_gm_current.sum())
                                                           / sm.true_gm_current.sum())})
    return {"summary": sm.drop(columns="stores").round(2).to_dict("records"),
            "chosen_clustering": r["sweep"].loc[r["sweep"].chosen, "candidate"].iloc[0]}


def run_m08(cfg: Config, w: int | None = None, use_truth: bool = True, **_) -> dict:
    raw = load_raw(cfg.paths.raw)
    panel_full = m01.build_panel(raw, cfg)  # outcomes; each fold truncates internally
    out = processed_dir(cfg, None)
    with module_run(cfg, "m08_backtest", "rolling_origin", data_version=raw.data_version, fit_until_week=None,
                    extra_params={"folds": str(cfg.section("backtest")["folds"])}):
        r = m08.run(raw, panel_full, cfg, _truth(cfg, raw, use_truth))
        for k in ["groups", "metrics", "folds"]:
            r[k].to_parquet(out / f"m08_{k}.parquet", index=False)
            log_frame(r[k], f"m08_{k}")
        for t in r["metrics"].itertuples():
            mlflow.log_metric(f"bias_{t.method}_vs_{t.vs}", t.mean_bias)
            mlflow.log_metric(f"mae_{t.method}_vs_{t.vs}", t.mae)
        if r["min_detectable_bias"] is not None:
            mlflow.log_metric("did_min_detectable_bias", r["min_detectable_bias"])
        for f in r["folds"].itertuples():
            mlflow.log_metric(f"category_wape_fold{f.fold}", f.category_wape)
    return {"metrics": r["metrics"].round(3).to_dict("records"), "folds": r["folds"].round(3).to_dict("records"),
            "min_detectable_bias": r["min_detectable_bias"]}


RUNNERS = {"m01": run_m01, "m02": run_m02, "m03": run_m03, "m04": run_m04, "m05": run_m05,
           "m06": run_m06, "m07": run_m07, "m08": run_m08}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("module", choices=MODULES + ["all"])
    ap.add_argument("--fit-until-week", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-truth", action="store_true", help="skip synthetic ground-truth checks")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    warnings.filterwarnings("ignore")
    cfg = load_config(a.config) if a.config else load_config()
    mods = MODULES if a.module == "all" else [a.module]
    results = {}
    for m in mods:
        log.info("running %s", m)
        results[m] = RUNNERS[m](cfg, a.fit_until_week, use_truth=not a.no_truth)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
