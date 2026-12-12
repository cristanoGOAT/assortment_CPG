"""Data contracts and loading.

Every table has a declared schema (columns, dtypes, primary key). Loading
fails fast on a contract breach, so a renamed column in a new data drop
stops the pipeline here rather than surfacing as a strange coefficient in
module 04.

Ground truth is deliberately NOT loadable from this module.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class TableSchema:
    file: str
    dtypes: dict[str, str]
    key: tuple[str, ...]


SCHEMAS: dict[str, TableSchema] = {
    "product": TableSchema(
        "dim_product.csv",
        {"sku_id": "string", "category": "category", "segment": "category", "brand": "category",
         "pack_size": "category", "grams": "int64", "facing_width_in": "float64",
         "base_price": "float64", "unit_cost": "float64", "launch_week": "int64",
         "is_private_label": "int8"},
        ("sku_id",),
    ),
    "store": TableSchema(
        "dim_store.csv",
        {"store_id": "string", "format": "category", "region": "category",
         "category_shelf_ft": "int64", "shelves_per_bay": "int64",
         "price_index": "float64", "affluence_index": "float64", "capacity_in": "float64"},
        ("store_id",),
    ),
    "planogram": TableSchema(
        "fact_planogram.csv",
        {"store_id": "string", "sku_id": "string", "week_from": "int64",
         "week_to": "int64", "facings": "int64"},
        ("store_id", "sku_id", "week_from"),
    ),
    "sales": TableSchema(
        "fact_sales_store_sku_week.csv",
        {"store_id": "string", "sku_id": "string", "week": "int64", "facings": "int64",
         "price": "float64", "promo_flag": "int8", "units": "int64", "revenue": "float64"},
        ("store_id", "sku_id", "week"),
    ),
    "store_week": TableSchema(
        "fact_store_week.csv",
        {"store_id": "string", "week": "int64", "footfall": "int64"},
        ("store_id", "week"),
    ),
}


class ContractError(ValueError):
    """Raised when a table breaks its schema contract."""


@dataclass
class RawTables:
    product: pd.DataFrame
    store: pd.DataFrame
    planogram: pd.DataFrame
    sales: pd.DataFrame
    store_week: pd.DataFrame
    data_version: str  # content hash of the raw files, logged for lineage


def _read(path: Path, schema: TableSchema) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(schema.dtypes) - set(df.columns)
    extra = set(df.columns) - set(schema.dtypes)
    if missing:
        raise ContractError(f"{schema.file}: missing columns {sorted(missing)}")
    if extra:
        raise ContractError(f"{schema.file}: unexpected columns {sorted(extra)}")
    try:
        df = df.astype(schema.dtypes)
    except (ValueError, TypeError) as e:
        raise ContractError(f"{schema.file}: dtype cast failed: {e}") from e
    if df.duplicated(list(schema.key)).any():
        n = int(df.duplicated(list(schema.key)).sum())
        raise ContractError(f"{schema.file}: {n} duplicate keys on {schema.key}")
    return df[list(schema.dtypes)]


def data_version(raw_dir: Path) -> str:
    h = hashlib.sha256()
    for s in sorted(SCHEMAS.values(), key=lambda s: s.file):
        h.update((raw_dir / s.file).read_bytes())
    return h.hexdigest()[:12]


def load_raw(raw_dir: Path) -> RawTables:
    tables = {name: _read(raw_dir / s.file, s) for name, s in SCHEMAS.items()}
    return RawTables(**tables, data_version=data_version(raw_dir))
