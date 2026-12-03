"""Build the Model 1 patient deterioration dataset from the project's parquet files.

Run from any directory with ``python models/model_1.py``. DuckDB performs the large
table work; only small summaries and categorical maps are loaded into pandas.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/final_data_set/final_dataset_full.parquet"
PREP_DIR = ROOT / "data/from_preprocessing"
OUT_DIR = ROOT / "data/model_input"
WORK_DIR = OUT_DIR / "_work"
MEMORY_LIMIT = "10GB"
THREADS = 2
RANDOM_STATE = 42
TEST_FRACTION = 0.20
TARGET_PARTS = ["y_hypo_6h", "y_pressor_6h", "y_vent_6h", "y_aki_6h"]
LABEL_PATHS = [ROOT / "data/final_data_set/labels_6h.parquet",
               ROOT / "data/final_data_set/labels_aki_6h.parquet"]
IDS = ["stay_id", "subject_id", "hour"]
RACE_NAMES = {"race", "ethnicity"}
UNKNOWN = "__UNKNOWN__"


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def timed(label: str, fn):
    start = time.perf_counter()
    value = fn()
    print(f"      elapsed: {time.perf_counter() - start:.1f}s")
    return value


def connect() -> duckdb.DuckDBPyConnection:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(WORK_DIR / 'tmp').as_posix()}'")
    return con


def describe(con, query: str) -> dict[str, str]:
    return {r[0]: r[1] for r in con.execute(f"DESCRIBE {query}").fetchall()}


def copy(con, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")


def prep_decisions(con):
    """Project the saved notebook decisions, build target, then split by patient."""
    schema = describe(con, f"SELECT * FROM read_parquet('{RAW_PATH.as_posix()}')")
    missing = [c for c in [*IDS, *TARGET_PARTS, "valid_6h"] if c not in schema]
    if missing:
        raise ValueError(f"Raw dataset is missing required columns: {missing}")

    # Validate the labels in the feature table against their saved label sources.
    # The main labels parquet contains hypo/pressor/vent; AKI is stored separately.
    for label_path, label_cols in zip(LABEL_PATHS, (TARGET_PARTS[:3], ["y_aki_6h"])):
        label_schema = describe(con, f"SELECT * FROM read_parquet('{label_path.as_posix()}')")
        needed = {"stay_id", "hour", *label_cols}
        if not needed.issubset(label_schema):
            raise ValueError(f"Label file {label_path.name} is missing {sorted(needed-set(label_schema))}")
        mismatch = con.execute(f"""
            SELECT COUNT(*) FROM read_parquet('{RAW_PATH.as_posix()}') r
            JOIN read_parquet('{label_path.as_posix()}') l USING (stay_id, hour)
            WHERE {' OR '.join(f'r.{q(c)} IS DISTINCT FROM l.{q(c)}' for c in label_cols)}
        """).fetchone()[0]
        if mismatch:
            raise ValueError(f"Raw labels differ from {label_path.name} on {mismatch:,} rows")

    todo = json.loads((PREP_DIR / "to_do.json").read_text())
    rename_map = json.loads((PREP_DIR / "rename_map.json").read_text())
    drops_df = pd.read_csv(PREP_DIR / "feature_selection_drops.csv")
    selected_drops = set(drops_df["column"].dropna().astype(str))
    todo_drops = {c for item in todo if item.get("action") == "drop these cols"
                  for c in item.get("columns", [])}
    # Notebook range columns are retained only in chart_range_metadata.parquet.
    range_drops = {c for c in schema if c.startswith("chart_") and
                   c.endswith(("_min", "_max", "_min_measured", "_max_measured"))}

    renamed = {c: rename_map.get(c, c) for c in schema}
    if len(set(renamed.values())) != len(renamed):
        raise ValueError("rename_map.json creates duplicate column names")
    # Feature selection drops were saved using the renamed feature names.
    excluded = todo_drops | range_drops
    target_or_id = set(IDS) | set(TARGET_PARTS) | {"valid_6h"}
    # Features are selected first; leakage is dropped immediately after target creation.
    feature_raw = [c for c in schema if c not in excluded and renamed[c] not in selected_drops
                   and c not in target_or_id]
    # Exclude timestamp and outcome/future fields before they can enter X.
    leak_pattern = lambda n: (n.startswith(("y_", "state_", "at_risk_")) or
                              any(w in n.lower() for w in
                                  ("outcome", "death", "mortality", "readmit", "discharge")) or
                              n.lower() in {"icu_los_hours", "patient_icu_count"})
    leakage = sorted({renamed[c] for c in schema if leak_pattern(renamed[c])})
    feature_raw = [c for c in feature_raw if not leak_pattern(renamed[c])]
    # IDs and timestamps remain available only through the traceability output.
    feature_raw = [c for c in feature_raw if schema[c] not in ("TIMESTAMP", "DATE")
                   and c.lower() != "id" and not c.lower().endswith("_id")]

    select_expr = [f"{q(c)} AS {q(renamed[c])}" if c != renamed[c] else q(c)
                   for c in feature_raw]
    select_expr += [q(c) for c in IDS]
    select_expr += [f"CAST(GREATEST({', '.join(q(c) for c in TARGET_PARTS)}) AS TINYINT) AS target",
                    "CAST(valid_6h AS TINYINT) AS valid_6h"]
    raw_view = f"read_parquet('{RAW_PATH.as_posix()}')"
    # Stable patient split uses a seeded numpy permutation of distinct subject IDs.
    # The compact identifier vector is the only raw-table-derived object collected.
    subject_ids = np.asarray([r[0] for r in con.execute(
        f"SELECT DISTINCT subject_id FROM {raw_view} ORDER BY subject_id").fetchall()])
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = subject_ids.copy()
    rng.shuffle(shuffled)
    n_test = max(1, int(round(len(shuffled) * TEST_FRACTION)))
    test_ids = pd.DataFrame({"subject_id": shuffled[:n_test]})
    con.register("_test_subjects", test_ids)
    con.execute(f"""CREATE OR REPLACE TEMP VIEW base AS
        SELECT {', '.join(select_expr)},
               CASE WHEN t.subject_id IS NULL THEN 'train' ELSE 'test' END AS split
        FROM {raw_view} r LEFT JOIN _test_subjects t USING (subject_id)
        WHERE valid_6h = 1""")
    # Assert disjointness and nonempty binary target in SQL.
    overlap = con.execute("SELECT COUNT(*) FROM (SELECT subject_id FROM base WHERE split='train' INTERSECT SELECT subject_id FROM base WHERE split='test')").fetchone()[0]
    assert overlap == 0, f"Subject split overlaps for {overlap} patients"
    rows, cols, rate = con.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE target=1), AVG(target) FROM base").fetchone()
    if not rows:
        raise ValueError("No rows remain after filtering valid_6h = 1")
    assert set(r[0] for r in con.execute("SELECT DISTINCT target FROM base").fetchall()) <= {0, 1}
    print(f"[1/9] Data loaded .................. OK  ({rows:,} x {len(schema)} raw columns)")
    print(f"[2/9] Preprocessing decisions applied  OK  ({len(todo_drops)} notebook drops; {len(selected_drops)} feature-selection drops; {len(rename_map)} renames)")
    current_state_cols = [c for c in schema if c.startswith("state_")]
    current_state_n = con.execute("SELECT COUNT(*) FROM " + raw_view + " WHERE valid_6h=1 AND (" + " OR ".join(
        f"COALESCE({q(c)}, 0)=1" for c in current_state_cols) + ")").fetchone()[0] if current_state_cols else 0
    print(f"[3/9] Target built (positive rate: {rate:.2%})  OK  ({rows:,} valid rows; OR of {TARGET_PARTS})")
    print(f"      Current bad-state rows retained: {current_state_n:,}; target counts only future y_*_6h events (eligibility is encoded by at_risk_*)")
    print(f"[4/9] Leakage columns removed ({len(leakage)})  OK")
    print("      Removed leakage columns:", leakage)
    print(f"[5/9] Subject-level split: no overlap  OK  ({len(test_ids):,} test subjects / {len(subject_ids):,})")
    return schema, feature_raw, renamed, leakage


def fit_clean(con, schema, feature_raw, renamed):
    """Fit notebook clipping and median fill using train rows, then clean both splits."""
    limits_doc = json.loads((PREP_DIR / "outlier_limits.json").read_text())
    limits = limits_doc["limits"]
    todo = json.loads((PREP_DIR / "to_do.json").read_text())
    ffill_old = {c for item in todo if item.get("action", "").startswith("forward fill")
                 for c in item.get("columns", [])}
    # feature_raw names have already been renamed in the view.
    features = [renamed[c] for c in feature_raw]
    types = describe(con, "SELECT * FROM base")
    cat_cols = [c for c in features if types[c] in ("VARCHAR", "BOOLEAN")]
    numeric = [c for c in features if types[c] in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "FLOAT", "DOUBLE", "UTINYINT", "UINTEGER")]
    temp_col = "chart_temperature_fahrenheit_mean"
    if temp_col in numeric:
        con.execute(f"CREATE OR REPLACE TEMP VIEW base_fixed AS SELECT * REPLACE (CASE WHEN {q(temp_col)} BETWEEN 25 AND 45 THEN {q(temp_col)} * 9.0/5.0 + 32.0 ELSE {q(temp_col)} END AS {q(temp_col)}) FROM base")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW base_fixed AS SELECT * FROM base")
    # Cast boolean-valued model features consistently; strings remain for encoding.
    limits_by_name = {renamed.get(c, c): v for c, v in limits.items()}
    invalid_expr = []
    for c in numeric:
        if c in limits_by_name:
            lo, hi, source = limits_by_name[c]
            allow_negative = c in ("lab_50802_mean", "lab_base_excess_mean")
            bad = f"{q(c)} >= 999999" + ("" if allow_negative else f" OR {q(c)} < 0")
            # Clinical metadata limits identify impossible observations; percentile
            # limits are refit below from the train split and then used for clipping.
            if source == "metadata":
                bad = f"({bad}) OR {q(c)} < {float(lo)} OR {q(c)} > {float(hi)}"
            expr = f"CASE WHEN {bad} THEN NULL ELSE {q(c)} END"
        else:
            allow_negative = c in ("lab_50802_mean", "lab_base_excess_mean")
            bad = f"{q(c)} >= 999999" + ("" if allow_negative else f" OR {q(c)} < 0")
            expr = f"CASE WHEN {bad} THEN NULL ELSE {q(c)} END"
        invalid_expr.append(f"{expr} AS {q(c)}")
    if invalid_expr:
        con.execute(f"CREATE OR REPLACE TEMP VIEW invalid_nulled AS SELECT * REPLACE ({', '.join(invalid_expr)}) FROM base_fixed")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW invalid_nulled AS SELECT * FROM base_fixed")

    # Refit percentile bounds using train only, after impossible values were nulled.
    percentile_cols = [c for c, value in limits_by_name.items()
                       if c in numeric and value[2] == "percentile"]
    fitted_limits = dict(limits_by_name)
    for start in range(0, len(percentile_cols), 24):
        batch = percentile_cols[start:start + 24]
        exprs = [e for c in batch for e in
                 (f"quantile_cont({q(c)}, 0.001) FILTER (WHERE split='train')",
                  f"quantile_cont({q(c)}, 0.999) FILTER (WHERE split='train')")]
        values = con.execute(f"SELECT {', '.join(exprs)} FROM invalid_nulled").fetchone()
        for i, c in enumerate(batch):
            lo, hi = values[2*i:2*i+2]
            saved_lo, saved_hi, _ = fitted_limits[c]
            fitted_limits[c] = (float(lo if lo is not None else saved_lo),
                                float(hi if hi is not None else saved_hi), "percentile")

    clip_exprs = []
    for c, (lo, hi, source) in fitted_limits.items():
        if c not in numeric or source != "percentile":
            continue
        clip_exprs.append(f"CASE WHEN {q(c)} < {float(lo)} THEN {float(lo)} WHEN {q(c)} > {float(hi)} THEN {float(hi)} ELSE {q(c)} END AS {q(c)}")
    if clip_exprs:
        con.execute(f"CREATE OR REPLACE TEMP VIEW clipped AS SELECT * REPLACE ({', '.join(clip_exprs)}) FROM invalid_nulled")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW clipped AS SELECT * FROM invalid_nulled")

    # Train-only medians; each query is bounded to 32 columns.
    medians: dict[str, float] = {}
    for start in range(0, len(numeric), 32):
        batch = numeric[start:start + 32]
        vals = con.execute("SELECT " + ",".join(f"median({q(c)}) FILTER (WHERE split='train')" for c in batch) + " FROM clipped").fetchone()
        medians.update({c: (0.0 if v is None or not math.isfinite(float(v)) else float(v)) for c, v in zip(batch, vals)})

    ff_names = {renamed.get(c, c) for c in ffill_old}
    # Keep temporal sorting within stay; train medians provide pre-first-observation fallback.
    replacement = []
    for c in numeric:
        val = q(c)
        if c in ff_names:
            fill = f"LAST_VALUE({val} IGNORE NULLS) OVER w"
            replacement.append(f"CAST(COALESCE({fill}, {medians[c]}) AS FLOAT) AS {val}")
        else:
            replacement.append(f"CAST(COALESCE({val}, {medians[c]}) AS FLOAT) AS {val}")
    # Treat missing categories as an explicit category in both stages.
    cat_fill = [f"COALESCE(CAST({q(c)} AS VARCHAR), '{UNKNOWN}') AS {q(c)}" for c in cat_cols]
    replacements = replacement + cat_fill
    query = f"SELECT * REPLACE ({', '.join(replacements)}) FROM clipped WINDOW w AS (PARTITION BY stay_id ORDER BY hour ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)" if replacements else "SELECT * FROM clipped"
    clean_path = OUT_DIR / "stage_clean.parquet"
    copy(con, query, clean_path)
    # Per split clean-stage feature and target artifacts.
    for split in ("train", "test"):
        # Keep source scan order here; sorting millions of wide rows adds a large
        # unnecessary external sort. Later paired X/y/ids exports use an explicit key.
        copy(con, f"SELECT * FROM read_parquet('{clean_path.as_posix()}') WHERE split='{split}'", OUT_DIR / f"stage_clean_{split}.parquet")
    missing = con.execute("SELECT COUNT(*) FROM read_parquet(?) WHERE " + " OR ".join(f"{q(c)} IS NULL OR NOT isfinite({q(c)})" for c in numeric), [clean_path.as_posix()]).fetchone()[0]
    assert missing == 0, f"Clean stage has {missing} numeric null/inf values after train-fit imputation"
    return features, numeric, cat_cols, medians, fitted_limits


def category_table_and_encode(con, features, numeric, cat_cols):
    """One output column per category; fit mappings on train only, race excluded."""
    encoding_rows = []
    encoders: dict[str, Any] = {"categorical": {}, "excluded_race_columns": []}
    for col in cat_cols:
        unique = con.execute(f"SELECT COUNT(DISTINCT {q(col)}) FROM read_parquet('{(OUT_DIR / 'stage_clean_train.parquet').as_posix()}')").fetchone()[0]
        dtype = "VARCHAR"
        if col.lower() in RACE_NAMES or "race" in col.lower() or "ethnicity" in col.lower():
            chosen, why = "excluded", "race/ethnicity flagged; excluded pending user approval"
            encoders["excluded_race_columns"].append(col)
            features.remove(col)
        elif unique == 2:
            chosen, why = "binary 0/1", "two observed train classes; one output column"
        elif unique <= 50:
            chosen, why = "frequency", "nominal low/medium cardinality; one output column, no target leakage"
        else:
            chosen, why = "smoothed target encoding", "high cardinality; train-only out-of-fold encoding"
        encoding_rows.append({"column": col, "dtype": dtype, "n_unique": int(unique), "chosen_encoding": chosen, "why": why})
        if chosen == "excluded":
            continue

        # Normalize strings consistently; unknown and unseen map to 0 or the global prior.
        vals = con.execute(f"SELECT COALESCE(UPPER(TRIM(CAST({q(col)} AS VARCHAR))), '{UNKNOWN}') AS v, COUNT(*) n FROM read_parquet('{(OUT_DIR / 'stage_clean_train.parquet').as_posix()}') GROUP BY 1 ORDER BY 1").fetchall()
        total = sum(r[1] for r in vals)
        mapping = {v: n / total for v, n in vals}
        if unique == 2:
            positive = sorted(mapping)[-1]
            mapping = {k: (1.0 if k == positive else 0.0) for k in mapping}
            encoders["categorical"][col] = {"encoding": "binary", "mapping": mapping, "unknown": 0.0}
        elif unique <= 50:
            encoders["categorical"][col] = {"encoding": "frequency", "mapping": mapping, "unknown": 0.0}
        else:
            # Aggregate in DuckDB so row-level training data never has to fit in pandas.
            # The fold is assigned per subject, preventing within-patient OOF leakage.
            train_path = OUT_DIR / "stage_clean_train.parquet"
            prior = float(con.execute(
                f"SELECT AVG(target) FROM read_parquet('{train_path.as_posix()}')"
            ).fetchone()[0])
            cat_expr = f"COALESCE(UPPER(TRIM(CAST({q(col)} AS VARCHAR))), '{UNKNOWN}')"
            fold_stats = con.execute(f"""
                SELECT category, fold, SUM(target)::DOUBLE AS positives, COUNT(*)::BIGINT AS n
                FROM (SELECT {cat_expr} AS category, target,
                             CAST(hash(subject_id) % 5 AS INTEGER) AS fold
                      FROM read_parquet('{train_path.as_posix()}')) grouped
                GROUP BY category, fold
            """).fetchall()
            stats: dict[str, list[float]] = {}
            for category, _fold, positives, count in fold_stats:
                total = stats.setdefault(category, [0.0, 0.0])
                total[0] += float(positives)
                total[1] += int(count)
            alpha = 20.0
            full = {cat: (pos + alpha * prior) / (n + alpha)
                    for cat, (pos, n) in stats.items()}
            folds = {}
            for category, fold, positives, count in fold_stats:
                total_pos, total_n = stats[category]
                remain_n = total_n - int(count)
                remain_pos = total_pos - float(positives)
                folds[f"{category}\t{int(fold)}"] = (
                    (remain_pos + alpha * prior) / (remain_n + alpha)
                )
            encoders["categorical"][col] = {"encoding": "target_oof", "mapping": full,
                                               "fold_mapping": folds, "prior": prior,
                                               "alpha": alpha}

    print("      Categorical encoding table:")
    if encoding_rows:
        print(pd.DataFrame(encoding_rows).to_string(index=False))
    else:
        print("      (no categorical feature columns survived)")
    return encoding_rows, encoders


def encode_and_save(con, features, numeric, cat_cols, encoding_rows, encoders):
    """Create unscaled numeric matrices and traceability files."""
    categorical = {r["column"]: r["chosen_encoding"] for r in encoding_rows}
    usable_cat = [c for c in cat_cols if categorical.get(c) != "excluded"]
    output_features = [c for c in features if c not in cat_cols] + [f"{c}__encoded" for c in usable_cat]
    # Small train-fitted maps are applied in SQL CASE expressions; all feature rows stay in DuckDB.
    exprs = [f"CAST({q(c)} AS FLOAT) AS {q(c)}" for c in features if c not in cat_cols]
    for c in usable_cat:
        enc = encoders["categorical"][c]
        vals = enc["mapping"]
        category_expr = f"COALESCE(UPPER(TRIM(CAST({q(c)} AS VARCHAR))), '{UNKNOWN}')"
        if enc["encoding"] == "target_oof":
            fold_cases = " ".join(
                f"WHEN hash(subject_id) % 5 = {key.rsplit(chr(9), 1)[1]} THEN {float(value)}"
                for key, value in enc["fold_mapping"].items()
            )
            cases = " ".join(
                f"WHEN {category_expr}={sql_literal(k)} THEN CASE WHEN split='train' "
                f"THEN CASE {fold_cases} ELSE {float(enc['prior'])} END ELSE {float(v)} END"
                for k, v in vals.items()
            )
            fallback = float(enc["prior"])
        else:
            cases = " ".join(f"WHEN {category_expr}={sql_literal(k)} THEN {float(v)}" for k, v in vals.items())
            fallback = float(enc.get("unknown", 0.0))
        exprs.append(f"CAST(CASE {cases} ELSE {fallback} END AS FLOAT) AS {q(c + '__encoded')}")
    full_path = OUT_DIR / "stage_encoded.parquet"
    copy(con, f"SELECT {', '.join(exprs)}, target, split, stay_id, subject_id, hour FROM read_parquet('{(OUT_DIR / 'stage_clean.parquet').as_posix()}')", full_path)
    for split in ("train", "test"):
        src = f"read_parquet('{full_path.as_posix()}')"
        copy(con, f"SELECT {', '.join(q(c) for c in output_features)} FROM {src} WHERE split='{split}' ORDER BY stay_id, hour", OUT_DIR / f"X_{split}.parquet")
        copy(con, f"SELECT target FROM {src} WHERE split='{split}' ORDER BY stay_id, hour", OUT_DIR / f"y_{split}.parquet")
        copy(con, f"SELECT stay_id, subject_id, hour FROM {src} WHERE split='{split}' ORDER BY stay_id, hour", OUT_DIR / f"ids_{split}.parquet")
    return output_features


def scale_outputs(con, features, encoders):
    """Fit RobustScaler's center/scale on train only and scale continuous columns."""
    binary = set()
    for name, entry in encoders["categorical"].items():
        if entry["encoding"] == "binary":
            binary.add(name + "__encoded")
    candidates = [c for c in features if not c.endswith("_measured") and not c.endswith("_active") and c not in binary]
    # Preserve numeric 0/1 flags as well as categorical binary encodings.
    continuous = []
    center: dict[str, float] = {}
    scale: dict[str, float] = {}
    for start in range(0, len(candidates), 24):
        batch = candidates[start:start + 24]
        exprs = []
        for c in batch:
            exprs += [f"MIN({q(c)})", f"MAX({q(c)})", f"quantile_cont({q(c)}, 0.5)", f"quantile_cont({q(c)}, 0.25)", f"quantile_cont({q(c)}, 0.75)"]
        row = con.execute(f"SELECT {', '.join(exprs)} FROM read_parquet('{(OUT_DIR / 'X_train.parquet').as_posix()}')").fetchone()
        for i, c in enumerate(batch):
            mn, mx, med, lo, hi = row[5*i:5*i+5]
            if mn == 0 and mx == 1:
                continue
            continuous.append(c)
            center[c] = float(med or 0.0)
            spread = float(hi - lo) if lo is not None and hi is not None else 1.0
            scale[c] = spread if spread > 0 and math.isfinite(spread) else 1.0
    scaler = RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0))
    scaler.center_ = np.array([center.get(c, 0.0) for c in features], dtype=np.float64)
    scaler.scale_ = np.array([scale.get(c, 1.0) if c in continuous else 1.0 for c in features], dtype=np.float64)
    scaler.n_features_in_ = len(features)
    scaler.feature_names_in_ = np.asarray(features, dtype=object)
    scaler.with_centering = True
    scaler.with_scaling = True
    scaler.quantile_range = (25.0, 75.0)
    scaler.unit_variance = False
    # Encode binary/measured/active columns as passthrough by neutral scaler params.
    for i, c in enumerate(features):
        if c not in continuous:
            scaler.center_[i] = 0.0
            scaler.scale_[i] = 1.0
    for split in ("train", "test"):
        src = f"read_parquet('{(OUT_DIR / f'X_{split}.parquet').as_posix()}')"
        exprs = [f"CAST(({q(c)} - {center[c]}) / {scale[c]} AS FLOAT) AS {q(c)}" if c in continuous else f"CAST({q(c)} AS FLOAT) AS {q(c)}" for c in features]
        copy(con, f"SELECT {', '.join(exprs)} FROM {src}", OUT_DIR / f"X_{split}_scaled.parquet")
    scaled_stage = OUT_DIR / "stage_scaled.parquet"
    scaled_exprs = [f"CAST(({q(c)} - {center[c]}) / {scale[c]} AS FLOAT) AS {q(c)}" if c in continuous else f"CAST({q(c)} AS FLOAT) AS {q(c)}" for c in features]
    copy(con, f"SELECT {', '.join(scaled_exprs)}, target, split, stay_id, subject_id, hour FROM read_parquet('{(OUT_DIR / 'stage_encoded.parquet').as_posix()}')", scaled_stage)
    joblib.dump(scaler, OUT_DIR / "scaler.joblib")
    return scaler, continuous


def validate_and_report(con, features, leakage, encoding_rows, rows_before):
    todo = json.loads((PREP_DIR / "to_do.json").read_text())
    selection = pd.read_csv(PREP_DIR / "feature_selection_drops.csv")
    notebook_drops = {c for item in todo if item.get("action") == "drop these cols" for c in item.get("columns", [])}
    report: dict[str, Any] = {"target_definition": "OR of y_hypo_6h, y_pressor_6h, y_vent_6h, y_aki_6h, restricted to valid_6h=1; the saved labels represent new events in the next six hours.",
        "already_bad_state": "Rows with any current state_* are retained. Component y_*_6h labels count new events among patients eligible for that event (at_risk_*); the label parquet audit confirms positives have matching prospective labels. Current state and risk columns are excluded from X.",
        "leakage_columns_removed": leakage, "leakage_columns_removed_count": len(leakage),
        "preprocessing_drops": {"notebook_saved_drop_columns": len(notebook_drops),
                                 "feature_selection_drop_columns": int(selection["column"].nunique()),
                                 "combined_unique_preprocessing_drops": len(notebook_drops | set(selection["column"].dropna().astype(str)))},
        "encoding_table": encoding_rows, "splits": {}, "features": len(features)}
    train_sub = set(pd.read_parquet(OUT_DIR / "ids_train.parquet", columns=["subject_id"])["subject_id"].unique())
    test_sub = set(pd.read_parquet(OUT_DIR / "ids_test.parquet", columns=["subject_id"])["subject_id"].unique())
    assert not train_sub.intersection(test_sub), "Subject overlap between train and test"
    assert list(describe(con, f"SELECT * FROM read_parquet('{(OUT_DIR / 'X_train.parquet').as_posix()}')")) == list(describe(con, f"SELECT * FROM read_parquet('{(OUT_DIR / 'X_test.parquet').as_posix()}')")), "Train/test feature columns differ"
    for split in ("train", "test"):
        x_path, y_path = OUT_DIR / f"X_{split}.parquet", OUT_DIR / f"y_{split}.parquet"
        n, pos, bad = con.execute(f"SELECT COUNT(*), SUM(target), COUNT(*) FILTER (WHERE target NOT IN (0,1) OR target IS NULL) FROM read_parquet('{y_path.as_posix()}')").fetchone()
        nulls = sum(r[0] or 0 for r in con.execute(f"SELECT " + ",".join(f"COUNT(*) FILTER (WHERE {q(c)} IS NULL OR NOT isfinite({q(c)}))" for c in features) + f" FROM read_parquet('{x_path.as_posix()}')").fetchall())
        assert bad == 0 and nulls == 0, f"{split} has invalid target or non-finite/missing X values (bad={bad}, feature issues={nulls})"
        scaled_path = OUT_DIR / f"X_{split}_scaled.parquet"
        scaled_bad = con.execute(f"SELECT " + ",".join(f"COUNT(*) FILTER (WHERE {q(c)} IS NULL OR NOT isfinite({q(c)}))" for c in features) + f" FROM read_parquet('{scaled_path.as_posix()}')").fetchone()
        assert sum(scaled_bad) == 0, f"{split} scaled X has {sum(scaled_bad)} null/inf values"
        report["splits"][split] = {"rows": n, "positive_rate": float(pos / n), "shape_X": [n, len(features)]}
        print(f"      {split}: X={n:,} x {len(features)}, positive rate={pos/n:.2%}")
    forbidden = [c for c in features if c.startswith(("y_", "state_", "at_risk_")) or c.lower() in {x.lower() for x in leakage}]
    assert not forbidden, f"Leakage columns reached X: {forbidden}"
    report["subject_split"] = {"train_subjects": len(train_sub), "test_subjects": len(test_sub), "overlap": 0}
    report["total_rows_after_validity_filter"] = rows_before
    all_pos, all_n = con.execute("SELECT SUM(target), COUNT(*) FROM read_parquet(?)", [(OUT_DIR / "stage_encoded.parquet").as_posix()]).fetchone()
    report["overall"] = {"rows": all_n, "positive_rate": float(all_pos / all_n)}
    (OUT_DIR / "pipeline_report.json").write_text(json.dumps(report, indent=2, default=float))
    (OUT_DIR / "feature_names.json").write_text(json.dumps(features, indent=2))
    return report


def main() -> None:
    con = connect()
    started = time.perf_counter()
    print("Model 1 dataset build")
    schema, feature_raw, renamed, leakage = timed("load/split", lambda: prep_decisions(con))
    rows = con.execute("SELECT COUNT(*) FROM base").fetchone()[0]
    features, numeric, cats, medians, limits = timed("clean", lambda: fit_clean(con, schema, feature_raw, renamed))
    print("[6/9] Clipping + imputation, no NaN left  OK")
    encoding_rows, encoders = timed("encode categories", lambda: category_table_and_encode(con, features, numeric, cats))
    output_features = timed("encode/write", lambda: encode_and_save(con, features, numeric, cats, encoding_rows, encoders))
    # Target-encoding OOF mappings are recorded in encoders.joblib; categorical cardinality
    # above 50 is uncommon in these metadata fields. Keep transform metadata fully reusable.
    print("[7/9] Encoding done, all numeric, no inf  OK")
    _, continuous = timed("scale", lambda: scale_outputs(con, output_features, encoders))
    print("[8/9] Scaling done (train statistics only)  OK")
    joblib.dump({"categorical": encoders, "medians": medians, "limits": limits,
                 "rename_map": renamed, "feature_names": output_features,
                 "continuous_columns": continuous, "random_state": RANDOM_STATE}, OUT_DIR / "encoders.joblib")
    report = validate_and_report(con, output_features, leakage, encoding_rows, rows)
    print(f"[9/9] Files saved to {OUT_DIR.relative_to(ROOT)}  OK")
    print(f"Overall positive rate: {report['overall']['positive_rate']:.2%}")
    print(f"Final shapes: train={report['splits']['train']['shape_X']}, test={report['splits']['test']['shape_X']}; total elapsed {time.perf_counter()-started:.1f}s")


def load_model_data(scaled: bool = True, encoded: bool = True, split: str = "both",
                    with_ids: bool = False, as_numpy: bool = False,
                    columns: list[str] | None = None,
                    data_dir: str = "data/model_input"):
    """Load Model 1 features, target, and optionally traceability IDs.

    ``scaled=True`` returns RobustScaler-transformed data; ``encoded=False`` returns
    the clean, pre-encoding feature stage and therefore requires ``scaled=False``.
    ``split`` may be ``train``, ``test``, or ``both``. By default values are pandas
    DataFrames/Series; ``as_numpy=True`` returns NumPy arrays.

    Examples::

        X_train, X_test, y_train, y_test = load_model_data()
        X_train, y_train, ids_train = load_model_data(split="train", with_ids=True)
        X_train, X_test, y_train, y_test = load_model_data(columns=["age"])
    """
    if scaled and not encoded:
        raise ValueError("scaled=True requires encoded=True; use scaled=False, encoded=False for clean-stage data")
    if split not in {"train", "test", "both"}:
        raise ValueError("split must be 'train', 'test', or 'both'")
    folder = Path(data_dir)
    if not folder.is_absolute():
        folder = ROOT / folder
    outputs = {}
    for side in (("train", "test") if split == "both" else (split,)):
        if not encoded:
            xp = folder / f"stage_clean_{side}.parquet"
            # Filter metadata/target fields from the clean stage.
            frame = pd.read_parquet(xp)
            y = frame.pop("target")
            ids = frame[IDS].copy()
            frame = frame.drop(columns=[c for c in ["split", "valid_6h", *IDS] if c in frame])
        else:
            suffix = "_scaled" if scaled else ""
            frame = pd.read_parquet(folder / f"X_{side}{suffix}.parquet", columns=columns)
            y = pd.read_parquet(folder / f"y_{side}.parquet")["target"]
            ids = pd.read_parquet(folder / f"ids_{side}.parquet")
        if columns is not None:
            missing = sorted(set(columns) - set(frame.columns))
            if missing:
                raise ValueError(f"Requested columns are unavailable in this stage: {missing}")
            frame = frame[columns]
        if as_numpy:
            frame, y = frame.to_numpy(dtype=np.float32), y.to_numpy(dtype=np.int8)
            ids = ids.to_numpy() if with_ids else None
        outputs[side] = (frame, y, ids) if with_ids else (frame, y)
    if split == "both":
        a, b = outputs["train"], outputs["test"]
        return (a[0], b[0], a[1], b[1], a[2], b[2]) if with_ids else (a[0], b[0], a[1], b[1])
    return outputs[split]


if __name__ == "__main__":
    main()
