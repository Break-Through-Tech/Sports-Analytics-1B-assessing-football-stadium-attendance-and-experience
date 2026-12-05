"""Build the single combined modeling table (original cleaned FBS data + Issue #20 features).

Run from the project root, after ``build_expanded_features.py``:

    python build_expanded_features.py
    python build_modeling_table.py

Inputs
------
* ``data/processed/cleaned_fbs_games.csv``            original cleaned FBS games (2023-2025, Notebook 01)
* ``data/processed/expanded_fbs_games_2021_2025.csv`` cleaned 2021-2025 games with the Issue #20 features

Outputs (``data/processed/modeling_table/``)
-------------------------------------------
* ``modeling_table.csv``         one row per game: identifiers, ``split`` (train/test), ``season``,
                                 ``in_original_dataset`` flag, the encoded features, ``turnout_rate`` and ``target``
* ``modeling_table_config.json`` feature groups, class thresholds, seasons, row counts and merge diagnostics

How the merge works
-------------------
The expanded 2021-2025 table was built with the same cleaning rules as Notebook 01, so every game of
the original 2023-2025 dataset should also be a row of the expanded table. This script joins the two
on the CFBD game id, checks that the shared games carry the same raw values (attendance, venue, teams,
season, week, pregame Elo), and flags the original games with ``in_original_dataset``. The expanded
table is used as the base because it contains the original columns plus the new features.

Numeric features are left **un-imputed** on purpose: imputation happens inside each model pipeline,
so during season-grouped cross-validation the fill values are learned from the training folds only.
Categorical features are one-hot encoded with an encoder fitted on the training seasons only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from validate_modeling_table import run_all_checks

PROCESSED_DIR = Path("data/processed")
ORIGINAL_PATH = PROCESSED_DIR / "cleaned_fbs_games.csv"
EXPANDED_PATH = PROCESSED_DIR / "expanded_fbs_games_2021_2025.csv"
OUT_DIR = PROCESSED_DIR / "modeling_table"

TEST_SEASON = 2025

# Identifier / trace columns kept for joins and error analysis. Never used as model inputs.
ID_COLUMNS = [
    "game_id",
    "season",
    "split",
    "in_original_dataset",
    "game_date",
    "homeTeam",
    "awayTeam",
    "venue",
]
TARGET_COLUMNS = ["turnout_rate", "target"]

# Feature groups. "original" = the 14 numeric + 3 categorical features of the first model
# (Notebook 01 / 03). The other groups were added in Issue #20.
FEATURE_GROUPS = {
    "original": [
        "week",
        "is_conference_game",
        "away_is_fcs",
        "homePregameElo",
        "elo_diff",
        "elo_abs_diff",
        "log_capacity",
        "latitude",
        "longitude",
        "away_travel_km",
        "home_prior_turnout",
        "home_turnout_trend",
        "home_prior_games",
        "away_draw_lift_prior",
    ],
    "elo_missing_flags": ["homeElo_missing", "awayElo_missing"],
    "betting": ["betting_spread", "betting_spread_abs", "betting_over_under", "betting_missing"],
    "rankings": ["is_ranked_home", "is_ranked_opponent", "both_ranked"],
    "special_events": ["is_rivalry", "is_rivalry_week_candidate", "is_season_opener_home"],
    "weather": [
        "weather_temp_c",
        "weather_precip_mm",
        "weather_humidity_pct",
        "weather_wind_kmh",
        "has_precipitation",
        "weather_missing",
    ],
}
# Categorical feature -> feature group. homeConference keeps rare levels grouped (min_frequency=30)
# exactly as in the earlier pipelines.
CATEGORICAL_GROUPS = {
    "day_type": "original",
    "kickoff_slot": "original",
    "homeConference": "original",
    "homecoming_status": "special_events",
}

# Raw columns that must match between the original and expanded tables for shared games.
MERGE_CHECK_COLUMNS = [
    "season",
    "week",
    "homeTeam",
    "awayTeam",
    "venue",
    "attendance",
    "homePregameElo",
    "awayPregameElo",
]


def merge_original_and_expanded(original: pd.DataFrame, expanded: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join the original cleaned games onto the expanded table and verify the shared rows agree."""
    assert original["id"].is_unique, "duplicate game ids in the original cleaned data"
    assert expanded["id"].is_unique, "duplicate game ids in the expanded data"

    shared = original.merge(expanded, on="id", suffixes=("_orig", "_exp"))
    # Rows whose Elo was imputed. The two pipelines fill missing Elo differently (the expanded
    # pipeline uses training-season statistics only), so imputed Elo values are not compared.
    elo_imputed = {
        "awayPregameElo": (shared["awayElo_missing_orig"] == 1) | (shared["awayElo_missing_exp"] == 1),
        "homePregameElo": shared["homeElo_missing"] == 1,
    }
    mismatches = {}
    for col in MERGE_CHECK_COLUMNS:
        a, b = shared[f"{col}_orig"], shared[f"{col}_exp"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            differs = ~np.isclose(a, b, equal_nan=True)
        else:
            differs = a.astype(str).str.strip() != b.astype(str).str.strip()
        if col in elo_imputed:
            differs &= ~elo_imputed[col]
        mismatches[col] = int(differs.sum())

    original_only = original.loc[~original["id"].isin(expanded["id"])]
    original_seasons = sorted(original["season"].unique().tolist())
    expanded_in_window = expanded[expanded["season"].isin(original_seasons)]

    diagnostics = {
        "original_rows": int(len(original)),
        "expanded_rows": int(len(expanded)),
        "shared_rows": int(len(shared)),
        "original_rows_not_in_expanded": int(len(original_only)),
        "original_rows_not_in_expanded_by_team": {
            f"{season} {team}": int(n)
            for (season, team), n in original_only.groupby(["season", "homeTeam"]).size().items()
        },
        "expanded_rows_in_original_seasons_not_in_original": int(
            (~expanded_in_window["id"].isin(original["id"])).sum()
        ),
        "raw_value_mismatches_on_shared_rows": mismatches,
    }

    # Raw values of shared games must be identical; otherwise the two cleaning pipelines diverged.
    assert all(v == 0 for v in mismatches.values()), f"original vs expanded raw values differ: {mismatches}"

    combined = expanded.copy()
    combined["in_original_dataset"] = combined["id"].isin(original["id"]).astype(int)
    return combined, diagnostics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    original = pd.read_csv(ORIGINAL_PATH)
    expanded = pd.read_csv(EXPANDED_PATH)
    combined, merge_diag = merge_original_and_expanded(original, expanded)

    print("=== MERGE: original cleaned FBS (2023-2025) + expanded features (2021-2025) ===")
    for key, value in merge_diag.items():
        print(f"{key}: {value}")

    # Season-based split: train on 2021-2024, hold out 2025.
    combined["split"] = np.where(combined["season"] < TEST_SEASON, "train", "test")
    train_mask = combined["split"] == "train"

    # Target: tertiles of turnout_rate learned on the training seasons only.
    low_max, medium_max = combined.loc[train_mask, "turnout_rate"].quantile([1 / 3, 2 / 3])
    combined["target"] = np.select(
        [combined["turnout_rate"] <= low_max, combined["turnout_rate"] <= medium_max], [0, 1], default=2
    ).astype(int)

    numeric_features = [f for group in FEATURE_GROUPS.values() for f in group]

    # One-hot encode categoricals; encoders are fitted on the training seasons only.
    conf_encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)
    other_cats = ["day_type", "kickoff_slot", "homecoming_status"]
    cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    conf_encoder.fit(combined.loc[train_mask, ["homeConference"]])
    cat_encoder.fit(combined.loc[train_mask, other_cats])
    conf_df = pd.DataFrame(
        conf_encoder.transform(combined[["homeConference"]]),
        columns=conf_encoder.get_feature_names_out(),
        index=combined.index,
    ).astype(int)
    cat_df = pd.DataFrame(
        cat_encoder.transform(combined[other_cats]),
        columns=cat_encoder.get_feature_names_out(),
        index=combined.index,
    ).astype(int)

    encoded_groups = {group: [] for group in FEATURE_GROUPS}
    for col in [*conf_df.columns, *cat_df.columns]:
        source = next(c for c in CATEGORICAL_GROUPS if col.startswith(f"{c}_"))
        encoded_groups[CATEGORICAL_GROUPS[source]].append(col)
    feature_groups = {g: [*FEATURE_GROUPS[g], *encoded_groups[g]] for g in FEATURE_GROUPS}
    feature_columns = [f for group in feature_groups.values() for f in group]

    table = pd.concat(
        [
            combined.rename(columns={"id": "_id"})[[c for c in ID_COLUMNS if c != "game_id"] + numeric_features],
            conf_df,
            cat_df,
            combined[TARGET_COLUMNS],
        ],
        axis=1,
    )
    table.insert(0, "game_id", combined["id"].astype(int))
    table = table[ID_COLUMNS + feature_columns + TARGET_COLUMNS]
    table = table.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    config = {
        "description": "Combined modeling table: original cleaned FBS data merged with Issue #20 features",
        "id_columns": ID_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "target": "target",
        "group_column": "season",
        "feature_columns": feature_columns,
        "feature_groups": feature_groups,
        "original_feature_columns": feature_groups["original"],
        "class_labels": {"0": "low", "1": "medium", "2": "high"},
        "low_max": float(low_max),
        "medium_max": float(medium_max),
        "train_seasons": sorted(int(s) for s in table.loc[table["split"] == "train", "season"].unique()),
        "test_season": TEST_SEASON,
        "train_rows": int((table["split"] == "train").sum()),
        "test_rows": int((table["split"] == "test").sum()),
        "imputation": "none - numeric NaNs are imputed inside each model pipeline (fold-safe)",
        "merge_diagnostics": merge_diag,
    }

    # Integrity / leakage checks run before anything is written.
    report = run_all_checks(table, config, expanded_master=expanded)
    failed = [r for r in report if r["status"] == "FAIL"]
    for r in report:
        print(f"[{r['status']}] {r['check']}: {r['detail']}")
    if failed:
        raise SystemExit(f"{len(failed)} integrity check(s) failed; modeling table not written")

    table.to_csv(OUT_DIR / "modeling_table.csv", index=False)
    with open(OUT_DIR / "modeling_table_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    pd.DataFrame(report).to_csv(OUT_DIR / "integrity_report.csv", index=False)

    print(f"\nSaved {OUT_DIR / 'modeling_table.csv'} {table.shape}")
    print(f"Train seasons {config['train_seasons']} ({config['train_rows']} rows) | test {TEST_SEASON} ({config['test_rows']} rows)")
    print(f"Features: {len(feature_columns)} ({len(feature_groups['original'])} from the original model)")
    print(f"Thresholds (train-only): low <= {low_max:.3f} < medium <= {medium_max:.3f} < high")


if __name__ == "__main__":
    main()
