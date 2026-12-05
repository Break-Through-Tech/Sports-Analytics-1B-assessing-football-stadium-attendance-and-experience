"""Integrity and leakage checks for the combined modeling table.

Used in two places:
* ``build_modeling_table.py`` runs every check before writing the table (it refuses to write on a FAIL);
* ``notebooks/04_expanded_dataset_models.ipynb`` re-runs them on the saved table before training.

It can also be run on its own from the project root:

    python validate_modeling_table.py

Each check returns a dict ``{"check", "status", "detail"}`` with status
``PASS`` / ``WARN`` (known, documented caveat) / ``FAIL`` (must be fixed before modeling).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Paths are resolved from this file, so the checks also work when imported from notebooks/.
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TABLE_DIR = PROJECT_ROOT / "data" / "processed" / "modeling_table"
EXPANDED_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_fbs_games_2021_2025.csv"

# Name fragments of columns that are only known after the game (or are the answer itself).
POST_GAME_MARKERS = [
    "points",
    "linescores",
    "postgame",
    "excitement",
    "attendance",
    "turnout_rate",
    "target",
    "highlights",
    "notes",
    "capacity_listed",
]
# Features allowed to contain "turnout" because they are built from strictly earlier games.
HISTORY_FEATURES = ["home_prior_turnout", "home_turnout_trend", "home_prior_games", "away_draw_lift_prior"]


def _result(check: str, ok: bool, detail: str, warn: bool = False) -> dict:
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    return {"check": check, "status": status, "detail": detail}


# --------------------------------------------------------------------------- duplicates
def check_duplicates(table: pd.DataFrame, config: dict) -> list[dict]:
    out = []
    n_dup_id = int(table["game_id"].duplicated().sum())
    out.append(_result("unique game_id", n_dup_id == 0, f"{n_dup_id} duplicated game ids"))

    key = ["season", "game_date", "homeTeam", "awayTeam"]
    n_dup_game = int(table.duplicated(key).sum())
    out.append(_result("unique game (season, date, home, away)", n_dup_game == 0, f"{n_dup_game} duplicated games"))

    n_dup_row = int(table.drop(columns=["game_id"]).duplicated().sum())
    out.append(_result("no fully duplicated rows", n_dup_row == 0, f"{n_dup_row} fully duplicated rows"))

    # Identical feature vectors are possible in principle; report them, they are not an error by themselves.
    feats = config["feature_columns"]
    n_dup_feat = int(table.duplicated(feats).sum())
    out.append(
        _result(
            "no identical feature vectors",
            n_dup_feat == 0,
            f"{n_dup_feat} rows share an identical feature vector with another row",
            warn=True,
        )
    )
    return out


# --------------------------------------------------------------------------- split
def check_split(table: pd.DataFrame, config: dict) -> list[dict]:
    out = []
    test_season = config["test_season"]
    train = table[table["split"] == "train"]
    test = table[table["split"] == "test"]

    out.append(
        _result(
            "split values",
            set(table["split"].unique()) == {"train", "test"},
            f"split values: {sorted(table['split'].unique())}",
        )
    )
    out.append(
        _result(
            "test split = test season only",
            set(test["season"].unique()) == {test_season},
            f"test seasons {sorted(test['season'].unique().tolist())}",
        )
    )
    out.append(
        _result(
            "train seasons strictly before test season",
            train["season"].max() < test_season,
            f"train seasons {sorted(train['season'].unique().tolist())}",
        )
    )
    overlap = set(train["game_id"]) & set(test["game_id"])
    out.append(_result("no game in both train and test", not overlap, f"{len(overlap)} overlapping game ids"))

    # Train games must all be played before the first test game (time-based split).
    last_train, first_test = pd.to_datetime(train["game_date"]).max(), pd.to_datetime(test["game_date"]).min()
    out.append(
        _result(
            "every train game is earlier than every test game",
            last_train < first_test,
            f"last train game {last_train.date()}, first test game {first_test.date()}",
        )
    )
    out.append(
        _result(
            "row counts match config",
            len(train) == config["train_rows"] and len(test) == config["test_rows"],
            f"train {len(train)}, test {len(test)}",
        )
    )
    return out


# --------------------------------------------------------------------------- target
def check_target(table: pd.DataFrame, config: dict) -> list[dict]:
    out = []
    train = table[table["split"] == "train"]
    q1, q2 = train["turnout_rate"].quantile([1 / 3, 2 / 3])
    out.append(
        _result(
            "class thresholds come from training seasons only",
            np.isclose(q1, config["low_max"]) and np.isclose(q2, config["medium_max"]),
            f"low <= {config['low_max']:.4f} < medium <= {config['medium_max']:.4f} < high",
        )
    )
    expected = np.select(
        [table["turnout_rate"] <= config["low_max"], table["turnout_rate"] <= config["medium_max"]], [0, 1], default=2
    )
    n_bad = int((expected != table["target"]).sum())
    out.append(_result("target consistent with turnout_rate", n_bad == 0, f"{n_bad} inconsistent labels"))
    out.append(
        _result(
            "target / turnout_rate have no missing values",
            not table[["target", "turnout_rate"]].isna().any().any(),
            "checked",
        )
    )
    shares = table.groupby("split")["target"].value_counts(normalize=True).round(3).to_dict()
    out.append(_result("class shares per split (info)", True, str({f"{k[0]}:{k[1]}": v for k, v in shares.items()})))
    return out


# --------------------------------------------------------------------------- feature leakage
def check_feature_leakage(table: pd.DataFrame, config: dict) -> list[dict]:
    out = []
    feats = config["feature_columns"]

    banned = [f for f in feats if any(m in f.lower() for m in POST_GAME_MARKERS) and f not in HISTORY_FEATURES]
    out.append(_result("no post-game / target columns among features", not banned, f"banned columns: {banned}"))

    id_like = [f for f in feats if f in config["id_columns"]]
    out.append(_result("no identifier columns among features", not id_like, f"id columns in features: {id_like}"))

    non_numeric = [f for f in feats if not pd.api.types.is_numeric_dtype(table[f])]
    out.append(_result("all features numeric (encoded)", not non_numeric, f"non-numeric: {non_numeric}"))

    # A single feature that almost perfectly predicts turnout is a red flag for leakage.
    corr = table[feats].corrwith(table["turnout_rate"]).abs().sort_values(ascending=False)
    top = corr.head(3).round(3).to_dict()
    out.append(
        _result("no feature with |corr| > 0.95 to turnout_rate", bool((corr < 0.95).all()), f"strongest: {top}")
    )

    na = table[feats].isna().mean()
    na = na[na > 0].round(3).to_dict()
    out.append(
        _result(
            "missing values left for in-pipeline imputation (info)",
            True,
            f"share missing by feature: {na}",
        )
    )

    # Weather is observed kickoff-hour weather, not a forecast (documented caveat).
    if any(f.startswith("weather_") for f in feats):
        out.append(
            _result(
                "weather = observed, not forecast",
                False,
                "weather_* features are observed at kickoff; a forecast would be needed in production. "
                "Notebook 04 reports an ablation without weather.",
                warn=True,
            )
        )
    return out


# --------------------------------------------------------------------------- history features
def check_history_features(table: pd.DataFrame, expanded_master: pd.DataFrame) -> list[dict]:
    """Recompute the turnout-history features independently, using only strictly earlier games."""
    out = []
    g = expanded_master[["id", "startDate", "homeId", "awayId", "turnout_rate"]].copy()
    g["startDate"] = pd.to_datetime(g["startDate"], utc=True)
    g = g.sort_values(["startDate", "id"]).reset_index(drop=True)

    prior_mean = np.full(len(g), np.nan)
    for _, idx in g.groupby("homeId").groups.items():
        idx = np.asarray(sorted(idx, key=lambda i: (g.at[i, "startDate"], g.at[i, "id"])))
        for pos, i in enumerate(idx):
            earlier = idx[:pos]
            earlier = earlier[g.loc[earlier, "startDate"].to_numpy() < g.at[i, "startDate"]]
            if len(earlier):
                prior_mean[i] = g.loc[earlier, "turnout_rate"].mean()
    g["recomputed_prior"] = prior_mean

    merged = table[["game_id", "home_prior_turnout"]].merge(
        g[["id", "recomputed_prior"]], left_on="game_id", right_on="id"
    )
    a, b = merged["home_prior_turnout"], merged["recomputed_prior"]
    n_bad = int((~np.isclose(a, b, equal_nan=True)).sum())
    out.append(
        _result(
            "home_prior_turnout uses strictly earlier home games only",
            n_bad == 0,
            f"{n_bad} of {len(merged)} rows differ from an independent recomputation",
        )
    )

    first_games = table["home_prior_games"].fillna(0).eq(0)
    out.append(
        _result(
            "a team's first observed home game has no prior turnout",
            bool(table.loc[first_games, "home_prior_turnout"].isna().all()),
            f"{int(first_games.sum())} first-observed games",
        )
    )
    return out


# --------------------------------------------------------------------------- rankings timing
def check_rankings_timing() -> list[dict]:
    """CFBD labels the preseason poll as regular-season week 1, so the poll of week W is published
    before week-W games. Verify with a known poll: the 2023 AP preseason top 4 was
    Georgia, Michigan, Ohio State, Alabama."""
    path = RAW_DIR / "rankings2023.csv"
    if not path.exists():
        return [_result("rankings published before kickoff", False, "rankings2023.csv not found", warn=True)]
    rk = pd.read_csv(path, encoding="utf-8-sig")
    rk.columns = [c.strip().strip('"') for c in rk.columns]
    wk1 = rk[(rk["SeasonType"] == "regular") & (rk["Week"] == 1) & (rk["Poll"] == "AP Top 25")]
    top4 = wk1.sort_values("Rank")["School"].head(4).tolist()
    expected = ["Georgia", "Michigan", "Ohio State", "Alabama"]
    return [
        _result(
            "rankings published before kickoff (week 1 poll = preseason poll)",
            top4 == expected,
            f"2023 regular week-1 AP top 4: {top4}",
        )
    ]


# --------------------------------------------------------------------------- merge
def check_merge(table: pd.DataFrame, config: dict) -> list[dict]:
    diag = config.get("merge_diagnostics", {})
    out = [
        _result(
            "original games carry identical raw values in the merged table",
            all(v == 0 for v in diag.get("raw_value_mismatches_on_shared_rows", {}).values()),
            str(diag.get("raw_value_mismatches_on_shared_rows")),
        ),
        _result(
            "in_original_dataset only flags 2023-2025 games",
            set(table.loc[table["in_original_dataset"] == 1, "season"].unique()) <= {2023, 2024, 2025},
            f"{int(table['in_original_dataset'].sum())} original games in the combined table",
        ),
    ]
    dropped = diag.get("original_rows_not_in_expanded", 0)
    out.append(
        _result(
            "every original game is in the combined table",
            dropped == 0,
            f"{dropped} original games not in combined table: {diag.get('original_rows_not_in_expanded_by_team')} "
            "(removed by the >125% turnout rule once capacity corrections use training seasons only)",
            warn=True,
        )
    )
    return out


def run_all_checks(table: pd.DataFrame, config: dict, expanded_master: pd.DataFrame | None = None) -> list[dict]:
    report = []
    report += check_duplicates(table, config)
    report += check_split(table, config)
    report += check_target(table, config)
    report += check_feature_leakage(table, config)
    if expanded_master is not None:
        report += check_history_features(table, expanded_master)
    report += check_rankings_timing()
    report += check_merge(table, config)
    return report


def main() -> None:
    table = pd.read_csv(TABLE_DIR / "modeling_table.csv")
    with open(TABLE_DIR / "modeling_table_config.json", encoding="utf-8") as f:
        config = json.load(f)
    expanded = pd.read_csv(EXPANDED_PATH)
    report = run_all_checks(table, config, expanded_master=expanded)
    for r in report:
        print(f"[{r['status']}] {r['check']}: {r['detail']}")
    n_fail = sum(r["status"] == "FAIL" for r in report)
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
