"""
Tiny demo server for the turnout dashboard (Python standard library only).

Run from the project root with the project venv:
    bttenv\\Scripts\\python dashboard\\server.py
Then open http://localhost:8000

Endpoints
    /                -> dashboard/index.html (and other static files in dashboard/)
    /api/summary     -> metrics, confusion matrix, SHAP, team list, example predictions
    /api/predict     -> ?home=..&away=..&week=..&day=..&kickoff=..&home_ranked=..&away_ranked=..&rivalry=..

How a new (upcoming 2026) game is turned into the model's 52 features:
    * home stadium, conference, capacity, location: from the home team's most recent home game
    * Elo ratings: each team's most recent pre-game Elo in the data
    * turnout history (prior turnout, trend, prior games, away draw lift): all 2021-2025 games,
      computed the same way as build_expanded_features.py
    * week / day / kickoff / ranked / rivalry: picked by the user in the dashboard
    * betting line and weather are not known yet -> left empty (NaN) so the pipeline's
      median imputer fills them, missing flags set to 0
"""

import json
import math
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results", "expanded_dataset_models")
TABLE = os.path.join(ROOT, "data", "processed", "modeling_table", "modeling_table.csv")
CLASSES = ["low", "medium", "high"]
PORT = 8000

# ---------- load model + data once ----------
model = joblib.load(os.path.join(RES, "final_selected_model.joblib"))
FEATURES = list(model.feature_names_in_)
meta = json.load(open(os.path.join(RES, "final_model_metadata.json")))
df = pd.read_csv(TABLE, parse_dates=["game_date"]).sort_values(["game_date", "game_id"])
df = df.reset_index(drop=True)
HOME_TEAMS = sorted(df["homeTeam"].unique())
ALL_TEAMS = sorted(set(df["homeTeam"]) | set(df["awayTeam"]))
CONFERENCES = [c.replace("homeConference_", "") for c in FEATURES if c.startswith("homeConference_")]


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def latest_elo(team):
    """Most recent known pre-game Elo for a team (home or away side)."""
    home = df[(df.homeTeam == team) & (df.homeElo_missing == 0)][["game_date", "homePregameElo"]]
    home = home.rename(columns={"homePregameElo": "elo"})
    away = df[(df.awayTeam == team) & (df.awayElo_missing == 0)].copy()
    away["elo"] = away["homePregameElo"] - away["elo_diff"]
    rows = pd.concat([home, away[["game_date", "elo"]]]).dropna().sort_values("game_date")
    return float(rows["elo"].iloc[-1]) if len(rows) else np.nan


def team_conference(team):
    last = df[df.homeTeam == team].iloc[-1]
    for c in CONFERENCES:
        if last.get("homeConference_" + c, 0) == 1:
            return c
    return "Other"


# turnout lift each away team produced on its road games (same as build_expanded_features.py)
_lift = df["turnout_rate"] - df["home_prior_turnout"]
AWAY_LIFT = _lift.groupby(df["awayTeam"]).mean()


def build_features(home, away, week=6, day="saturday", kickoff="afternoon",
                   home_ranked=0, away_ranked=0, rivalry=0):
    h = df[df.homeTeam == home]
    last = h.iloc[-1]
    row = {f: 0.0 for f in FEATURES}

    for c in FEATURES:  # conference one-hots, location, capacity copied from last home game
        if c.startswith("homeConference_"):
            row[c] = float(last[c])
    row["log_capacity"] = float(last["log_capacity"])
    row["latitude"], row["longitude"] = float(last["latitude"]), float(last["longitude"])

    away_is_fcs = away not in HOME_TEAMS
    row["away_is_fcs"] = int(away_is_fcs)
    row["is_conference_game"] = int(not away_is_fcs and team_conference(home) == team_conference(away))

    if away_is_fcs:
        row["away_travel_km"] = np.nan
    else:
        a = df[df.homeTeam == away]
        row["away_travel_km"] = haversine_km(a.latitude.median(), a.longitude.median(),
                                             row["latitude"], row["longitude"])

    he, ae = latest_elo(home), latest_elo(away)
    row["homePregameElo"] = he
    row["elo_diff"] = he - ae
    row["elo_abs_diff"] = abs(he - ae)
    row["homeElo_missing"] = int(np.isnan(he))
    row["awayElo_missing"] = int(np.isnan(ae))

    turnout = h["turnout_rate"]
    row["home_prior_turnout"] = float(turnout.mean())
    row["home_turnout_trend"] = float(turnout.tail(3).mean() - turnout.mean())
    row["home_prior_games"] = float(turnout.count())
    row["away_draw_lift_prior"] = float(AWAY_LIFT.get(away, np.nan))

    row["week"] = int(week)
    row["day_type_" + day] = 1
    row["kickoff_slot_" + kickoff] = 1
    row["is_ranked_home"] = int(home_ranked)
    row["is_ranked_opponent"] = int(away_ranked)
    row["both_ranked"] = int(home_ranked and away_ranked)
    row["is_rivalry"] = int(rivalry)
    row["is_season_opener_home"] = int(int(week) == 1)
    row["homecoming_status_unknown"] = 1

    # unknown before the game -> imputer fills the training median
    for c in ["betting_spread", "betting_spread_abs", "betting_over_under",
              "weather_temp_c", "weather_precip_mm", "weather_humidity_pct", "weather_wind_kmh"]:
        row[c] = np.nan
    row["has_precipitation"] = 0
    return pd.DataFrame([row])[FEATURES]


def predict(home, away, **opts):
    X = build_features(home, away, **opts)
    p = model.predict_proba(X)[0]
    x = X.iloc[0]
    info = {
        "home_conference": team_conference(home),
        "away_conference": "FCS" if x["away_is_fcs"] else team_conference(away),
        "home_elo": None if np.isnan(x["homePregameElo"]) else round(x["homePregameElo"]),
        "elo_diff": None if np.isnan(x["elo_diff"]) else round(x["elo_diff"]),
        "capacity": round(math.expm1(x["log_capacity"])),
        "home_prior_turnout": round(x["home_prior_turnout"] * 100, 1),
        "travel_km": None if np.isnan(x["away_travel_km"]) else round(x["away_travel_km"]),
    }
    return {"home": home, "away": away, "predicted": CLASSES[int(np.argmax(p))],
            "probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)}, "inputs": info}


def build_summary():
    test = df[df.split == "test"]
    y = test["target"].values
    proba = model.predict_proba(test[FEATURES])
    pred = proba.argmax(1)
    m = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro"),
        "recall_macro": recall_score(y, pred, average="macro"),
        "f1_macro": f1_score(y, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y, proba, multi_class="ovr"),
    }
    per_class = {
        c: {"precision": precision_score(y, pred, labels=[i], average="macro"),
            "recall": recall_score(y, pred, labels=[i], average="macro"),
            "f1": f1_score(y, pred, labels=[i], average="macro"),
            "support": int((y == i).sum())}
        for i, c in enumerate(CLASSES)
    }
    cm = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()

    shap = pd.read_csv(os.path.join(RES, "shap_importance_before_after.csv"))
    shap = shap[(shap.model == "xgboost") & (shap.stage == "after")]
    shap = shap.sort_values("mean_abs_shap", ascending=False).head(15)

    comp = pd.read_csv(os.path.join(RES, "model_comparison.csv"))
    comp = comp[(comp.version == "tuned") | (comp.model == "dummy")].copy()
    # the saved final model is the wide-search XGBoost: show its own test numbers in its row
    comp.loc[comp.model == "xgboost", ["accuracy", "f1_macro", "roc_auc_ovr"]] = \
        [m["accuracy"], m["f1_macro"], m["roc_auc_ovr"]]

    # sanity check: the server's feature builder vs. the real features of 2025 games
    sample = test.sample(8, random_state=7)
    examples = []
    for _, r in sample.iterrows():
        p = model.predict_proba(r[FEATURES].to_frame().T.astype(float))[0]
        examples.append({"date": r.game_date.strftime("%Y-%m-%d"), "home": r.homeTeam, "away": r.awayTeam,
                         "turnout": round(r.turnout_rate * 100, 1), "actual": CLASSES[int(r.target)],
                         "predicted": CLASSES[int(p.argmax())],
                         "probabilities": {c: round(float(v), 3) for c, v in zip(CLASSES, p)}})

    return {
        "model": "XGBoost (tuned, all 52 features)",
        "runner_up": meta.get("runner_up"),
        "train_seasons": "2021-2024", "test_season": "2025",
        "n_train": int((df.split == "train").sum()), "n_test": int(len(test)),
        "n_features": len(FEATURES),
        "cv_f1_macro": meta.get("final_model_cv_f1_macro"),
        "metrics": m, "saved_metrics": meta.get("final_model_test_metrics_2025"),
        "per_class": per_class, "confusion_matrix": cm, "classes": CLASSES,
        "turnout_cutoffs": [round(float(v) * 100, 1) for v in
                            df.loc[df.split == "train", "turnout_rate"].quantile([1 / 3, 2 / 3])],
        "shap": [{"feature": r.feature, "value": r.mean_abs_shap} for r in shap.itertuples()],
        "model_comparison": comp[["model", "version", "accuracy", "f1_macro", "roc_auc_ovr"]].to_dict("records"),
        "examples": examples,
        "home_teams": HOME_TEAMS, "all_teams": ALL_TEAMS,
    }


SUMMARY = build_summary()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/summary":
            return self.send_json(SUMMARY)
        if url.path == "/api/predict":
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            home, away = q.get("home"), q.get("away")
            if home not in HOME_TEAMS or away not in ALL_TEAMS or home == away:
                return self.send_json({"error": "Pick two different teams."}, 400)
            return self.send_json(predict(
                home, away,
                week=int(q.get("week", 6)),
                day=q.get("day", "saturday") if q.get("day") in ("saturday", "friday", "other_day") else "saturday",
                kickoff=q.get("kickoff", "afternoon") if q.get("kickoff") in ("midday", "afternoon", "evening", "unknown") else "afternoon",
                home_ranked=q.get("home_ranked") == "1",
                away_ranked=q.get("away_ranked") == "1",
                rivalry=q.get("rivalry") == "1",
            ))
        return super().do_GET()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Dashboard running at http://localhost:{PORT}  (Ctrl+C to stop)")
    HTTPServer(("localhost", PORT), Handler).serve_forever()
