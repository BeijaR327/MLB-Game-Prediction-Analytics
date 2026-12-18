"""Fetch and normalize public MLB schedule responses; no raw data is committed."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
API = "https://statsapi.mlb.com/api/v1/schedule"

def fetch(seasons, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    payloads = []
    for year in seasons:
        path = cache / f"mlbgames_{year}.json"
        if not path.exists():
            url = API + "?" + urlencode({"sportId": 1, "season": year, "gameType": "R"})
            with urlopen(Request(url, headers={"User-Agent": "MLB research portfolio"}), timeout=90) as r:
                payload = json.load(r)
            if not payload.get("dates"):
                raise ValueError(f"No dates returned for {year}")
            path.write_text(json.dumps(payload), encoding="utf-8")
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    return payloads

def normalize(payloads):
    raw = [g for p in payloads for d in p["dates"] for g in d["games"]]
    suspended = {g["gamePk"] for g in raw if any(k in g for k in
                  ("resumeDate", "resumeGameDate", "resumedFrom", "resumedFromDate"))}
    by_id = {}
    for g in raw:
        if (g["gameType"] != "R" or g["gamePk"] in suspended
                or g["status"]["abstractGameState"] != "Final"):
            continue
        h, a = g["teams"]["home"], g["teams"]["away"]
        hs, aws = h.get("score"), a.get("score")
        if hs is None or aws is None or hs == aws or g.get("isTie", False):
            continue
        by_id[g["gamePk"]] = {"game_id": g["gamePk"], "date": g["officialDate"],
            "season": int(g["season"]), "home_id": int(h["team"]["id"]),
            "away_id": int(a["team"]["id"]), "home_team": h["team"]["name"],
            "away_team": a["team"]["name"], "home_score": int(hs), "away_score": int(aws),
            "home_win": int(hs > aws)}
    df = pd.DataFrame(by_id.values())
    if df.empty:
        raise ValueError("No eligible completed games")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "game_id"]).reset_index(drop=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2018)
    parser.add_argument("--end", type=int, default=2025)
    parser.add_argument("--cache", type=Path, default=ROOT/"data"/"raw")
    args = parser.parse_args()
    df = normalize(fetch(range(args.start, args.end + 1), args.cache))
    print(df.groupby("season").size().to_string())
