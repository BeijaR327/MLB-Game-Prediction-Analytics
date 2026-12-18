"""Walk forward by official game date; no scores or same-date results enter X."""
from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

FEATURES = ["elo_home_prob", "win_pct_diff", "win_pct_10_diff",
            "run_diff_10_diff", "runs_scored_10_diff", "runs_allowed_10_diff",
            "rest_days_diff", "games_7_diff", "games_14_diff",
            "home_games_played", "away_games_played", "season_progress"]

@dataclass
class Team:
    elo: float = 1500.
    games: list = field(default_factory=list)

    def snapshot(self, date):
        games = self.games
        recent = games[-10:]
        prior = games[-1][0] if games else None
        rest = min(max((date-prior).days-1, 0), 10) if prior is not None else 3
        # Beta(5,5) smoothing avoids extreme win rates in April.
        return {"win_pct": (5 + sum(g[1] for g in games))/(10 + len(games)),
                "win_pct_10": (2 + sum(g[1] for g in recent))/(4 + len(recent)),
                "run_diff_10": np.mean([g[2]-g[3] for g in recent]) if recent else 0.,
                "runs_scored_10": np.mean([g[2] for g in recent]) if recent else 4.5,
                "runs_allowed_10": np.mean([g[3] for g in recent]) if recent else 4.5,
                "rest_days": rest,
                "games_7": sum(0 < (date-g[0]).days <= 7 for g in games),
                "games_14": sum(0 < (date-g[0]).days <= 14 for g in games),
                "games_played": len(games)}

def features(games):
    teams = defaultdict(Team)
    rows = []
    last_season = None
    for date, group in games.sort_values(["date", "game_id"]).groupby("date", sort=True):
        season = int(group.iloc[0]["season"])
        if season != last_season:
            for team in teams.values():
                team.elo = 1500 + .75*(team.elo-1500)
                team.games.clear()
            last_season = season
        # Snapshot once for the whole date, then update from completed results.
        ids = set(group.home_id) | set(group.away_id)
        snapshots = {tid: teams[tid].snapshot(date) for tid in ids}
        old_elo = {tid: teams[tid].elo for tid in ids}
        updates = defaultdict(float)
        for row in group.itertuples(index=False):
            h, a = row.home_id, row.away_id
            hs, aws = snapshots[h], snapshots[a]
            # Fixed 35-point home advantage; parameters are not fit on test.
            p = 1/(1+10**((old_elo[a]-old_elo[h]-35)/400))
            x = {"elo_home_prob": p, **{key+"_diff": hs[key]-aws[key] for key in
                 ("win_pct", "win_pct_10", "run_diff_10", "runs_scored_10",
                  "runs_allowed_10", "rest_days", "games_7", "games_14")},
                 "home_games_played": hs["games_played"],
                 "away_games_played": aws["games_played"],
                 "season_progress": (hs["games_played"]+aws["games_played"])/324}
            rows.append({"game_id": row.game_id, "date": date, "season": season,
                         "home_team": row.home_team, "away_team": row.away_team,
                         "home_id": h, "away_id": a, "home_win": row.home_win, **x})
            delta = 20*(row.home_win-p)
            updates[h] += delta
            updates[a] -= delta
        for row in group.itertuples(index=False):
            teams[row.home_id].games.append((date, row.home_win, row.home_score, row.away_score))
            teams[row.away_id].games.append((date, 1-row.home_win, row.away_score, row.home_score))
        for tid, delta in updates.items():
            teams[tid].elo += delta
    return pd.DataFrame(rows)
