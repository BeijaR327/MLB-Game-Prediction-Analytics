# Feature dictionary

All model inputs are generated using information from **strictly earlier official game dates**. Difference features are home minus away. No same-date result can affect another game's features. Team-level season histories reset each year; Elo is regressed 25% toward 1500.

| Feature | Definition | Interpretation / caveats |
|---|---|---|
| elo_home_prob | Home win probability from rolling Elo, fixed 35-point home advantage, K=20 | Opponent-adjusted historical strength proxy |
| win_pct_diff | Smoothed season wins / games difference; Beta(5,5) prior | Current record, moderated early |
| win_pct_10_diff | Last 10 completed games smoothed with Beta(2,2) | Recent results |
| run_diff_10_diff | Mean runs scored minus allowed in last 10 games | Scoring margin |
| runs_scored_10_diff | Mean runs scored over last 10 games | Offensive production |
| runs_allowed_10_diff | Mean runs allowed over last 10 games | Team run prevention, not pitching alone |
| rest_days_diff | Days since last game minus one, capped at 10; 3 on first game | Calendar rest, not individual rest |
| games_7_diff | Games in prior 7 calendar dates difference | Recent schedule density |
| games_14_diff | Games in prior 14 calendar dates difference | Longer schedule density |
| home_games_played | Prior completed games this season | Season maturity |
| away_games_played | Prior completed games this season | Season maturity |
| season_progress | Both prior game totals divided by 324 | Calendar-season approximation |
| obp_10_diff | (H+BB+HBP)/(AB+BB+HBP+SF), sums over preceding 10 matched games | On-base performance, not expected quality of contact |
| slg_10_diff | (H+2B+2×3B+3×HR)/AB, sums over preceding 10 matched games | Power/total bases per at-bat |
| pitch_kbb_10_diff | (Opponent strikeouts minus opponent walks)/(opponent AB+BB+HBP+SF+SH), preceding 10 matched games | Approximate team pitching K−BB rate; denominator excludes rare interference events |
| errors_10_diff | Mean official fielding errors in last 10 matched games | Imperfect defense proxy; not range or all defensive quality |
| relief_appearances_3_diff | Sum of max(pitchers used−1,0) in games in previous 3 dates | Aggregate pitching-usage proxy, not pitches, innings, availability, injury risk or individual fatigue |

Early-season defaults (when no historical matched box scores exist) are OBP .320, SLG .400, pitching K−BB .140, errors .55, recent relief appearances 0. They are fixed assumptions, not estimated from evaluation outcomes.

Actual score and final winner are outcome/retrospective join check fields, never model inputs. The home/away versions of the advanced metrics are exported only as explanatory pregame context in selected case reports; the model uses their differences.

## Decision-focused definitions
- **Similar-record cohort:** absolute difference between smoothed current win percentages ≤ 2.5 percentage points; at least 20 prior games for each side.
- **Expected team wins:** sum of each game's pregame team win probabilities. These are model-relative expectations and not Statcast expected wins or a causal measure.
- **Surprise:** observed outcome's pregame probability. Lower is more surprising; an individual upset is not proof of model failure.
- **Favorite reliability:** observed favorite win frequency compared with its mean predicted probability in confidence bands, reported with counts.
- **Research ablation:** compare log loss after removing a feature family and refitting the same model. Correlated features and limited samples prevent causal interpretation.
