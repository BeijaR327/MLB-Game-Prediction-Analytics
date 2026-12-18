# Baseball analytics research memo
**Subject:** What does game history add to pregame win-probability estimation?  
**Author:** Beija Richardson  
**Scope:** 2018–2025 completed MLB regular-season games

## Decision question
Can a team-level model improve the quality of pregame win-probability estimates relative to a fixed home-win rate and an Elo rating benchmark, and do simple schedule-load variables add measurable predictive signal?

## Findings
- Logistic regression was selected by 2024 validation log loss, then refit on the development period. Its 2025 Brier score was 0.24450 versus 0.24835 for the historical home-win rate and 0.24712 for Elo. The improvements (lower Brier is better) are small.
- Paired bootstrap resampling by official game date (2,000 replicates, seed 42) estimates an absolute Brier improvement of 0.00386 versus the historical home-win rate (95% percentile interval 0.00118 to 0.00649) and 0.00262 versus Elo (0.00073 to 0.00458). The intervals are conditional on this season and approximate: repeated opponents and multi-day series can induce additional dependence.
- Elo had slightly higher accuracy and ROC-AUC on the league-wide holdout. If a stakeholder values calibrated probabilities rather than binary picks, Brier score and log loss are more relevant.
- The Yankees subset contained all 162 games. Logistic regression classified 61.7% correctly compared with 58.6% for Elo, but Elo had marginally better probability scores. The subset is small and exploratory, not a claim of superior Yankees forecasting.
- Elo and trailing-10-game win rate ranked highest in validation permutation importance. Individual schedule features were near zero.
- In the 2024 validation ablation, removing rest days and games in the prior 7/14 days changed logistic-regression log loss from 0.683389 (all features) to 0.683376 (without schedule variables). That tiny difference suggests these basic proxies added no material value in this setup. It does not establish that rest or player fatigue has no effect.

## Implications for baseball staff
A modest team-strength baseline may provide context for pregame planning, but it is not a measure of individual player readiness. Separate the question of who is likely to win from why performance changes. Use pitcher workload, role, lineup availability, travel, recovery and individual exposure data to build more focused analyses; validate on held-out seasons and assess decision-relevant outcomes.

## Next research step
Develop a player-level study of short-rest and workload effects on per-pitch or per-plate-appearance performance. Define exposure before the event, consider pitcher/player-specific baselines and opponent context, and quantify uncertainty. Avoid causal or injury-prevention claims without an appropriate study design and relevant injury outcomes.

The present project uses historical team schedules and results only; it does not include motion capture, Statcast, medical information, player-level workload, or verified pregame lineups.
