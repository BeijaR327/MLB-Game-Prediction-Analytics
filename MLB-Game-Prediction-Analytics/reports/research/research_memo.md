# Baseball Operations Research Brief
**MLB Game Prediction Analytics • Beija Richardson**  
**Data snapshot:** December 18, 2026  
**Decision question:** What can team-level pregame performance tell us beyond the win–loss record, and when should we avoid relying on those estimates?

## Executive takeaway
The expanded model produced slightly better league-wide probability scores in the 2026 evaluation but did not consistently improve on simpler models. Similar-record teams generated meaningful forecast differences, yet their aggregate predictability did not improve. This suggests more information can change a model's assessment without guaranteeing better decisions. Use differences to formulate scouting questions, not to assert that a team or player should change strategy.

## Evidence

| Research question | Result | Suggested analytical response |
|---|---|---|
| Does additional context improve forecasts? | Extended logistic Brier 0.24682 vs 0.24752 record-only and 0.24727 schedule/history. Paired bootstrap intervals versus both include zero. | Treat the gain as small and uncertain. Compare against simpler baselines before deployment. |
| Do similar team records conceal differences? | 427 comparable matchups; maximum forecast gap 11.2 pp; extended Brier 0.25009 vs 0.24939 record-only. | Investigate model disagreements, but do not assume the richer model is more reliable for closely matched teams. |
| Is calendar/relief usage useful? | Removing those inputs changed validation log loss by −0.000002. | Seek actual bullpen pitch counts, innings, availability, travel and player-level exposure rather than broad calendar counts. |
| Are probabilities reliable? | The 60–65% favorite group won 58.2% of 378 games vs predicted 62.1%. | Present probabilities with uncertainty; monitor future calibration by season and context. |
| Do some teams deviate from the model? | Milwaukee +10.30 wins, Athletics −10.01 on eligible games. | Investigate repeated residuals alongside roster, park and matchup information; never label residuals as luck or managerial impact. |

## A real investigative example: Nationals vs Mets

September 25, 2026; Washington hosted New York. Both had 159 prior games; smoothed season win rates differed by 1.18 percentage points. Washington's trailing 10 OBP was .296 vs .320 for the Mets, SLG .372 vs .361, and pitching K−BB proxy 10.7% vs 19.5%. Both had eight prior-three-date relief appearances.

The record-only model gave Washington 54.0% win probability; the extended model gave 42.7%, a difference of 11.2 points. The Nationals won 7–6. This was the largest prediction difference within the similar-record cohort, selected retrospectively for illustration.

**Next question for scouting:** Why did the expanded model's view differ? Verify actual starting pitchers, lineups, platoon matchups, park and pitching workload, then evaluate repeated cases rather than diagnosing a game from team summaries. The current model cannot establish why Washington won.

## Yankees: investigate unexpected outcomes instead of treating them as failures

The model expected 90.0 Yankees wins across 161 eligible 2026 games; 93 occurred. Classification accuracy was 50.9% for the expanded model versus 54.0% for the record-only baseline. This is a descriptive, single-team subset; no separate model was tuned on Yankees performance.

On April 8, the Yankees hosted the Athletics with a 66.8% predicted win chance; they lost 2–3. Before the game, trailing OBP was .335 vs .296, SLG .389 vs .361, pitching K−BB proxy 19.9% vs 2.0%, and prior three-date relief appearances 7 vs 9. An upset is plausible at a 33.2% predicted probability. It cannot identify the reason for defeat or the causal influence of pitching usage.

## Stakeholder follow-up

| Audience | What the report can support | What additional evidence is needed |
|---|---|---|
| Manager | Matchup context, areas for advance-scout review | Confirmed lineups, starting pitcher, batter-pitcher matchups, park/weather |
| Pitching coach | Recent team K−BB and relief usage context | Individual pitcher availability, pitch counts and recovery |
| Hitting coach | Recent OBP/SLG differences and offensive trend review | Pitch-type/platoon splits, quality of contact, player-level data |
| Player development | Identify questions requiring a focused player-level study | Individual exposure, longitudinal performance, video or sensor data |
| R&D | Baseline comparisons, error cohorts, model monitoring | New seasons, prospectively archived features, series-clustered uncertainty |

## Research limitations
Outcome probability, athlete biomechanics, and causal impact are distinct concepts. Historical team box scores cannot estimate injury risk, individual fatigue or an intervention effect. The model lacks pregame personnel, venues and player-level data. It uses official dates and excludes known suspended/resumed games; it does not reconstruct exact pregame timestamps. Early-season defaults, a shortened 2020 season, 34 unmatched auxiliary games and date-level bootstrap dependence assumptions are additional limitations.

See the [feature dictionary](../../data/feature_dictionary.md) and [exact metrics](research_metrics.json).

The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
