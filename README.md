[README.md](https://github.com/user-attachments/files/36559491/README.md)
# MLB Game Prediction Analytics
### Beyond the win–loss record: investigating the drivers and limitations of pregame win probability

**Beija Richardson | Data Science & Baseball Analytics Portfolio**

A team's record describes what happened, but does it fully describe how that team performs? This project applies a research-driven approach to Major League Baseball: use a prediction model as an investigative tool, compare underlying performance indicators, and examine where expectations diverge from outcomes.

The motivation is the same as my graduate human-motion research: an apparently similar performance outcome can conceal differences in the processes producing it. The present study applies that perspective to team baseball analytics rather than biomechanics.

| Research dataset | Evaluation sample | Cross-source verification |
|---:|---:|---:|
| **20,303 games** | **2,428 games** | **99.83% matched** |
| 2018–2026, all 30 clubs | 2026 regular season | 20,269 MLB / Retrosheet records |

## Key findings

1. **Underlying performance adds information, but the improvement is modest.** The 17-feature logistic model scored 0.6868 log loss and 0.2468 Brier on 2026 games, versus 0.6882 and 0.2475 for a record-only logistic model. The date-clustered interval for the Brier improvement versus record-only includes zero.
2. **Similar records can hide different strengths.** Among 427 matchups with close pregame smoothed winning percentages, the largest shift from the record-only probability was 11.2 percentage points. However, the expanded model did not improve aggregate accuracy or Brier score versus the record-only model in that cohort.
3. **Simple schedule-density proxies add limited predictive information.** Removing rest, previous game counts, and a recent relief-appearance proxy changed 2025 validation log loss by less than 0.000003. This argues for more specific workload data, not for dismissing player rest or recovery.
4. **Model errors are information, not failures to hide.** A forecasted favorite can lose; inspect the expected versus observed frequency across confidence bands and the underlying matchups. There is no claim of causal drivers, injury prediction, or operational readiness.

## 1. Research question and design

**Question:** Does contextual information available before a game improve win-probability estimates beyond a team's win–loss record, and where does the model remain unreliable?

| Stage | Design |
|---|---|
| Observe | Compare teams with similar records and identify surprising outcomes. |
| Investigate | Construct season strength, recent scoring, offense, team pitching, fielding and schedule features from prior games. |
| Test | Compare prediction models and feature families using chronological seasons and held-out evaluation. |
| Interpret | Examine matched-record cohorts, uncertainty, team residuals, confidence bands, and case studies. |
| Communicate | Identify what a coach or analyst could investigate next and what the model cannot establish. |

This extends the original Yankees-oriented 2025 implementation. The archived version remains available in [reports/legacy](reports/legacy); the current analysis uses newly sourced 2026 games for evaluation after the earlier 2025 results were reviewed.

## 2. What information matters?

Compare the same regularized logistic estimator across six feature sets. The offense and pitching extensions are **alternative** additions to the schedule/history model; the all-feature set contains both plus the fielding proxy.

![Feature-set experiments on validation and evaluation seasons](reports/research/feature_experiments.png)

A separate validation-only ablation removes one feature family at a time. The 2025 evidence suggests season strength and the additional offense/pitching/fielding rates matter more than the simple calendar/usage proxies, conditional on the chosen model.

![Grouped validation ablation](reports/research/group_ablation.png)

| 2025 validation experiment | Change in log loss when removed |
|---|---:|
| Season strength | +0.002568 |
| Extra offense, pitching, fielding rates | +0.001781 |
| Recent form | +0.000406 |
| Schedule / relief usage | −0.000002 |

Positive values indicate worse prediction without that family; effects are not causal and may depend on correlated features.

## 3. How well does the model predict?

Logistic regression, random forest and histogram gradient boosting were trained on 2018–2024. Logistic regression gave the lowest 2025 validation log loss and was refit on data through 2025. The 2026 evaluation uses fixed model parameters while updating team histories with earlier-date outcomes.

| 2026 evaluation (2,428 games) | Accuracy ↑ | ROC-AUC ↑ | Brier ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|
| Historical home-win rate | 52.9% | 0.5000 | 0.2492 | 0.6915 |
| Record-only logistic | 54.5% | 0.5512 | 0.2475 | 0.6882 |
| Fixed Elo | 53.9% | 0.5522 | 0.2506 | 0.6952 |
| Schedule/history logistic | **54.8%** | 0.5522 | 0.2473 | 0.6876 |
| Extended logistic | 54.7% | **0.5557** | **0.2468** | **0.6868** |

![Model comparison](reports/research/model_comparison.png)

The extended model led on both probability scores and ROC-AUC, but not on binary accuracy. Paired date-cluster bootstrap (2,000 replicates) estimated its improvement in Brier versus schedule/history at 0.000441 (95% percentile interval −0.000412 to 0.001262). Improvement is uncertain relative to this stronger baseline.

## 4. Similar-record teams: the investigative case study

The cohort contains 427 games in which both teams had played at least 20 previous games and their smoothed winning percentages differed by no more than 2.5 percentage points.

- Record-only accuracy: **53.4%**, Brier 0.2494.
- Extended-model accuracy: **53.4%**, Brier 0.2501.
- Maximum difference in predicted home win probability: **11.2 percentage points**.

**Largest probability shift (an exploratory, post-evaluation selected example): Washington Nationals vs. New York Mets, September 25, 2026.**

| Before the game | Washington (home) | New York (away) |
|---|---:|---:|
| Prior games | 159 | 159 |
| Last-10 OBP | .296 | .320 |
| Last-10 SLG | .372 | .361 |
| Last-10 pitching K−BB proxy | 10.7% | 19.5% |
| Prior 3 dates relief appearances | 8 | 8 |

Washington entered with a 1.18-point advantage in smoothed seasonal win percentage. The record-only model assigned Washington a 54.0% win chance; the expanded model assigned 42.7%. Washington actually won 7–6.

**Interpretation:** the two models saw the matchup differently, but the richer model's favorite did not win this game. The group-level results likewise do not support claiming better prediction in close-record matchups. Use such divergences to prioritize additional scouting and player-level investigation, not to make causal conclusions.

[All selected similar-record examples](reports/research/similar_record_examples.csv)

## 5. Reliability and unexpected outcomes

A probability is not a guarantee. Compare actual favorite win rates with the average probability assigned to favorites at different confidence levels.

![Favorite reliability and sample size](reports/research/favorite_reliability.png)

The 60–65% favorite band contained 378 games, with a mean prediction of 62.1% and observed favorite win rate of 58.2%. High-confidence groups were much smaller. The error analysis also compares calendar-density and recent relief-use cohorts, with explicit sample sizes.

[Confidence bands](reports/research/favorite_reliability.csv) · [Error cohorts](reports/research/error_cohorts.csv) · [Selected surprises](reports/research/unexpected_outcomes.csv)

## 6. Team expectations and Yankees case study

Expected team wins are the sum of pregame probabilities for eligible games; differences from actual wins are model-relative residuals, not luck estimates.

![Teams with largest outcome-versus-expectation gaps](reports/research/team_expected_wins.png)

The Yankees won 93 of 161 eligible games in 2026, compared with 90.0 expected wins from the expanded model. The model had 50.9% classification accuracy in this subset, below the record-only model's 54.0%. One Yankees game was excluded by the study's eligibility rules; this is not a full official standings record.

The largest Yankees surprise in this model: a 3–2 loss to the Athletics on April 8, despite a 66.8% pregame win probability. That result had a 33.2% predicted probability, so it is not inherently evidence of a broken model. The case file captures only known pregame team context and the actual score.

[All 30 teams](reports/research/team_expected_wins.csv) · [Yankees case study](reports/research/yankees_case_study.csv) · [Baseball operations research memo](reports/research/research_memo.md)

## 7. Data, leakage safeguards and methods

- MLB Stats API regular-season schedule data, independently linked to Retrosheet annual game logs on date, team IDs and final score; same-score ambiguous keys and missing auxiliary rows are not guessed.
- 20,269 box-score matches out of 20,303 eligible MLB games (99.83%); 34 unmatched games remain eligible for schedule/history and outcome evaluation, with their auxiliary history entries omitted.
- 17 pregame features: Elo, smoothed team winning rates, recent runs, calendar rest and density, OBP, SLG, approximate team pitching K−BB rate, errors, and a recent relief-appearance count. [Feature definitions](data/feature_dictionary.md).
- Same-date games use one prior-date snapshot. Current or future scores, box statistics and outcome fields never enter the predictors. Known suspended/resumed games are excluded; sources are historical snapshots, not verified timestamped pregame archives.
- Chronological split: 2018–2024 training (15,449), 2025 validation (2,426), 2026 evaluation (2,428). Candidate selection is based on validation log loss. Evaluation-only subgroup and case selection is labeled exploratory.
- Model performance evaluated by accuracy, ROC-AUC, Brier score and log loss. Reliability assessed via confidence bins, and Brier differences via paired date-cluster bootstrap. Dates alone may not capture multi-day series dependence.
- See [data provenance](data/README.md), [full exact metrics](reports/research/research_metrics.json), and the [research notebook](notebooks/01_research_walkthrough.ipynb).

## 8. Run it yourself

Python 3.11/3.12; internet required for the first data download.

```bash
git clone https://github.com/BeijaR327/MLB-Game-Prediction-Analytics.git
cd MLB-Game-Prediction-Analytics
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.investigate
```

The first run downloads nine seasons of schedule JSON and game-log ZIPs to `data/raw/`, which is ignored by Git. Later runs reuse the cache. The script rebuilds all research tables, metrics and figures in `reports/research/`; this README and the research memo reflect the included snapshot and should be reviewed after a data refresh. For the earlier schedule-only study, run `python -m src.train`. Its output is stored under `reports/legacy/`.

## 9. What this means for baseball operations

The model may support matchup context, exploratory scouting questions, and assessment of performance relative to a benchmark. It does not estimate the impact of changing a lineup or resting an athlete. Starting pitchers' actual pregame availability, player-level Statcast, bullpen pitch counts, travel, ballparks, handedness and individual readiness are not captured. Team run prevention blends pitching, defense and environment. The correct next step is a targeted, separately validated decision study rather than claiming that this model explains individual performance or prevents injury.

## Sources and acknowledgments

- [MLB Stats API](https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R) — schedule and results.
- [Retrosheet game logs](https://www.retrosheet.org/gamelogs/index.html) and [field guide](https://www.retrosheet.org/gamelogs/glfields.txt) — historical game box scores.
- [SABR: Matchup Probabilities in Major League Baseball](https://sabr.org/journal/article/matchup-probabilities-in-major-league-baseball/) — historical win-rate probability research background.
- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) — rationale for probability scoring and calibration diagnostics.
- [MLB: Expected weighted on-base average](https://www.mlb.com/glossary/statcast/expected-woba) — background on examining performance beyond observed outcomes; xwOBA is not an input to this project.

**The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".**

This is independent portfolio research, not an affiliation with MLB or Retrosheet, and not a betting or injury-risk tool.
