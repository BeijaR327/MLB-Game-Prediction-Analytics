# Sources, data provenance and retrieval

## MLB schedule
The analysis downloads regular-season schedules for 2018–2026 from:
https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R

Source: MLB Stats API. The ingestion module requests each year independently, caches the responses, and retains completed games with valid, non-tied final scores. Known resumed/suspended games are excluded rather than assigning their future completion results to the original date.

## Retrosheet game logs
https://www.retrosheet.org/gamelogs/index.html

Annual game logs supply historical box-score statistics. Field definitions: https://www.retrosheet.org/gamelogs/glfields.txt

**Required attribution:** The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".

The pipeline maps league-specific Retrosheet team codes to MLB franchise IDs, including Oakland/Athletics; joins on date, both teams and the final score as a retrospective cross-source check; discards ambiguous keys (e.g., doubleheaders with identical scores) and known suspended/forfeited games. Final scores are join/check/outcome fields, never pregame features. Missing matches remain in the MLB schedule history but do not update the auxiliary box-score history. The pipeline fails if source coverage is below 98%.

Raw schedule JSON and game-log ZIPs are cached in `data/raw/` and intentionally not included in Git. Remove the cache to refresh historical data; source corrections may change results.

Snapshot for included figures: December 18, 2026. The 2020 season was shortened; features reset at season boundaries except partially carried Elo.
