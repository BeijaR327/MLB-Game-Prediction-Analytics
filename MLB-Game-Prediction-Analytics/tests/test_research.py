import unittest
import pandas as pd
import numpy as np
from src.retrosheet import box_features,align_boxes,BOX_FEATURES
from src.investigate import team_residuals,favorite_calibration,FULL,equal_record_mask

class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.games=pd.DataFrame([
            (1,"2025-04-01",2025,1,2,"A","B",4,2,1),
            (2,"2025-04-02",2025,1,2,"A","B",1,7,0),
            (3,"2025-04-02",2025,1,2,"A","B",5,2,1),
            (4,"2025-04-04",2025,2,1,"B","A",6,5,1)],
            columns=["game_id","date","season","home_id","away_id","home_team","away_team",
                     "home_score","away_score","home_win"])
        self.games.date=pd.to_datetime(self.games.date)
        rows=[]
        for i in (1,2,3,4):
            row={"game_id":i}
            for side in ("home","away"):
                row.update({side+"_"+k:v for k,v in
                    {"ab":30,"hits":10 if side=="home" else 6,"doubles":2,"triples":0,"hr":1,
                     "sh":0,"sf":1,"hbp":1,"bb":3,"so":7,"pitchers":4,"errors":1}.items()})
            rows.append(row)
        self.box=pd.DataFrame(rows)
    def test_prior_date_box_leakage(self):
        before=box_features(self.games,self.box)
        changed=self.box.copy()
        changed.loc[changed.game_id>=2,"home_hits"]=29
        after=box_features(self.games,changed)
        pd.testing.assert_frame_equal(before.loc[:2,BOX_FEATURES],after.loc[:2,BOX_FEATURES])
        self.assertNotAlmostEqual(float(before.loc[3,"obp_10_diff"]),float(after.loc[3,"obp_10_diff"]))
    def test_same_day_doubleheader(self):
        f=box_features(self.games,self.box)
        np.testing.assert_allclose(f.loc[1,BOX_FEATURES].astype(float),f.loc[2,BOX_FEATURES].astype(float))
        self.assertAlmostEqual(f.loc[1,"home_obp_10"],14/35)
        self.assertAlmostEqual(f.loc[1,"home_slg_10"],15/30)
        self.assertEqual(f.loc[1,"home_relief_appearances_3"],3)
    def test_join_ambiguity_is_not_guessed(self):
        logs=self.games.merge(self.box,on="game_id").drop(columns=["game_id","season","home_team","away_team","home_win"])
        logs=pd.concat([logs,logs.iloc[[0]]],ignore_index=True)
        matched,coverage=align_boxes(self.games,logs,min_coverage=0)
        self.assertEqual(len(matched),3)
        self.assertNotIn(1,matched.game_id.tolist())
        self.assertEqual(coverage["unmatched_games"],1)
    def test_expected_wins_conservation(self):
        p=np.array([.7,.55,.4,.45])
        teams=team_residuals(self.games,p)
        self.assertAlmostEqual(teams.expected_wins.sum(),len(self.games))
        self.assertEqual(teams.actual_wins.sum(),len(self.games))
        self.assertAlmostEqual(teams.residual_wins.sum(),0)
        cal=favorite_calibration(self.games,p)
        self.assertEqual(cal.games.sum(),len(self.games))
        self.assertFalse(set(FULL)&{"home_score","away_score","home_win"})
    def test_cohort_is_pregame(self):
        x=pd.DataFrame({"win_pct_diff":[.01,.01,.03],"home_games_played":[20,19,40],"away_games_played":[20,21,50]})
        self.assertEqual(equal_record_mask(x).tolist(),[True,False,False])

if __name__=="__main__":
    unittest.main()
