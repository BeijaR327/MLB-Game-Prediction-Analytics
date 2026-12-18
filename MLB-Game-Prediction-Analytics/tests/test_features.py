import unittest
import pandas as pd
import numpy as np
from src.features import features, FEATURES

class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.games=pd.DataFrame([
            (1,"2025-04-01",2025,1,2,"A","B",4,2,1),
            (2,"2025-04-02",2025,1,2,"A","B",1,7,0),
            (3,"2025-04-02",2025,1,2,"A","B",5,2,1),
            (4,"2025-04-04",2025,2,1,"B","A",6,5,1)],
            columns=["game_id","date","season","home_id","away_id","home_team","away_team",
                     "home_score","away_score","home_win"])
        self.games.date=pd.to_datetime(self.games.date)
    def test_same_date_snapshot(self):
        f=features(self.games)
        np.testing.assert_allclose(f.loc[1,FEATURES].astype(float),f.loc[2,FEATURES].astype(float))
    def test_future_and_current_score_mutation(self):
        before=features(self.games)
        modified=self.games.copy()
        modified.loc[1:,["home_score","away_score","home_win"]]=[100,0,1]
        after=features(modified)
        pd.testing.assert_frame_equal(before.loc[:2,FEATURES],after.loc[:2,FEATURES])
    def test_no_outcome_fields(self):
        self.assertFalse({"home_score","away_score","home_win"} & set(FEATURES))
    def test_rest_interval(self):
        f=features(self.games)
        self.assertEqual(f.loc[3,"home_games_played"],3)
        self.assertEqual(f.loc[3,"away_games_played"],3)
        self.assertEqual(f.loc[1,"home_games_played"],1)

if __name__=="__main__":
    unittest.main()
