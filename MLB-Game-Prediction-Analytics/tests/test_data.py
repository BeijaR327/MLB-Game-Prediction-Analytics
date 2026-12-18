import unittest
from src.data import normalize

def game(i,status="Final",home=3,away=1,**extras):
    return {"gamePk": i,"gameType":"R","season":"2025","officialDate":"2025-04-01",
            "status":{"abstractGameState":status},
            "teams":{"home":{"team":{"id":1,"name":"Home"},"score":home},
                     "away":{"team":{"id":2,"name":"Away"},"score":away}},**extras}

class DataTests(unittest.TestCase):
    def test_filter_and_dedupe(self):
        rows=[game(1),game(1),game(2,status="Preview"),game(3,home=2,away=2),
              game(4,resumeDate="2025-04-05"),game(4),game(5,home=0,away=4)]
        df=normalize([{"dates":[{"games":rows}]}])
        self.assertEqual(df.game_id.tolist(),[1,5])
        self.assertEqual(df.home_win.tolist(),[1,0])

if __name__=="__main__":
    unittest.main()
