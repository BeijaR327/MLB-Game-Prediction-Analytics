"""Retrosheet historical game logs and pregame box-score features."""
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import pandas as pd

RETRO_URL="https://www.retrosheet.org/gamelogs/gl{year}.zip"
TEAM_IDS={
    'ANA':108,'ARI':109,'ATL':144,'BAL':110,'BOS':111,'CHA':145,
    'CHN':112,'CIN':113,'CLE':114,'COL':115,'DET':116,'HOU':117,
    'KCA':118,'LAN':119,'MIA':146,'MIL':158,'MIN':142,'NYA':147,
    'NYN':121,'OAK':133,'ATH':133,'PHI':143,'PIT':134,'SDN':135,
    'SEA':136,'SFN':137,'SLN':138,'TBA':139,'TEX':140,'TOR':141,'WAS':120}
BOX_NAMES=["obp_10","slg_10","pitch_kbb_10","errors_10","relief_appearances_3"]
BOX_FEATURES=[x+"_diff" for x in BOX_NAMES]
MATCH_KEYS=["date","home_id","away_id","home_score","away_score"]

def read_logs(seasons,cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    records=[]
    for year in seasons:
        path=cache/f"retro_{year}.zip"
        if not path.exists():
            with urlopen(Request(RETRO_URL.format(year=year),headers={"User-Agent":"MLB research portfolio"}),timeout=90) as response:
                path.write_bytes(response.read())
        with ZipFile(path) as archive:
            member=next(n for n in archive.namelist() if n.lower().endswith(".txt"))
            df=pd.read_csv(archive.open(member),header=None,low_memory=False)
        if df.shape[1]!=161:
            raise ValueError(f"Unexpected game log schema ({year}): {df.shape[1]} fields")
        # Retrosheet indexes below are zero-based versions of the documented fields.
        df=df[df[13].isna() & df[14].isna() & (df[9]!=df[10])].copy()
        if not (set(df[3]) | set(df[6])) <= set(TEAM_IDS):
            raise ValueError(f"Unmapped Retrosheet team code in {year}")
        for row in df.itertuples(index=False,name=None):
            record={"date":pd.to_datetime(str(row[0]),format="%Y%m%d"),
                    "home_id":TEAM_IDS[row[6]],"away_id":TEAM_IDS[row[3]],
                    "home_score":int(row[10]),"away_score":int(row[9])}
            # Offense fields begin at 22 (visitor) / 50 (home); pitchers used and errors are separate.
            for side,off,pitchers,errors in (("away",21,38,45),("home",49,66,73)):
                for field,offset in (("ab",0),("hits",1),("doubles",2),("triples",3),("hr",4),
                         ("sh",6),("sf",7),("hbp",8),("bb",9),("so",11)):
                    record[f"{side}_{field}"]=row[off+offset]
                record[f"{side}_pitchers"]=row[pitchers]
                record[f"{side}_errors"]=row[errors]
            records.append(record)
    return pd.DataFrame(records)

def align_boxes(games,logs,min_coverage=.98):
    """Final score is ONLY a retrospective join check, never a model input."""
    # Identical-score doubleheaders are ambiguous without a shared game number.
    # Exclude all ambiguous keys from the box-score join, but retain schedule games.
    unique=logs.loc[~logs.duplicated(MATCH_KEYS,keep=False)]
    left=games.loc[~games.duplicated(MATCH_KEYS,keep=False),["game_id",*MATCH_KEYS]]
    joined=left.merge(unique,on=MATCH_KEYS,how="inner",validate="one_to_one")
    stat_cols=[c for c in joined if c.startswith(("home_","away_")) and c not in MATCH_KEYS]
    joined=joined.dropna(subset=stat_cols)
    coverage=len(joined)/len(games)
    if coverage < min_coverage:
        raise ValueError(f"Only {coverage:.1%} of MLB games matched: investigate before continuing")
    return joined[["game_id",*stat_cols]],{"matched_games":len(joined),"eligible_mlb_games":len(games),
              "match_rate":coverage,"unmatched_games":len(games)-len(joined)}

def snapshot(history,date):
    recent=[g for g in history if g["date"]<date][-10:]
    if recent:
        summed={k:sum(g[k] for g in recent) for k in
                ("ab","hits","doubles","triples","hr","sf","hbp","bb","pitch_so","pitch_bb","pitch_pa","errors")}
        s=summed;obp=(s["hits"]+s["bb"]+s["hbp"])/(s["ab"]+s["bb"]+s["hbp"]+s["sf"])
        slg=(s["hits"]+s["doubles"]+2*s["triples"]+3*s["hr"])/s["ab"]
        kbb=(s["pitch_so"]-s["pitch_bb"])/s["pitch_pa"]
        errs=s["errors"]/len(recent)
    else:
        obp,slg,kbb,errs=.320,.400,.140,.55
    relief=sum(g["relief"] for g in history if 0<(date-g["date"]).days<=3)
    return dict(zip(BOX_NAMES,(obp,slg,kbb,errs,relief)))

def box_features(games,box):
    """For each game, aggregate PRIOR DATE box scores. Current-date results never leak."""
    data=games.merge(box,on="game_id",how="left",validate="one_to_one")
    history=defaultdict(list); result=[]; last_season=None
    for date,group in data.sort_values(["date","game_id"]).groupby("date",sort=True):
        season=int(group.iloc[0].season)
        if last_season!=season:
            history.clear();last_season=season
        ids=set(group.home_id)|set(group.away_id)
        snaps={i:snapshot(history[i],date) for i in ids}
        for r in group.itertuples(index=False):
            h,a=snaps[r.home_id],snaps[r.away_id]
            result.append({"game_id":r.game_id,
                **{n+"_diff":h[n]-a[n] for n in BOX_NAMES},
                **{"home_"+n:h[n] for n in BOX_NAMES},
                **{"away_"+n:a[n] for n in BOX_NAMES}})
        for r in group.itertuples(index=False):
            if pd.isna(r.home_ab):
                continue
            for side,other in (("home","away"),("away","home")):
                def v(key): return float(getattr(r,side+"_"+key))
                def o(key): return float(getattr(r,other+"_"+key))
                record={k:v(k) for k in ("ab","hits","doubles","triples","hr","sf","hbp","bb","errors")}
                record.update(date=date,pitch_so=o("so"),pitch_bb=o("bb"),
                    pitch_pa=o("ab")+o("bb")+o("hbp")+o("sf")+o("sh"),
                    relief=max(v("pitchers")-1,0))
                history[getattr(r,side+"_id")].append(record)
    return pd.DataFrame(result)
