"""Research-driven extension: 2018–24 fit, 2025 model selection, 2026 evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss,brier_score_loss
from src.data import ROOT,fetch,normalize
from src.features import features,FEATURES
from src.retrosheet import read_logs,align_boxes,box_features,BOX_FEATURES
from src.train import candidates,metrics,paired_brier_ci

FULL=FEATURES+BOX_FEATURES
FEATURE_GROUPS={
    "Record only":["win_pct_diff"],
    "Record + Elo":["win_pct_diff","elo_home_prob"],
    "Schedule/history":FEATURES,
    "Plus offense":FEATURES+["obp_10_diff","slg_10_diff"],
    "Plus pitching":FEATURES+["pitch_kbb_10_diff","relief_appearances_3_diff"],
    "All features":FULL}
GROUP_ABLATIONS={
    "Remove season strength":["elo_home_prob","win_pct_diff"],
    "Remove recent form":["win_pct_10_diff","run_diff_10_diff","runs_scored_10_diff","runs_allowed_10_diff"],
    "Remove schedule/load":["rest_days_diff","games_7_diff","games_14_diff","relief_appearances_3_diff"],
    "Remove offense/pitching/defense box rates":["obp_10_diff","slg_10_diff","pitch_kbb_10_diff","errors_10_diff"]}
def logistic(): return candidates()["Logistic regression"]

def safe_metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    out={"n":int(len(y)),"accuracy":float(np.mean((p>=.5)==y)),
         "brier":float(brier_score_loss(y,p)),
         "log_loss":float(log_loss(y,p,labels=[0,1])),
         "mean_probability":float(p.mean()),"observed_rate":float(y.mean())}
    if len(np.unique(y))>1:out["roc_auc"]=metrics(y,p)["roc_auc"]
    else:out["roc_auc"]=None
    return out

def favorite_calibration(test,p):
    f=np.maximum(p,1-p); actual=np.where(p>=.5,test.home_win,1-test.home_win)
    rows=[]
    for lo,hi in zip([.5,.55,.60,.65,.70],[.55,.60,.65,.70,1.01]):
        mask=(f>=lo)&(f<hi)
        if mask.any():
            rows.append({"band":f"{lo:.0%}–{min(hi,1):.0%}","games":int(mask.sum()),
                         "expected":float(f[mask].mean()),"observed":float(actual[mask].mean()),
                         "upsets":int((1-actual[mask]).sum())})
    return pd.DataFrame(rows)

def team_residuals(test,p):
    a=pd.DataFrame({"team_id":test.home_id,"team":test.home_team,"win":test.home_win,"expected":p})
    b=pd.DataFrame({"team_id":test.away_id,"team":test.away_team,"win":1-test.home_win,"expected":1-p})
    t=pd.concat([a,b],ignore_index=True)
    t["squared_error"]=(t.win-t.expected)**2
    out=t.groupby(["team_id","team"],as_index=False).agg(games=("win","size"),actual_wins=("win","sum"),
         expected_wins=("expected","sum"),brier=("squared_error","mean"))
    out["residual_wins"]=out.actual_wins-out.expected_wins
    return out.sort_values("residual_wins",ascending=False)

def equal_record_mask(test):
    return ((test.win_pct_diff.abs()<=.025)&(test.home_games_played>=20)&(test.away_games_played>=20)).to_numpy()

def case_rows(test,p,record_p,mask,order,n):
    t=test.copy()
    t["model_home_prob"]=p;t["record_only_home_prob"]=record_p
    t["realized_prob"]=np.where(t.home_win==1,p,1-p)
    t["model_record_gap"]=np.abs(p-record_p)
    fields=["game_id","date","home_team","away_team","home_score","away_score","home_win",
              "home_games_played","away_games_played","win_pct_diff","elo_home_prob","win_pct_10_diff",
              "home_obp_10","away_obp_10","home_slg_10","away_slg_10","home_pitch_kbb_10","away_pitch_kbb_10",
              "home_relief_appearances_3","away_relief_appearances_3",
              "rest_days_diff","games_7_diff","model_home_prob","record_only_home_prob","realized_prob","model_record_gap"]
    return t.loc[mask,fields].sort_values(order,ascending=order=="realized_prob").head(n)

def run(cache,reports):
    reports.mkdir(parents=True,exist_ok=True)
    games=normalize(fetch(range(2018,2027),cache))
    logs=read_logs(range(2018,2027),cache)
    boxes,coverage=align_boxes(games,logs)
    fs=features(games).merge(box_features(games,boxes),on="game_id",validate="one_to_one")
    fs=fs.merge(games[["game_id","home_score","away_score"]],on="game_id",validate="one_to_one")
    if not np.isfinite(fs[FULL].to_numpy()).all():raise ValueError("Non-finite feature values")
    if not set(FULL).isdisjoint(["home_score","away_score","home_win"]):raise ValueError("Outcome field selected")
    train=fs[fs.season<=2024].copy();val=fs[fs.season==2025].copy();test=fs[fs.season==2026].copy()
    if not len(train) or not len(val) or not len(test):raise ValueError("Missing season split")
    dev=pd.concat([train,val])
    # Three candidate algorithms with the same feature set; use validation log loss only.
    validation={};fit={}
    for name,model in candidates().items():
        model.fit(train[FULL],train.home_win)
        validation[name]=metrics(val.home_win,model.predict_proba(val[FULL])[:,1]);fit[name]=model
    winner=min(validation,key=lambda n:validation[n]["log_loss"])
    chosen=candidates()[winner].fit(dev[FULL],dev.home_win)
    p=chosen.predict_proba(test[FULL])[:,1]
    # Fixed nested feature experiments: logistic regression across all feature sets.
    feature_rows=[]
    ref_probs={}
    for name,cols in FEATURE_GROUPS.items():
        m=logistic().fit(train[cols],train.home_win);v=m.predict_proba(val[cols])[:,1]
        m=logistic().fit(dev[cols],dev.home_win);q=m.predict_proba(test[cols])[:,1]
        ref_probs[name]=q
        feature_rows.append({"feature_set":name,"n_features":len(cols),"validation_log_loss":float(log_loss(val.home_win,v)),
                          "test_log_loss":float(log_loss(test.home_win,q)),
                          "test_brier":float(brier_score_loss(test.home_win,q))})
    feature_table=pd.DataFrame(feature_rows);feature_table.to_csv(reports/"feature_experiments.csv",index=False)
    preds={"Historical home rate":np.full(len(test),dev.home_win.mean()),
           "Record only":ref_probs["Record only"],"Elo":test.elo_home_prob.to_numpy(),
           "Schedule/history":ref_probs["Schedule/history"],"Extended "+winner:p}
    test_metrics={name:metrics(test.home_win,q) for name,q in preds.items()}
    intervals={name:paired_brier_ci(test,p,q) for name,q in preds.items() if name!="Extended "+winner}
    # Remove one family at a time on validation only, refitting the same selected estimator.
    ablations=[]
    full_val=validation[winner]["log_loss"]
    for label,drop in GROUP_ABLATIONS.items():
        cols=[c for c in FULL if c not in drop]
        m=candidates()[winner].fit(train[cols],train.home_win)
        loss=float(log_loss(val.home_win,m.predict_proba(val[cols])[:,1]))
        ablations.append({"removed_group":label,"validation_log_loss":loss,"delta_vs_full":loss-full_val})
    ablation=pd.DataFrame(ablations);ablation.to_csv(reports/"group_ablation.csv",index=False)
    equal=equal_record_mask(test)
    ny=((test.home_id==147)|(test.away_id==147)).to_numpy()
    cases=case_rows(test,p,ref_probs["Record only"],equal,"model_record_gap",8)
    cases.to_csv(reports/"similar_record_examples.csv",index=False,date_format="%Y-%m-%d")
    surprises=case_rows(test,p,ref_probs["Record only"],np.ones(len(test),dtype=bool),"realized_prob",10)
    surprises.to_csv(reports/"unexpected_outcomes.csv",index=False,date_format="%Y-%m-%d")
    ny_cases=case_rows(test,p,ref_probs["Record only"],ny,"realized_prob",8)
    ny_cases.to_csv(reports/"yankees_case_study.csv",index=False,date_format="%Y-%m-%d")
    ny_home=test.home_id.to_numpy()[ny]==147;ny_y=np.where(ny_home,test.home_win.to_numpy()[ny],1-test.home_win.to_numpy()[ny])
    ny_p=np.where(ny_home,p[ny],1-p[ny])
    yankees={name:metrics(ny_y,np.where(ny_home,q[ny],1-q[ny])) for name,q in preds.items()}
    team=team_residuals(test,p);team.to_csv(reports/"team_expected_wins.csv",index=False)
    confidence=favorite_calibration(test,p);confidence.to_csv(reports/"favorite_reliability.csv",index=False)
    group_masks={"All games":np.ones(len(test),dtype=bool),"Similar records (≤2.5 pp, ≥20 prior games)":equal,
        "Home favorite":p>=.5,"Away favorite":p<.5,
        "Home played ≥2 more games in prior 7 dates":(test.games_7_diff>=2).to_numpy(),
        "Away played ≥2 more games in prior 7 dates":(test.games_7_diff<=-2).to_numpy(),
        "Similar schedule density (difference ≤1)":(test.games_7_diff.abs()<=1).to_numpy(),
        "Home had ≥3 more relief appearances in prior 3 dates":(test.relief_appearances_3_diff>=3).to_numpy(),
        "Away had ≥3 more relief appearances in prior 3 dates":(test.relief_appearances_3_diff<=-3).to_numpy(),
        "Similar relief usage (difference ≤2)":(test.relief_appearances_3_diff.abs()<=2).to_numpy()}
    group_rows=[]
    for title,mask in group_masks.items():
        if mask.any():
            group_rows.append({"cohort":title,**safe_metrics(test.home_win.to_numpy()[mask],p[mask]),
                          "record_only_brier":float(brier_score_loss(test.home_win.to_numpy()[mask],preds["Record only"][mask]))})
    groups=pd.DataFrame(group_rows);groups.to_csv(reports/"error_cohorts.csv",index=False)
    summary={"games_total":len(fs),"season_counts":{str(k):int(v) for k,v in fs.groupby("season").size().items()},
              "source_matching":coverage,"features":FULL,"train_games":len(train),"validation_games":len(val),
              "test_games":len(test),"selected_model":winner,"validation":validation,"test":test_metrics,
              "brier_improvement_date_bootstrap":intervals,"similar_record_games":int(equal.sum()),
              "similar_record_metrics":{n:safe_metrics(test.home_win.to_numpy()[equal],q[equal]) for n,q in preds.items()},
              "yankees_games":int(ny.sum()),"yankees_test":yankees,
              "yankees_expected_wins":float(ny_p.sum()),"yankees_actual_wins":int(ny_y.sum()),
              "max_model_record_gap_similar_record":float(cases.model_record_gap.max()),
              "favorite_upsets":int(((p>=.5)!=test.home_win).sum()),
              "feature_experiments":feature_rows,"validation_group_ablation":ablations}
    (reports/"research_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    plot(reports,summary,feature_table,ablation,confidence,team,groups)
    print(json.dumps(summary,indent=2))

def plot(reports,s,ft,ab,cal,team,groups):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
        "axes.labelcolor":"#263747","text.color":"#172c40","xtick.color":"#33495b","ytick.color":"#33495b",
        "axes.titlesize":13,"axes.titleweight":"bold"})
    teal="#007D79";blue="#48769C";gray="#94A5B3";orange="#B76D37"
    names=list(s["test"]);labels=["Home-rate","Record","Elo","Schedule/history","Extended"]
    values=[s["test"][n]["log_loss"] for n in names]
    fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained")
    ax.barh(labels[::-1],values[::-1],color=[teal,blue,gray,gray,gray],height=.63)
    ax.set_xlim(0,max(values)*1.18)
    for i,v in enumerate(values[::-1]):ax.text(v+.008,i,f"{v:.4f}",va="center")
    ax.set(title="Do richer team features improve probability estimates? | 2026",
           xlabel="Log loss (lower is better)")
    fig.savefig(reports/"model_comparison.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    x=np.arange(len(ft));ax.plot(x,ft.validation_log_loss,marker="o",color=blue,label="2025 validation")
    ax.plot(x,ft.test_log_loss,marker="o",color=teal,label="2026 evaluation")
    ax.set_xticks(x,ft.feature_set,rotation=21,ha="right")
    ax.set(ylabel="Log loss (lower is better)",title="Feature-family experiments | Same logistic estimator")
    ax.legend(frameon=False);fig.savefig(reports/"feature_experiments.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    v=ab.delta_vs_full;ax.barh(ab.removed_group,v,color=[teal if x>0 else orange for x in v])
    ax.axvline(0,color="#7d8b96",lw=1)
    ax.set(title="What changes when a feature family is removed?",xlabel="2025 validation log-loss change vs full model (positive = worse)")
    ax.ticklabel_format(axis="x",style="plain",useOffset=False)
    fig.savefig(reports/"group_ablation.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    x=np.arange(len(cal));w=.36
    axes[0].bar(x-w/2,cal.expected,w,color=gray,label="Expected")
    axes[0].bar(x+w/2,cal.observed,w,color=teal,label="Observed")
    axes[0].set_xticks(x,cal.band,rotation=24,ha="right");axes[0].set_ylim(0,1)
    axes[0].set_ylabel("Favorite win rate");axes[0].set_title("Did favorites win as often as predicted?",loc="left")
    axes[0].legend(frameon=False)
    axes[1].bar(x,cal.games,color=blue,width=.65)
    axes[1].set_xticks(x,cal.band,rotation=24,ha="right");axes[1].set_ylabel("Games")
    axes[1].set_title("How much evidence is in each confidence band?",loc="left")
    for i,n in enumerate(cal.games):axes[1].text(i,n+max(cal.games)*.015,str(n),ha="center",fontsize=9)
    fig.savefig(reports/"favorite_reliability.png",dpi=180);plt.close(fig)
    extremes=pd.concat([team.head(5),team.tail(5)]).sort_values("residual_wins")
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    ax.barh(extremes.team,extremes.residual_wins,color=[teal if x>0 else orange for x in extremes.residual_wins])
    ax.axvline(0,color="#8796a4",lw=1)
    ax.set(title="Largest team-level gaps from modeled expectations | 2026",
        xlabel="Actual wins − expected wins (model-relative, not a luck measure)")
    fig.savefig(reports/"team_expected_wins.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=ROOT/"data"/"raw")
    parser.add_argument("--reports",type=Path,default=ROOT/"reports"/"research")
    args=parser.parse_args()
    run(args.cache,args.reports)
