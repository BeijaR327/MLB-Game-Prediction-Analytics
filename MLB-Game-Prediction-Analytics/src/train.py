"""Model selection on 2024; final assessment on untouched 2025 season."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from src.data import ROOT, fetch, normalize
from src.features import features, FEATURES

def metrics(y, p):
    return {"accuracy": float(accuracy_score(y, p >= .5)), "roc_auc": float(roc_auc_score(y,p)),
            "brier": float(brier_score_loss(y,p)), "log_loss": float(log_loss(y,p,labels=[0,1]))}

def paired_brier_ci(test, model_prob, reference_prob, n_boot=2000):
    """Date-clustered paired bootstrap; positive means model improves Brier."""
    y = test.home_win.to_numpy()
    errors = (y-reference_prob)**2 - (y-model_prob)**2
    clusters = pd.DataFrame({"date":test.date.to_numpy(),"gain":errors}).groupby("date").gain.agg(["sum","size"])
    rng=np.random.default_rng(42)
    idx=rng.integers(0,len(clusters),size=(n_boot,len(clusters)))
    samples=clusters["sum"].to_numpy()[idx].sum(axis=1)/clusters["size"].to_numpy()[idx].sum(axis=1)
    return {"estimate":float(errors.mean()),"ci95":[float(x) for x in np.quantile(samples,[.025,.975])]}

def candidates():
    return {
        "Logistic regression": make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.1)),
        "Random forest": RandomForestClassifier(n_estimators=250,min_samples_leaf=40,max_depth=7,
                                                random_state=42,n_jobs=2),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=15,
                                                learning_rate=.04,l2_regularization=5,random_state=42)}
def run(cache, reports):
    reports.mkdir(parents=True, exist_ok=True)
    data = features(normalize(fetch(range(2018,2026),cache)))
    train, val, test = [data.loc[mask].copy() for mask in
        (data.season<=2023,data.season==2024,data.season==2025)]
    models = candidates()
    fit = {}
    validation = {}
    for name, model in models.items():
        model.fit(train[FEATURES],train.home_win)
        p = model.predict_proba(val[FEATURES])[:,1]
        validation[name] = metrics(val.home_win,p)
        fit[name] = model
    winner = min(validation, key=lambda name: validation[name]["log_loss"])
    development = pd.concat([train,val])
    chosen = candidates()[winner]
    chosen.fit(development[FEATURES],development.home_win)
    predictions = {"Historical home-win rate": np.full(len(test),development.home_win.mean()),
                   "Elo": test.elo_home_prob.to_numpy(),
                   winner: chosen.predict_proba(test[FEATURES])[:,1]}
    test_metrics = {k: metrics(test.home_win,p) for k,p in predictions.items()}
    p = predictions[winner]
    ny = ((test.home_id==147)|(test.away_id==147)).to_numpy()
    ny_metrics = {}
    for name, prob in predictions.items():
        yh = test.home_win.to_numpy()[ny]
        home_ny = test.home_id.to_numpy()[ny]==147
        ny_y = np.where(home_ny,yh,1-yh)
        ny_p = np.where(home_ny,prob[ny],1-prob[ny])
        ny_metrics[name] = metrics(ny_y,ny_p)
    # Exploratory ablation on validation only: schedule-density and rest proxies.
    no_workload=[f for f in FEATURES if f not in ("rest_days_diff","games_7_diff","games_14_diff")]
    ablated=candidates()[winner].fit(train[no_workload],train.home_win)
    ablation=metrics(val.home_win,ablated.predict_proba(val[no_workload])[:,1])
    intervals={name:paired_brier_ci(test,p,prob) for name,prob in predictions.items() if name!=winner}
    summary = {"games_total":len(data),"season_counts":{str(k):int(v) for k,v in data.groupby("season").size().items()},
               "train_games":len(train),"validation_games":len(val),"test_games":len(test),
               "selected_model":winner,"validation":validation,"test":test_metrics,
               "yankees_games":int(ny.sum()),"yankees_test":ny_metrics,
               "historical_home_win_rate":float(development.home_win.mean()),
               "brier_improvement_date_bootstrap":intervals,"validation_without_schedule_features":ablation}
    (reports/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    # Exploration: measure validation-set permutation importance on the training-only version.
    imp=permutation_importance(fit[winner],val[FEATURES],val.home_win,scoring="neg_log_loss",
                               n_repeats=8,random_state=42,n_jobs=1)
    importance=pd.DataFrame({"feature":FEATURES,"importance":imp.importances_mean,
                             "std":imp.importances_std}).sort_values("importance",ascending=False)
    importance.to_csv(reports/"feature_importance.csv",index=False)
    plot(test,predictions,winner,importance,reports)
    print(json.dumps(summary,indent=2))

def plot(test,predictions,winner,importance,reports):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                          "axes.spines.right":False,"axes.labelcolor":"#23364d",
                          "text.color":"#14283e","xtick.color":"#23364d","ytick.color":"#23364d"})
    colors=["#9aaab8","#46789f","#007c78"]; names=list(predictions)
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    fig.suptitle("MLB pregame win probability | 2025 holdout",fontsize=17,fontweight="bold",x=.03,ha="left")
    briers=[brier_score_loss(test.home_win,predictions[n]) for n in names]
    labels=["Home-rate","Elo",winner]
    axes[0].barh(labels[::-1],briers[::-1],color=colors[::-1],height=.6)
    axes[0].set_xlim(0,max(briers)*1.22)
    for i,b in enumerate(briers[::-1]):
        axes[0].text(b+.002,i,f"{b:.4f}",va="center",fontsize=10)
    axes[0].set_title("Brier score (lower is better)",loc="left",fontweight="bold",pad=13)
    axes[0].set_xlabel("Mean squared probability error")
    ax=axes[1]
    ax.plot([0,1],[0,1],"--",color="#b9c4cc",label="Perfect calibration")
    for n,c in zip(names,colors):
        frac,mean=calibration_curve(test.home_win,predictions[n],n_bins=8,strategy="quantile")
        ax.plot(mean,frac,marker="o",label=n,color=c,linewidth=2,markersize=5)
    ax.set(xlim=(.25,.75),ylim=(.25,.75),xlabel="Mean predicted probability",ylabel="Observed win frequency")
    ax.set_title("Probability calibration",loc="left",fontweight="bold",pad=13)
    ax.legend(fontsize=8,loc="upper left",frameon=False)
    fig.savefig(reports/"model_performance.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    imp=importance.sort_values("importance").tail(10)
    fig,ax=plt.subplots(figsize=(8.2,5.1),layout="constrained")
    labels=imp.feature.str.replace("_"," ")
    ax.barh(labels,imp.importance,xerr=imp["std"],color="#007c78",alpha=.88)
    ax.axvline(0,color="#8494a2",lw=.9)
    ax.set_title("Which pregame features add predictive value?",loc="left",fontsize=15,fontweight="bold")
    ax.set_xlabel("Increase in 2024 validation log loss (permutation mean ± SD)")
    fig.savefig(reports/"feature_importance.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=ROOT/"data"/"raw")
    parser.add_argument("--reports",type=Path,default=ROOT/"reports"/"legacy")
    args=parser.parse_args()
    run(args.cache,args.reports)
