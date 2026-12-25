"""Tasks 3 and 4. Fit first, evaluate fixed alternatives with held-out outcomes last."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import json
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (confusion_matrix, roc_auc_score, average_precision_score,
                             r2_score, f1_score, precision_score, recall_score)
from features import windows, thyroid, standardize, OUT, SEED


def weather():
    X, y, last, times, n, split = windows()
    # 对照试验固定超参数。仅浓度的对照保留12个时刻中每行的最后一列。
    history = X[:,20::21]
    pred = {"Persistence": last[n:]}
    for name,x in [("Ridge",X), ("RidgeCO2",history)]:
        pred[name] = Ridge(alpha=10).fit(x[:n],y[:n]).predict(x[n:])
    for name,x,delta in [("Direct",X,False),("DeltaCO2",history,True),("Delta",X,True)]:
        reg = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
                    learning_rate=.05,l2_regularization=5,early_stopping=False,random_state=SEED)
        reg.fit(x[:n], y[:n]-last[:n] if delta else y[:n])
        pred[name] = reg.predict(x[n:]) + (last[n:] if delta else 0.)
    obs = y[n:]
    change = np.abs(obs-last[n:])
    metrics = {}
    for name,p in pred.items():
        err = p-obs
        metrics[name] = dict(MAE=np.abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),
            R2=r2_score(obs,p),bias=err.mean(),p95=np.percentile(abs(err),95),
            calm=abs(err[change<5]).mean(),rapid=abs(err[change>=5]).mean())
    pd.DataFrame(dict(date=times[n:],actual=obs,**pred)).to_csv(OUT/"task3_predictions.csv",index=False)
    print(pd.DataFrame(metrics).T.round(5))
    return dict(split=split,rapid=int((change>=5).sum()),methods=metrics)


def models(data,seed):
    fit,cal,test=data
    nn=NearestNeighbors(n_neighbors=10,metric="euclidean").fit(fit)
    forest=IsolationForest(n_estimators=200,random_state=seed).fit(fit)
    return {"KNN":(nn.kneighbors(cal)[0][:,-1],nn.kneighbors(test)[0][:,-1]),
            "IForest":(-forest.score_samples(cal),-forest.score_samples(test))}


def metrics(y,s,t):
    pred=(s>t).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(threshold=t,TN=tn,FP=fp,FN=fn,TP=tp,accuracy=(tn+tp)/len(y),
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),
        F1=f1_score(y,pred),AUC=roc_auc_score(y,s),AP=average_precision_score(y,s))


def disease():
    normal,test,labels=thyroid()
    scores=models(standardize(normal,test,SEED),SEED)
    # 固定主实验为95分位，其他分位与20组种子只考察敏感性，不据此另选阈值。
    levels=[.90,.925,.95,.975,.99]
    cuts={name:np.quantile(cal,levels) for name,(cal,s) in scores.items()}
    runs={}
    for seed in range(2026,2046):
        runs[seed]={name:(np.quantile(cal,.95),s) for name,(cal,s)
                    in models(standardize(normal,test,seed),seed).items()}
    y=labels.to_numpy(dtype=int)
    outputs={"label":y}
    main,scan={},{}
    for name,(cal,s) in scores.items():
        scan[name]=[dict(q=q,**metrics(y,s,t)) for q,t in zip(levels,cuts[name])]
        t=cuts[name][2]
        main[name]=metrics(y,s,t)
        outputs[name+"_score"]=s
        outputs[name+"_pred"]=(s>t).astype(int)
    stable={name:[dict(seed=seed,**metrics(y,d[name][1],d[name][0])) for seed,d in runs.items()]
            for name in scores}
    pd.DataFrame(outputs).to_csv(OUT/"task4_predictions.csv",index=False)
    print(pd.DataFrame(main).T.round(5))
    for name,data in stable.items():
        print(name,pd.DataFrame(data)[["F1","precision","recall","AUC"]].agg(["mean","std"]).round(5))
    return dict(methods=main,threshold_scan=scan,stability=stable,
                calibration={k:v[0].tolist() for k,v in scores.items()},
                corr=normal.corr().to_numpy().tolist(),stats=normal.describe().to_dict(),
                duplicates=int(normal.duplicated().sum()))


if __name__=="__main__":
    env={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
         "scipy":scipy.__version__,"scikit-learn":sklearn.__version__}
    result=dict(environment=env,seed=SEED,task3=weather(),task4=disease())
    (OUT/"metrics_v2.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,
            allow_nan=False),encoding="utf8")
    print("结果已写入",OUT)
