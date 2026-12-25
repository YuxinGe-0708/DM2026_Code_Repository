"""从保存的测试预测重新计算各项指标，不拟合模型。"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from features import OUT, windows, thyroid

def verify(expected, values):
    assert expected.keys() == values.keys()
    for key, value in values.items():
        np.testing.assert_allclose(expected[key], value, rtol=1e-9, atol=1e-10, err_msg=key)

def task3(info):
    p = pd.read_csv(OUT/"task3_predictions.csv", parse_dates=["date"])
    _, y, last, times, n, splits = windows()
    assert info["split"] == splits and times[n:].equals(pd.DatetimeIndex(p.date))
    np.testing.assert_allclose(p.actual, y[n:])
    np.testing.assert_allclose(p.Persistence, last[n:])
    rapid = np.abs(y[n:]-last[n:]) >= 5
    assert rapid.sum() == info["rapid"]
    for name, expected in info["methods"].items():
        error = p[name].to_numpy() - y[n:]
        a = np.abs(error)
        verify(expected, dict(MAE=a.mean(), RMSE=np.sqrt(np.mean(a*a)),
            R2=1-np.sum(a*a)/np.sum((y[n:]-y[n:].mean())**2), bias=error.mean(),
            p95=np.quantile(a,.95), calm=a[~rapid].mean(), rapid=a[rapid].mean()))
    print(pd.DataFrame(info["methods"]).T.round(5))

def task4(info):
    p = pd.read_csv(OUT/"task4_predictions.csv", float_precision="round_trip")
    _, _, y = thyroid()
    np.testing.assert_array_equal(p.label, y)
    pos = y.to_numpy() == 1
    for name, expected in info["methods"].items():
        score = p[name+"_score"].to_numpy()
        cal = info["calibration"][name]
        assert len(cal)==368
        def assess(q):
            t = np.quantile(cal,q)
            flag = score > t
            tp,fp = (flag & pos).sum(), (flag & ~pos).sum()
            tn,fn = (~flag & ~pos).sum(), (~flag & pos).sum()
            return dict(threshold=t, TN=tn, FP=fp, FN=fn, TP=tp, accuracy=(tp+tn)/len(y),
                        precision=tp/(tp+fp), recall=tp/(tp+fn), F1=2*tp/(2*tp+fp+fn),
                        AUC=roc_auc_score(pos,score), AP=average_precision_score(pos,score))
        check = assess(.95)
        verify(expected, check)
        np.testing.assert_array_equal(p[name+"_pred"], score > check["threshold"])
        for row in info["threshold_scan"][name]:
            verify(row, dict(q=row["q"], **assess(row["q"])))
        runs = pd.DataFrame(info["stability"][name])
        assert runs.seed.tolist() == list(range(2026,2046))
        np.testing.assert_allclose(runs.F1,2*runs.TP/(2*runs.TP+runs.FP+runs.FN))
        print(name, runs[["F1","AUC"]].agg(["mean","std"]).round(5))
    print(pd.DataFrame(info["methods"]).T.round(5))

if __name__ == "__main__":
    d = json.loads((OUT/"metrics_v2.json").read_text(encoding="utf8"))
    task3(d["task3"])
    task4(d["task4"])
    print("测试集顺序、回归指标、异常分数对应的标签、阈值扫描和重复实验 F1 核验通过。")
