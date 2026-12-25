"""Read original archives, enforce time continuity and isolate the normal calibration set."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_v2"
OUT.mkdir(exist_ok=True)
SEED = 42


def source(name):
    for folder in (ROOT / "data", ROOT, ROOT.parent):
        file = folder / name
        if file.is_file():
            return file
    raise FileNotFoundError(f"未找到 {name}，请将课程提供的原文件放入 {ROOT / 'data'}")

WINDOW, TARGET = 12, "CO2 (ppm)"


def windows():
    df = pd.read_csv(source("weather.csv"), parse_dates=["date"])
    duplicates = int(df.duplicated().sum())
    flags = df.eq(-9999).sum()
    print("各列缺测标记", flags[flags > 0].to_dict())
    df = df.drop_duplicates().set_index("date").sort_index()
    if not df.index.is_unique or df.shape[1] != 21 or df.columns[-1] != TARGET:
        raise ValueError("需要每时刻唯一的21维观测，请检查源文件")
    n = len(df)
    df = df.asfreq("10min").replace(-9999, np.nan)
    print("去重", duplicates, "条，补齐时间轴", len(df)-n, "个空时刻")
    raw, co2 = df.to_numpy(dtype=float), df[TARGET].to_numpy()
    valid = np.isfinite(raw).all(axis=1)
    # i 为答案时刻，只要求此时的 CO2 有效。输入严格取 i-12 到 i-1。
    ids = np.array([i for i in range(WINDOW, len(df))
                    if valid[i-WINDOW:i].all() and np.isfinite(co2[i])])
    split = int(.8 * len(ids))
    start = ids[split]
    # 只在首个测试目标之前的完整训练观测上拟合，每个时刻最多参与一次。
    scaler = StandardScaler().fit(raw[:start][valid[:start]])
    z = scaler.transform(raw)
    X = np.stack([z[i-WINDOW:i] for i in ids])
    y, last, t = co2[ids], co2[ids-1], df.index[ids]
    assert X.shape[1:] == (12, 21) and np.isfinite(X).all()
    assert t.is_monotonic_increasing and t[split-1] < t[split]
    assert ((t-df.index[ids-WINDOW]) == pd.Timedelta("2h")).all()
    print("窗口形状", X.shape, "训练", split, "测试", len(ids)-split)
    boundaries = [
        dict(split=tag, count=len(seg), first_target=str(seg[0]), last_target=str(seg[-1]))
        for tag, seg in (("train", t[:split]), ("test", t[split:]))]
    return X.reshape(len(X), -1), y, last, t, split, boundaries



def thyroid():
    with ZipFile(source("thyroid.zip")) as z:
        train = pd.read_csv(z.open("thyroid/train-set.csv"))
        test = pd.read_csv(z.open("thyroid/test-set.csv"))
    assert train.shape[1]==6 and "label" not in train and not train.isna().any().any()
    return train, test[train.columns], test["label"]


def standardize(normal, test, seed):
    fit, cal = train_test_split(normal, test_size=.2, random_state=seed)
    scaler = StandardScaler().fit(fit)
    return scaler.transform(fit),scaler.transform(cal),scaler.transform(test)
