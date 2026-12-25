"""Regenerate the eight single-column vector PDFs from the two CSVs and metrics JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

BASE=Path(__file__).resolve().parent/"results_v2"
OUT=BASE/"figures"
OUT.mkdir(exist_ok=True)
D=json.loads((BASE/"metrics_v2.json").read_text(encoding="utf8"))
W=pd.read_csv(BASE/"task3_predictions.csv",parse_dates=["date"])
T=pd.read_csv(BASE/"task4_predictions.csv")
M=D["task4"]["methods"]
B,O,G,S,DARK="#0072B2","#D55E00","#009E73","#64748B","#0F172A"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
    "mathtext.fontset":"stix","font.size":7.5,"axes.titlesize":8,"axes.titleweight":"bold",
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,"axes.axisbelow":True,
    "grid.color":"#DBE3EA","grid.linewidth":.45,"xtick.major.size":2.6,"ytick.major.size":2.6,
    "legend.frameon":False,"legend.fontsize":7,"pdf.fonttype":42,"lines.linewidth":1.15})

def save(f,name):
    f.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None})
    plt.close(f)

def pair(h=3.1):
    return plt.subplots(2,1,figsize=(3.35,h),layout="constrained")

def pipeline():
    f,a=plt.subplots(figsize=(3.35,2.95))
    f.subplots_adjust(left=.005,right=.995,bottom=.01,top=.99)
    a.axis("off")
    for j,(title,blocks,color) in enumerate([
        ("Task 3   /   Weather",["12 steps × 21 features","Chronological split\n20,842 / 5,211","Ridge & boosted trees\nLevel or increment","One-step forecast\nMAE, RMSE, R²"],B),
        ("Task 4   /   Thyroid",["1,839 normal records","Fit / Calibration\n1,471 / 368","KNN & Isolation Forest\n95th percentile","1,933 test records\nRecall, F1, AUC, AP"],O)]):
        x=.25+.5*j
        a.text(x,.944,title,weight="bold",color=color,ha="center",va="center")
        for i,s in enumerate(blocks):
            y=.803-.22*i
            a.add_patch(FancyBboxPatch((x-.222,y-.078),.444,.156,boxstyle="round,pad=.005,rounding_size=.018",
                       edgecolor=color,facecolor=color+"0F",lw=.72))
            a.text(x,y,s,ha="center",va="center",color=DARK)
            if i:
                a.annotate("",xy=(x,y+.084),xytext=(x,y+.136),
                           arrowprops=dict(arrowstyle="-|>",color=S,lw=.7,shrinkA=0,shrinkB=0))
    save(f,"fig1-pipeline")

def weather():
    w=W.iloc[:144]
    assert (w.date.diff().dropna()==pd.Timedelta(minutes=10)).all()
    f,(a,b)=plt.subplots(2,1,sharex=True,figsize=(3.35,2.91),height_ratios=[1.6,1],layout="constrained")
    t=np.arange(len(w))/6
    a.plot(t,w.actual,color=DARK,label="Observed")
    a.plot(t,w.Delta,"--",color=O,label="Forecast")
    a.set(title="(a) First 24 hours of the test period",ylabel="CO$_2$ (ppm)")
    a.legend(loc="upper left")
    b.axhline(0,color=S,lw=.6)
    b.plot(t,w.Delta-w.actual,color=B,lw=.85)
    b.set(title="(b) Signed error",ylabel="Error (ppm)",xlabel="Hours since May 25, 07:40",xticks=range(0,25,4))
    for ax in (a,b):
        ax.grid(axis="y")
        ax.set_xlim(0,24)
    save(f,"fig2-task3-forecast")
    f,(a,b)=pair(3.23)
    methods=["Persistence","RidgeCO2","Ridge","Direct","DeltaCO2","Delta"]
    desc=["Persistence","Ridge / CO₂","Ridge / all","Direct / all","Delta / CO₂","Delta / all"]
    for ax,key,title in [(a,"MAE","(a) Mean absolute error"),(b,"RMSE","(b) Root mean squared error")]:
        vals=[D["task3"]["methods"][k][key] for k in methods]
        bars=ax.barh(desc,vals,color=[S,"#56B4E9",B,O,"#6BC7AD",G],height=.68)
        ax.invert_yaxis()
        ax.bar_label(bars,fmt="%.3f",padding=2,fontsize=7)
        ax.set(xlim=(0,max(vals)*1.24),title=title+"  (ppm)")
        ax.grid(axis="x")
    save(f,"fig3-task3-ablation")
    f,(a,b)=pair(3)
    for key,label,color,style in [("Persistence","Persistence",S,":"),("Ridge","Ridge",B,"--"),("Delta","Delta",O,"-")]:
        e=np.sort(abs(W[key]-W.actual).to_numpy())
        a.step(e,np.arange(1,len(e)+1)/len(e),where="post",label=label,color=color,ls=style)
    a.set(title="(a) Absolute error distribution",xlim=(0,12),xlabel="Error (ppm)",ylabel="Cumulative share")
    a.grid();a.legend(loc="lower right",ncol=1)
    for i,key in enumerate(["Persistence","Ridge","Delta"]):
        m=D["task3"]["methods"][key]
        bars=b.bar(np.arange(2)+(i-1)*.255,[m["calm"],m["rapid"]],.24,color=[S,B,O][i])
        b.bar_label(bars,fmt="%.2f",fontsize=6.9,padding=2)
    b.set(title="(b) MAE by ten-minute change",ylabel="MAE (ppm)",ylim=(0,10.7))
    b.set_xticks([0,1],["|Δ| < 5 ppm","|Δ| ≥ 5 ppm"]); b.grid(axis="y")
    save(f,"fig4-task3-errors")

def thyroid():
    f,(a,b)=pair(3.35)
    a.plot([0,1],[0,1],":",color=S,lw=.8)
    b.axhline(T.label.mean(),ls=":",color=S,lw=.8)
    for name,c,ls in [("KNN",B,"-"),("IForest",O,"--")]:
        y=T.label; score=T[name+"_score"]; m=M[name]
        x,r,_=roc_curve(y,score)
        p,re,_=precision_recall_curve(y,score)
        a.plot(x,r,ls=ls,color=c,label=f"{name}   AUC = {m['AUC']:.4f}")
        b.step(re,p,where="post",ls=ls,color=c,label=f"{name}   AP = {m['AP']:.4f}")
        for ax,xx,yy in [(a,m["FP"]/(m["FP"]+m["TN"]),m["recall"]),(b,m["recall"],m["precision"])]:
            ax.scatter(xx,yy,color=c,s=13,edgecolors="white",lw=.4,zorder=4)
    a.set(xlabel="False positive rate",ylabel="True positive rate",title="(a) ROC curves")
    b.set(xlabel="Recall",ylabel="Precision",title="(b) Precision–recall curves")
    for ax,loc in [(a,"lower right"),(b,"lower left")]:
        ax.set(xlim=(-.01,1.01),ylim=(-.015,1.035));ax.grid()
        ax.legend(loc=loc,frameon=True,edgecolor="none",framealpha=.94)
    save(f,"fig5-task4-roc-pr")
    f,axes=pair(3.15)
    for ax,key,tag in zip(axes,M,["(a)","(b)"]):
        scores=T[key+"_score"]; cut=M[key]["threshold"]
        for label,sel,c in [("Normal",T.label==0,B),("Disease",T.label==1,O)]:
            vals=np.sort(scores[sel])
            ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where="post",label=label,color=c)
        ax.axvline(cut,color=DARK,lw=.8,ls="--",label=f"Cut = {cut:.3f}")
        if key=="KNN":
            ax.set_xscale("log")
        ax.set(title=tag+" "+key,ylabel="Cumulative share",xlabel="Score (log scale)" if key=="KNN" else "Score")
        ax.legend(loc="lower right" if key=="KNN" else "center left",
                  bbox_to_anchor=(1,0) if key=="KNN" else (.25,.45),
                  fontsize=6.65,frameon=True,edgecolor="none",framealpha=.87)
        ax.grid()
    save(f,"fig6-task4-scores")
    f,axes=plt.subplots(1,2,figsize=(3.35,1.77),layout="constrained")
    for ax,key,tag in zip(axes,M,["(a)","(b)"]):
        m=M[key]; cm=np.array([[m["TN"],m["FP"]],[m["FN"],m["TP"]]])
        ax.imshow(cm/cm.sum(axis=1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
        ax.set(xticks=[0,1],yticks=[0,1],title=tag+" "+key,xlabel="Predicted",ylabel="Actual")
        for r,c in np.ndindex(2,2):
            ax.text(c,r,str(cm[r,c]),ha="center",va="center",color="white" if r==c else DARK,weight="bold")
    save(f,"fig7-task4-confusion")
    f,(a,b)=pair(3.18)
    for key,color,marker in [("KNN",B,"o"),("IForest",O,"s")]:
        d=pd.DataFrame(D["task4"]["threshold_scan"][key])
        a.plot(d.q*100,d.F1,marker=marker,ms=3,color=color,label=key)
        d=pd.DataFrame(D["task4"]["stability"][key])
        b.plot(np.arange(1,21),d.F1,marker=marker,ms=2.7,color=color,label=key)
    a.axvline(95,color=S,ls=":",lw=.8)
    a.set(xticks=[90,92.5,95,97.5,99],xlabel="Normal calibration percentile",ylabel="F1",title="(a) Threshold sensitivity")
    a.legend(loc="upper left")
    b.set(xticks=[1,5,10,15,20],xlabel="Run index (seed = 2025 + index)",ylabel="F1",title="(b) Twenty repeated fits")
    for ax in (a,b):
        ax.grid()
    save(f,"fig8-task4-stability")

if __name__=="__main__":
    pipeline()
    weather()
    thyroid()
    print(OUT)
