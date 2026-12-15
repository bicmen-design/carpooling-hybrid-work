
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9,
                     "axes.edgecolor":"#666666","axes.linewidth":0.6})
EX={"V1":f"{REPO}/results/exact_fronts/V1_full_milp/AUGMECON_R_V1_Test8_front.csv",
    "V2":f"{REPO}/results/exact_fronts/V2_decomposition/AUGMECON_R_V2_Test8_front.csv"}
RUNS={"V1":(f"{REPO}/results/raw/main_V1.jsonl",f"{REPO}/results/analysis/main_V1/main_V1_calistirmalar.csv"),"V2":(f"{REPO}/results/raw/main_V2.jsonl",f"{REPO}/results/analysis/main_V2/main_V2_calistirmalar.csv")}
LV=[0,1,2,4]; SDC=dict(zip(LV,["#0b3c78","#257de0","#7fb4ec","#b9d3f2"]))
def median_run(csv,cfg):
    c=pd.read_csv(csv); c=c[(c.test==8)&(c.config==cfg)].sort_values("HV")
    return int(c.iloc[len(c)//2].run), c.found.median()
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),sharey=False)
for ax,m in zip(axs,("V1","V2")):
    ex=pd.read_csv(EX[m],encoding="utf-8-sig"); jf,csv=RUNS[m]
    recs=[json.loads(l) for l in open(jf,encoding="utf-8")]
    for s in sorted(ex.seqcar.unique()):
        e=ex[ex.seqcar==s]
        ax.scatter(e.dist,e.time,s=70,facecolors="white",edgecolors=SDC[int(s)],linewidths=1.6,zorder=2)
    for cfg,mk,col,lab in (("NSGA2_PLUS","o","#111111","NSGA-II-DD"),("NSGA2_ESKI","x","#f47230","NSGA-II")):
        r,_=median_run(csv,cfg)
        P=[p for x in recs if x["test"]==8 and x["config"]==cfg and x["run"]==r for p in x["points"]]
        P=np.array(P)
        if mk=="o": ax.scatter(P[:,0],P[:,2],s=10,c=col,zorder=3)
        else: ax.scatter(P[:,0],P[:,2],s=28,marker="x",c=col,linewidths=1.2,zorder=4)
    ax.set_title(f"({'a' if m=='V1' else 'b'}) {m}, Test 8",fontsize=10)
    ax.set_xlabel("Total distance $Z_1$"); ax.grid(color="#eeeeee",lw=0.5); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Earliest departure $Z_2$ (min)")
H=[Line2D([],[],ls="",marker="o",mfc="white",mec=SDC[i],mew=1.6,ms=8,label=f"Exact, $Z_3$={i}") for i in LV]
H+=[Line2D([],[],ls="",marker="o",color="#111111",ms=4,label="NSGA-II-DD"),Line2D([],[],ls="",marker="x",color="#f47230",ms=6,mew=1.2,label="NSGA-II (baseline)")]
fig.legend(handles=H,loc="lower center",ncol=6,frameon=False,fontsize=8,handletextpad=0.2,columnspacing=1.0)
fig.tight_layout(rect=(0,0.08,1,1),w_pad=1.5)
os.makedirs(f"{REPO}/results/figures",exist_ok=True); fig.savefig(f"{REPO}/results/figures/fig_fronts_test8.pdf")
for m in RUNS: print(m,[ (cfg,median_run(RUNS[m][1],cfg)) for cfg in ("NSGA2_PLUS","NSGA2_ESKI")], sorted(pd.read_csv(EX[m],encoding='utf-8-sig').seqcar.unique()))
