
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9,
                     "axes.edgecolor":"#666666","axes.linewidth":0.6,"xtick.color":"#444444","ytick.color":"#444444"})
C={"V1":"#257de0","V2":"#f47230"}; MK={"V1":"o","V2":"s"}
P=[("POP","Population size $N$",[100,150,200]),("GEN",r"Max. generations $G_{\max}$",[200,400,600]),
   ("CX","Crossover prob. $p_c$",[0.6,0.8,0.9]),("MUT","Mutation prob. $p_m$",[0.2,0.4,0.6])]
D={}
for m in ("V1","V2"):
    d=pd.read_csv(f"{REPO}/results/analysis/tune_{m}/tune_{m}_calistirmalar.csv")
    d["z"]=d.groupby("test").HV.transform(lambda s:(s-s.mean())/s.std())
    for k,_,_ in P: d[k]=d.config.str.extract(rf"{k}([0-9.]+)")[0].astype(float)
    D[m]=d
fig,axs=plt.subplots(1,4,figsize=(7.2,2.25),sharey=True)
for ax,(k,lab,lv) in zip(axs,P):
    for j,m in enumerate(("V1","V2")):
        g=D[m].groupby(k).z; mu=g.mean(); ci=1.96*g.std()/np.sqrt(g.count())
        x=np.arange(3)+(-0.09 if m=="V1" else 0.09)
        ax.plot(x,mu.values,color=C[m],lw=1.2,zorder=2)
        ax.errorbar(x,mu.values,yerr=ci.values,fmt=MK[m],ms=5,color=C[m],mfc=C[m] if m=="V1" else "white",
                    mec=C[m],mew=1.3,elinewidth=1.0,capsize=0,zorder=3,label=m)
    ax.set_xticks(range(3)); ax.set_xticklabels([str(v) for v in lv]); ax.set_xlabel(lab)
    ax.set_xlim(-0.45,2.45); ax.axhline(0,color="#bbbbbb",lw=0.6,zorder=1)
    ax.grid(axis="y",color="#e6e6e6",lw=0.5); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Standardized HV\n(mean, 95% CI)")
axs[0].legend(frameon=False,loc="upper left",fontsize=8.5,handletextpad=0.3)
fig.tight_layout(w_pad=0.6)
os.makedirs(f"{REPO}/results/figures",exist_ok=True); fig.savefig(f"{REPO}/results/figures/fig_tuning_effects.pdf")
for m in D:
    print(m,{k:D[m].groupby(k).z.mean().round(3).to_dict() for k,_,_ in P})
