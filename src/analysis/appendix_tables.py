
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import pandas as pd, json
A=['NSGA2_PLUS','NSGA2_ESKI','NSGA3_PLUS','SPEA2_PLUS']
AN={'NSGA2_PLUS':'II-DD','NSGA2_ESKI':'II','NSGA3_PLUS':'III-DD','SPEA2_PLUS':'SPEA2-DD'}
out=[]
def p(x): out.append(x)
# ---- B: main comparison
for m,d,n in (('V1',f'{REPO}/results/analysis/main_V1',30),('V2',f'{REPO}/results/analysis/main_V2',20)):
    o=pd.read_csv(f'{d}/main_{m}_ozet.csv'); k=pd.read_csv(f'{d}/main_{m}_karsilastirma.csv')
    mk={(r.config,r.test):r.sonuc for r in k[k.metric=='HV'].itertuples()}
    p(r"\begin{table}[!htbp]")
    p(r"\caption{Detailed results of the algorithm comparison for "+m+f" (mean $\\pm$ standard deviation of HV over {n} runs, and mean CPU time)"+"}")
    p(r"\label{tab:app-main-"+m.lower()+"}")
    p(r"\centering\scriptsize\setlength{\tabcolsep}{3pt}")
    p(r"\begin{tabular}{@{}ccccccccc@{}}\toprule")
    p(r"& \multicolumn{4}{c}{HV} & \multicolumn{4}{c}{CPU time (s)} \\ \cmidrule(lr){2-5}\cmidrule(l){6-9}")
    p("Test & "+" & ".join(AN[a] for a in A)+" & "+" & ".join(AN[a] for a in A)+r" \\ \midrule")
    for t in range(1,25):
        cells=[]
        for a in A:
            r=o[(o.test==t)&(o.config==a)].iloc[0]; s=mk.get((a,t),'')
            sup={'-':r'$^{-}$','+':r'$^{+}$'}.get(s,'')
            cells.append(f"{r.HV:.3f} $\\pm$ {r.HV_sd:.3f}{sup}")
        cpu=[f"{o[(o.test==t)&(o.config==a)].cpu_s.iloc[0]:.0f}" for a in A]
        p(f"{t} & "+" & ".join(cells)+" & "+" & ".join(cpu)+r" \\")
    p(r"\bottomrule\end{tabular}")
    p(r"\par\vspace{2pt}{\scriptsize II-DD: NSGA-II-DD; II: baseline NSGA-II; III-DD: NSGA-III-DD. $^{-}$/$^{+}$: significantly worse/better than NSGA-II-DD (Mann--Whitney, Holm, $\alpha=0.05$). Reference sets: exact fronts for Tests 1--8, nondominated union of all runs for Tests 9--24.}")
    p(r"\end{table}"); p("")
SEC_B="\n".join(out); out.clear()
# ---- C: tuning
def fmtp(x): return r"$<10^{-4}$" if x<1e-4 else f"{x:.4f}".rstrip('0').rstrip('.') if x<1 else "1"
for m,d in (('V1',f'{REPO}/results/analysis/tune_V1'),('V2',f'{REPO}/results/analysis/tune_V2')):
    sr=pd.read_csv(f'{d}/tune_{m}_siralama.csv'); sr.columns=['config','rank']
    oz=pd.read_csv(f'{d}/tune_{m}_ozet.csv'); hv=oz.groupby('config').HV.mean(); cpu=oz.groupby('config').cpu_s.mean()
    kw=pd.read_csv(f'{d}/tune_{m}_kruskal.csv')
    p(r"\begin{table}[!htbp]")
    p(r"\caption{Parameter tuning for "+m+": the ten best configurations by Friedman average rank and pairwise comparisons of parameter levels}")
    p(r"\label{tab:app-tune-"+m.lower()+"}")
    p(r"\centering\scriptsize\setlength{\tabcolsep}{4pt}")
    p(r"\begin{tabular}{@{}rccccccc@{}}\toprule")
    p(r"Rank & $N$ & $G_{\max}$ & $p_c$ & $p_m$ & Avg.\ rank & Mean HV & CPU (s) \\ \midrule")
    for i,r in enumerate(sr.sort_values('rank').head(10).itertuples(),1):
        import re
        g=dict(re.findall(r'(POP|GEN|CX|MUT)([0-9.]+)',r.config))
        p(f"{i} & {g['POP']} & {g['GEN']} & {g['CX']} & {g['MUT']} & {r.rank:.2f} & {hv[r.config]:.3f} & {cpu[r.config]:.0f} \\\\")
    p(r"\midrule")
    p(r"\multicolumn{8}{@{}l}{Holm-adjusted $p$ values of pairwise Mann--Whitney tests between levels (instance-standardized HV):} \\")
    names={'POP':'$N$','GEN':'$G_{\\max}$','CX':'$p_c$','MUT':'$p_m$'}
    for r in kw.itertuples():
        pairs=json.loads(r.ikili_holm); lv=json.loads(r.seviye_ortalama)
        def nm(v): v=float(v); return f"{v:g}"
        txt="; ".join(f"{nm(a.split('-')[0])} vs.\\ {nm(a.split('-')[1])}: {fmtp(b)}" for a,b in pairs.items())
        p(r"\multicolumn{8}{@{}l}{"+names[r.parametre]+": "+txt+r"} \\")
    p(r"\bottomrule\end{tabular}\end{table}"); p("")
SEC_C="\n".join(out); out.clear()
# ---- D: ablation
V=['FULL','no_C2_drvmut','no_C3_polish','no_C4_PLS','no_C5_climb','no_C5_compound','no_postopt','no_C1_archive','BASE_all_off']
VN={'FULL':'Full (C1--C5)','no_C2_drvmut':'without C2','no_C3_polish':'without C3','no_C4_PLS':'without C4','no_C5_climb':'without C5','no_C5_compound':'without compound move','no_postopt':'without C3--C5','no_C1_archive':'without C1 (and C3--C5)','BASE_all_off':'none (baseline NSGA-II)'}
for m,d,n in (('V1',f'{REPO}/results/analysis/ablation_V1',30),('V2',f'{REPO}/results/analysis/ablation_V2',20)):
    o=pd.read_csv(f'{d}/ablation_{m}_ozet.csv'); k=pd.read_csv(f'{d}/ablation_{m}_karsilastirma.csv')
    kk={(r.config,r.test):r for r in k[k.metric=='HV'].itertuples()}
    T=sorted(o.test.unique())
    assert set(o.config)==set(V), set(o.config)
    p(r"\begin{table}[!htbp]")
    p(r"\caption{Detailed ablation results for "+m+f" (mean HV over {n} runs; Vargha--Delaney $A_{{12}}$ against the full algorithm in parentheses)"+"}")
    p(r"\label{tab:app-abl-"+m.lower()+"}")
    p(r"\centering\scriptsize\setlength{\tabcolsep}{3pt}")
    p(r"\begin{tabular}{@{}l"+"c"*len(T)+r"@{}}\toprule")
    p("Variant & "+" & ".join(f"Test {t}" for t in T)+r" \\ \midrule")
    for v in V:
        cells=[]
        for t in T:
            hv=o[(o.test==t)&(o.config==v)].HV.iloc[0]
            if v=='FULL': cells.append(f"{hv:.3f}")
            else:
                r=kk[(v,t)]; sup={'-':r'$^{-}$','+':r'$^{+}$'}.get(r.sonuc,'')
                cells.append(f"{hv:.3f} ({r.A12:.2f}){sup}")
        p(VN[v]+" & "+" & ".join(cells)+r" \\")
    p(r"\bottomrule\end{tabular}")
    p(r"\par\vspace{2pt}{\scriptsize $A_{12}$ is the probability that a run of the variant attains a higher HV than a run of the full algorithm. $^{-}$/$^{+}$: significantly worse/better (Mann--Whitney, Holm, $\alpha=0.05$).}")
    p(r"\end{table}"); p("")
SEC_D="\n".join(out)
os.makedirs(REPO+'/results/tables',exist_ok=True)
for n_,t_ in (('appendix_B.tex',SEC_B),('appendix_C.tex',SEC_C),('appendix_D.tex',SEC_D)): open(os.path.join(REPO,'results','tables',n_),'w').write(t_)

