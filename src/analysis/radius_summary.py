
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import pandas as pd, numpy as np
src={'V1':REPO+'/results/exact_fronts/V1_full_milp/AUGMECON_R_V1_Test{t}_front.csv',
     'Base':REPO+'/results/exact_fronts/V2_decomposition/AUGMECON_R_V2_Test{t}_front.csv',
     'R400':REPO+'/results/exact_fronts/radius_sensitivity/R400/V2_front_test{t}.csv','R800':REPO+'/results/exact_fronts/radius_sensitivity/R800/V2_front_test{t}.csv','R1200':REPO+'/results/exact_fronts/radius_sensitivity/R1200/V2_front_test{t}.csv'}
rows=[]
for s,p in src.items():
    for t in range(1,9):
        f=pd.read_csv(p.format(t=t),encoding='utf-8-sig')
        m=f[f.dist<=f.dist.min()+1e-6].sort_values(['time','seqcar'],ascending=[False,True]).iloc[0]
        f0=f[f.seqcar==0]
        rows.append(dict(sc=s,test=t,minZ1=m.dist,walk=m.walk_min_total,alt=m.alt_pickups,maxZ2=f.time.max(),
                         size=len(f),Z1_d0=f0.dist.min() if len(f0) else np.nan))
d=pd.DataFrame(rows)
v1=d[d.sc=='V1'].set_index('test').minZ1
d['chg']=100*(d.minZ1/d.test.map(v1)-1)
d['pof']=100*(d.Z1_d0/d.minZ1-1)
d['ratio']=0.5*(d.test.map(v1)-d.minZ1)/d.walk.replace(0,np.nan)
d.to_csv(REPO+'/results/analysis/managerial/radius_sensitivity_summary.csv',index=False)
pd.set_option('display.width',200)
print(d.pivot(index='test',columns='sc',values='chg').round(1)[['Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='walk').round(1)[['Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='alt')[['Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='ratio').round(3)[['Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='pof').round(1)[['V1','Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='maxZ2').round(2)[['V1','Base','R400','R800','R1200']])
print(d.pivot(index='test',columns='sc',values='size')[['V1','Base','R400','R800','R1200']])
g=d.groupby('sc')[['chg','walk','alt','ratio']].mean().round(3); print(g)
print(d[d.test>=3].groupby('sc').pof.mean().round(2))
