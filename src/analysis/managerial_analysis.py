
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, pandas as pd, numpy as np
R={'V1':REPO+'/results/exact_fronts/V1_full_milp/AUGMECON_R_V1_Test{t}_','V2':REPO+'/results/exact_fronts/V2_decomposition/AUGMECON_R_V2_Test{t}_'}
own={1:2,2:2,3:5,4:5,5:8,6:8,7:10,8:10}; att={1:10,2:10,3:5,4:10,5:5,6:10,7:5,8:10}
rows=[]
for t in range(1,9):
    rec={'test':t,'owners':own[t],'att':att[t]}
    for m,p in R.items():
        f=pd.read_csv(p.format(t=t)+'front.csv',encoding='utf-8-sig'); r=json.load(open(p.format(t=t)+'routes.json'))
        i=f['dist'].idxmin(); j=f['time'].idxmax()
        # min-Z1 tie -> best time
        mn=f[f.dist<=f.dist.min()+1e-6].sort_values(['time','seqcar'],ascending=[False,True]).iloc[0]
        rr=[x for x in r if abs(x['dist']-mn.dist)<1e-6 and abs(x['time']-mn.time)<1e-6][0]
        days={}
        for ro in rr['routes']: days[ro['day']]=days.get(ro['day'],0)+1
        bt=f[f.time>=f.time.max()-1e-6].sort_values('dist').iloc[0]
        rec.update({f'{m}_minZ1':mn.dist, f'{m}_Z2atmin':mn.time, f'{m}_Z3atmin':int(mn.seqcar),
                    f'{m}_veh':np.mean(list(days.values())), f'{m}_maxZ2':f.time.max(), f'{m}_Z1atmaxZ2':bt.dist,
                    f'{m}_minZ3':int(f.seqcar.min()), f'{m}_size':len(f), f'{m}_walk':mn.walk_min_total,
                    f'{m}_alt':int(mn.alt_pickups)})
    rows.append(rec)
d=pd.DataFrame(rows)
d['empdays']=d.att*5
for m in ('V1','V2'):
    d[f'{m}_perED']=d[f'{m}_minZ1']/d.empdays
    d[f'{m}_dZ2gain']=d[f'{m}_maxZ2']-d[f'{m}_Z2atmin']
    d[f'{m}_costZ2']=100*(d[f'{m}_Z1atmaxZ2']/d[f'{m}_minZ1']-1)
d['save_units']=d.V1_minZ1-d.V2_minZ1
d['drive_min_saved']=0.5*d.save_units
d['ratio']=d.drive_min_saved/d.V2_walk
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
print(d.round(2).T)
d.to_csv(REPO+'/results/analysis/managerial/ownership_attendance_summary.csv',index=False)
