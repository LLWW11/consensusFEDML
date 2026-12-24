"""按完全相同的输入配对，分别保留服务器原值、独立复核的最优值与服务器累计耗时。"""
from audit import data,inp,root,out,names
from replay import graph,check
import pandas as pd
import numpy as np

def merge():
    """按拓扑、负载、轮次补入单独留存的整数证据，和服务器数据分列。"""
    t=data()
    t['P']=t.Served;t['D']=t.Last
    t['Source']='server'
    t['ServerObjective']=t.Objective
    t.index=pd.MultiIndex.from_frame(t[['Topology','U','Round']],names=['n','u','i'])
    for name in names:
        s=inp(name)
        for file in (out/'solutions').glob(name+'_*.npz'):
            _,u,r=file.stem.split('_')
            i=int(r)-1;j=int(u)-1
            key=(name,int(u)/10,int(r))
            with np.load(file) as a:
                p,d,_,_=check(graph(s,i,j),a['vector'].astype(int))
                assert 9*p-d==a['bound'] and p==a['served'] and d==a['last'] and t.at[key,'Seed']==a['seed']
                if t.at[key,'Certified']:
                    assert 9*p-d>t.at[key,'Objective']
                t.loc[key,['P','D','Source']]=[p,d,'corrected' if t.at[key,'Certified'] else 'supplement']
    t=t.reset_index(drop=True)
    assert t.P.notna().all() and t.D.notna().all()
    t['T']=100+16*t.D;t['Score']=9*t.P-t.D
    for k in ['A5','TwoStage']:
        assert (t.Score>=9*t[k+'Served']-t[k+'Last']).all()
        t[k+'Loss']=t.P-t[k+'Served']
        t[k+'Tie']=t[k+'Loss'].eq(0)
        t[k+'Delay']=(t[k+'Transport']-t['T']).where(t[k+'Tie'])
        t[k+'Hit']=t[k+'Delay'].eq(0)
    return t

def group(t):
    """计算人数、模拟传输、人数最优率、联合最优率和等人数延迟。"""
    a=dict(n=len(t),server=t.Certified.sum(),corrected=t.Source.eq('corrected').sum(),P=t.P.mean(),T=t['T'].mean(),
           zero=t.P.eq(0).sum(),direct=t.AtBound.sum(),wall=t.WallSec.mean(),median=t.WallSec.median(),
           p95=t.WallSec.quantile(.95),sec_sum=t.WallSec.sum(),failedSec=t.loc[t.Certified==0,'WallSec'].sum())
    for k in ['TwoStage','A5']:
        a.update({k+'P':t[k+'Served'].mean(),k+'T':t[k+'Transport'].mean(),k+'Sec':t[k+'Seconds'].mean(),
                  k+'Loss':t[k+'Loss'].mean(),k+'TotalLoss':t[k+'Loss'].sum(),k+'CountRate':t[k+'Tie'].mean(),
                  k+'JointRate':t[k+'Hit'].mean(),k+'Delay':t[k+'Delay'].mean(),k+'N':t[k+'Tie'].sum(),
                  k+'PositiveDelay':(t[k+'Delay']>0).sum(),k+'DelayIfLate':t.loc[t[k+'Delay']>0,k+'Delay'].mean()})
    a['Recovered']=1-a['A5Loss']/a['TwoStageLoss'] if a['TwoStageLoss'] else np.nan
    a['A5Wins']=(9*t.A5Served-t.A5Last>9*t.TwoStageServed-t.TwoStageLast).sum()
    a['TwoWins']=(9*t.A5Served-t.A5Last<9*t.TwoStageServed-t.TwoStageLast).sum()
    a['BothCount']=(t.A5Tie&t.TwoStageTie).sum()
    a['TimeWinBothCounts']=(t.TwoStageTransport-t.A5Transport)[t.A5Tie&t.TwoStageTie].mean()
    return a

def tables(t):
    """生成五拓扑、八档和总体三类汇总。"""
    rows=[]
    for name in names+['ALL']:
        part=t if name=='ALL' else t[t.Topology==name]
        for u in [0]+[j/10 for j in range(1,9)]:
            rows.append(dict(Topology=name,U=u,**group(part if not u else part[part.U==u])))
    return pd.DataFrame(rows)

if __name__=='__main__':
    t=merge();z=tables(t)
    keep=['Topology','U','Round','Seed','Certified','ExitFlag','Runs','Attempts','AtBound','WallSec','ObjVal','ObjBound','ServerObjective','Source','P','D','T','Score','TwoStageServed','TwoStageTransport','TwoStageSeconds','A5Served','A5Transport','A5Seconds','TwoStageLoss','TwoStageDelay','A5Loss','A5Delay']
    t[keep].to_csv(out/'paired.csv',index=False,encoding='utf-8-sig')
    t.loc[t.Source!='server',keep].to_csv(out/'exceptions.csv',index=False,encoding='utf-8-sig')
    z.to_csv(out/'groups.csv',index=False,encoding='utf-8-sig')
    print(z.query("U==0 or Topology=='ALL'")[['Topology','U','P','TwoStageP','A5P','T','TwoStageT','A5T','A5Loss','TwoStageLoss','A5CountRate','TwoStageCountRate','A5JointRate','TwoStageJointRate','A5Delay','TwoStageDelay','wall','median','TwoStageSec','A5Sec','Recovered']].round(5).to_string(index=False))
    print(z.query("U==0 and Topology=='ALL'").T.to_string())
    print(z.nlargest(7,'A5Loss')[['Topology','U','A5P','P','A5Loss','A5CountRate','A5JointRate']].to_string(index=False))
