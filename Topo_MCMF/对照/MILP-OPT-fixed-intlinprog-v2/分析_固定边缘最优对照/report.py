"""生成离线可交互的固定边缘对照报告、核对记录和 MATLAB 证据。"""
from summary import merge,tables,out,names
from scipy.io import savemat
import pandas as pd
import numpy as np

def export(t):
    """核查每轮证据完整性，把二次求解结果整理成 MATLAB 可读格式。"""
    keys=['Topology','U','Round']
    direct=pd.concat([pd.read_csv(f) for f in out.glob('replay_*.csv')])
    alt=pd.concat([pd.read_csv(f) for f in [*out.glob('compare_*.csv'),*out.glob('retry_*.csv')]]).drop_duplicates(keys,keep='last')
    proof=t.merge(direct[keys+['Tight']],how='left',on=keys,validate='one_to_one').merge(alt,how='left',on=keys,validate='one_to_one')
    proof.loc[proof.Tight==1,'State']='maxflow'
    proof.loc[proof.Certified==0,'State']='supplement'
    assert (proof.State=='better').equals(proof.Source=='corrected')
    assert (proof.loc[proof.Value.notna(),'Value']==proof.loc[proof.Value.notna(),'Score']).all()
    assert proof.State.isin(['maxflow','supplement','better','checked']).all()
    proof[keys+['Seed','State','Source','ServerObjective','Score','P','D','T']].to_csv(out/'proof.csv',index=False,encoding='utf-8-sig')
    print(proof.State.value_counts())
    new=proof.query("Source!='server'")
    vectors=np.empty(len(new),object)
    for j,r in enumerate(new.itertuples()):
        with np.load(out/'solutions'/f'{r.Topology}_{int(round(10*r.U))}_{r.Round}.npz') as a:
            vectors[j]=a['vector'].reshape(-1,1)
    savemat(out/'witness.mat',dict(top=new.Topology.to_numpy(object),r=new.Round.values,u=np.rint(10*new.U.values).astype(int),
            v=vectors,score=new.Score.values,p=new.P.values,d=new.D.values),do_compression=True)
    b=pd.concat([pd.read_csv(f) for f in out.glob('batches_*.csv')])
    b.to_csv(out/'elapsed.csv',index=False,encoding='utf-8-sig')
    return proof

def report(t,z):
    """嵌入计算后的统计值，按所选拓扑更新八档数据，支持离线查看。"""
    page=(out/'template.html').read_text(encoding='utf8')
    both=t[t.A5Tie&t.TwoStageTie]
    corrected=t[t.Source=='corrected']
    cn=corrected[["Topology","U","Round","ServerObjective","Score"]].copy()
    cn.columns=['拓扑','U','轮次','原目标值','复核目标值']
    for col in cn.columns[-2:]:cn[col]=cn[col].astype(int)
    focus=t[(t.Topology.isin(['Germany50','TA2']))&(t.U>=.7)]
    values={'DATA':z.to_json(orient='records',double_precision=10),'RECOVER':f"{100*(1-t.A5Loss.sum()/t.TwoStageLoss.sum()):.2f}",
        'FOCUS':f"{100*focus.A5Loss.sum()/t.A5Loss.sum():.2f}",'FIX':cn.to_html(index=False,border=0),
        'TIE':f"{len(both):,}",'SAVING':f"{(both.TwoStageTransport-both.A5Transport).mean():.3f}",
        'NONZERO':f"{100*t.loc[t.P>0,'A5Hit'].mean():.2f}",'PEAK':f"{100*t.nlargest(400,'WallSec').WallSec.sum()/t.WallSec.sum():.2f}",
        'RATIO':f"{100*t.loc[t.Certified==0,'WallSec'].sum()/t.WallSec.sum():.2f}"}
    for k,v in values.items():page=page.replace('@@'+k+'@@',v)
    assert '@@' not in page
    (out/'固定边缘实验分析.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    t=merge();export(t);report(t,tables(t))
