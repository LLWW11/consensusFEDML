"""依次独立核查两套动态实验并按相同快照做跨预算复核。仅在 MATLAB 计算后使用。"""
from pathlib import Path
import argparse
import subprocess
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parent
TAG='Metro_OPEN_USNET_Germany50_TA2'

def compare(a,b,epochs):
    """拒绝错位、缺行或违反最优集合包含关系的结果，时间差只在同人数下计算。"""
    keys=['Topology','U','Round','Seed']
    for df,budget in [(a,2),(b,float('inf'))]:
        assert len(df)==40*epochs and df.Budget.eq(budget).all()
        assert df.Proof.isin(['bound','checked','supplement','corrected']).all()
        assert not df.duplicated(keys[:3]).any()
        assert (df.Seed==20260710+df.Round).all() and df.Round.between(1,epochs).all()
        assert set(df.Topology)==set(TAG.split('_')) and set(df.U)=={u/10 for u in range(1,9)}
        assert df.groupby(keys[:2]).size().eq(epochs).all()
        assert (df.Score==9*df.Served-df.Last).all() and (df.NewCount<=budget).all()
    pair=a.merge(b,on=keys,validate='one_to_one',suffixes=('2','All'))
    assert len(pair)==40*epochs
    for col in ['FixedOptP','FixedOptD','V2P','V2D','DynamicTwoP','DynamicTwoD']:
        assert (pair[col+'2']==pair[col+'All']).all()
        pair[col]=pair.pop(col+'2')
        pair.drop(columns=col+'All',inplace=True)
    assert (pair.ScoreAll>=pair.Score2).all() and (pair.Score2>=9*pair.FixedOptP-pair.FixedOptD).all()
    pair['Gain2VsFixed']=pair.Served2-pair.FixedOptP
    pair['GainAllVsFixed']=pair.ServedAll-pair.FixedOptP
    pair['BudgetGain']=pair.ServedAll-pair.Served2
    pair['V2Loss']=pair.Served2-pair.V2P
    pair['TwoStageLoss']=pair.ServedAll-pair.DynamicTwoP
    pair['BudgetTimeSaving']=(pair.Transport2-pair.TransportAll).where(pair.BudgetGain==0)
    rows=[]
    for name in [*TAG.split('_'),'ALL']:
        df=pair if name=='ALL' else pair[pair.Topology==name]
        for u in [i/10 for i in range(1,9)]+[0]:
            t=df if u==0 else df[df.U==u]
            r=dict(Topology=name,U=u,N=len(t),Formal=int(epochs==1000 and (t.Workers2==40).all() and (t.WorkersAll==40).all()))
            for k in ['FixedOptP','V2P','DynamicTwoP','Served2','ServedAll','Transport2','TransportAll',
                      'NewCount2','NewCountAll','Gain2VsFixed','GainAllVsFixed','BudgetGain','V2Loss',
                      'TwoStageLoss','BudgetTimeSaving','ServerWallSec2','ServerWallSecAll']:
                r[k]=t[k].mean()
            r['SameCountN']=(t.BudgetGain==0).sum()
            r['V2JointRate']=(t.Score2==9*t.V2P-t.V2D).mean()
            r['TwoStageJointRate']=(t.ScoreAll==9*t.DynamicTwoP-t.DynamicTwoD).mean()
            rows.append(r)
    return pair,pd.DataFrame(rows)

def main():
    """先复核各自归档，均通过后才生成组合对照表。"""
    if not __debug__:raise RuntimeError('请启用 Python 断言')
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=1000)
    parser.add_argument('--seconds',type=float,default=120)
    parser.add_argument('--root',type=Path,help='自定义输出父目录，对应 run_both 的第四参数')
    args=parser.parse_args()
    tables=[]
    failures=[]
    for case in ['OPT-2','OPT-All']:
        folder=ROOT/case
        result=(args.root/case if args.root else folder/'Results')/f'epoch{args.epochs}'
        cmd=[sys.executable,'-B',str(folder/'audit_dynamic.py'),'--root',str(result),'--seconds',str(args.seconds)]
        if subprocess.run(cmd).returncode:
            failures.append(case)
            continue
        tables.append(pd.read_csv(result/'audit'/f'verified_{TAG}.csv'))
    if failures:raise SystemExit('以下预算仍有未完成核查，请查看日志并续跑：'+','.join(failures))
    p,summary=compare(*tables,args.epochs)
    dest=(args.root or ROOT)/'Comparison'/f'epoch{args.epochs}'
    dest.mkdir(parents=True,exist_ok=True)
    p.to_csv(dest/'paired.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(dest/'summary.csv',index=False,encoding='utf-8-sig')
    print(dest)
    print(summary.tail(1).to_string(index=False))

if __name__=='__main__':
    main()
