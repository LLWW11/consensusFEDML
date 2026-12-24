"""从合并后的逐轮最优值和原始算法轨迹生成可离线阅读的动态选边报告。"""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
import numpy as np

HERE=Path(__file__).parent
ROOT=HERE.parent
TOPS=['Metro','OPEN','USNET','Germany50','TA2']
KEY=['Topology','U','Round','Seed']

def save(t,name):
    """保存带编码标记的逐轮或分组结果，便于电子表格软件打开。"""
    t.to_csv(HERE/name,index=False,encoding='utf-8-sig',float_format='%.10g')

def inputs():
    """按拓扑、负载和随机种子一对一配对，并在合并前检查历史值。"""
    a=pd.read_csv(ROOT/'MILP-OPT-repair-v2/检查点分析_1224/paired.csv')
    b=pd.read_csv(ROOT/'分析_动态最优对照/paired.csv')
    v=pd.read_csv(ROOT.parent.parent/'动态边缘/分析结果_V2/动态选边逐轮核查.csv')
    v=v.rename(columns={'name':'Topology','u':'U','seed':'Seed'})
    check=['Clients','FixedP','FixedD','DynamicTwoServed','DynamicTwoLast','DynamicTwoNewCount','V2Served','V2Last','VStop']
    cols=['UpperAll','A5Served','A5Last','A5Seconds','V2Seconds','DynamicTwoSeconds','VIterations','VLocalCalls','DSearchServed','Certified2','CertifiedAll','WallSec2','WallSecAll','Lo2','LoAll','Hi2','HiAll','V2NewCount']
    t=a.merge(b[KEY+check+cols],on=KEY,suffixes=('','_old'),validate='1:1')
    for col in check:
        assert t[col].equals(t.pop(col+'_old'))
    vcols=['bServed','bMaxLayer','Stop','UpperAll','LocalCalls','Accepted','LocalTruncated','eligible','cut','aServed','aMaxLayer']
    t=t.merge(v[['Topology','U','Seed']+vcols],on=['Topology','U','Seed'],suffixes=('','_v'),validate='1:1')
    assert len(a)==len(b)==len(v)==len(t)==40000 and set(t.Topology)==set(TOPS)
    assert t.groupby(['Topology','U']).size().eq(1000).all() and (t.Round+20260710==t.Seed).all()
    for col,ref in [('V2Served','bServed'),('V2Last','bMaxLayer'),('VStop','Stop'),('UpperAll','UpperAll_v'),('VLocalCalls','LocalCalls'),('A5Served','aServed'),('A5Last','aMaxLayer'),('InitialWallSec2','WallSec2'),('InitialWallSecAll','WallSecAll')]:
        assert np.array_equal(t[col],t.pop(ref))
    for suffix in ('2','All'):
        s=t['Score'+suffix]
        assert ((t.pop('Lo'+suffix)<=s)&(s<=t.pop('Hi'+suffix))).all()
        assert (s==9*t['P'+suffix]-t['D'+suffix]).all()
        assert (t['Transport'+suffix]==100+16*t['D'+suffix]).all()
    assert (t.ScoreAll>=t.Score2).all() and (t.PAll<=t.UpperAll).all()
    assert (t.Score2>=9*t.V2Served-t.V2Last).all() and (t.ScoreAll>=9*t.DynamicTwoServed-t.DynamicTwoLast).all()
    assert (t.Score2>=9*t.FixedP-t.FixedD).all() and t.V2NewCount.le(2).all()
    t['Gap']=t.P2-t.V2Served
    t['Extra']=t.PAll-t.P2
    t['Slack']=t.UpperAll-t.V2Served
    t['Late']=np.where(t.Gap==0,t.V2Last-t.D2,0)
    assert (t.Late>=0).all()
    t['Trigger']=(t.VStop=='no_gain')&(t.Slack>=5)
    save(t,'paired.csv')
    keep=t.Trigger & t.Topology.isin(TOPS[-2:]) & (t.U>=.7) & (t.Accepted==0)
    pool=t.loc[keep,KEY+['V2Served','V2Last','UpperAll','VLocalCalls','P2','D2']]
    assert len(pool)==728
    save(pool,'pool.csv')
    return t

def summary(t,name='ALL',u=0):
    """同时保留统一参照与各自预算参照，防止不同候选预算混淆。"""
    r=dict(Topology=name,U=u,N=len(t),Fixed=t.FixedP.mean(),A5=t.A5Served.mean(),Gap=t.Gap.mean(),
           Extra=t.Extra.mean(),Loss=t.Gap.sum(),Extend=t.Extra.sum(),More=(t.Extra>0).sum(),
           SameFaster=((t.Extra==0)&(t.DAll<t.D2)).sum(),Trigger=t.Trigger.sum(),
           TriggerLoss=t.Gap[t.Trigger].sum(),Ctrl=(t.DynamicTwoNewCount>2).sum())
    for k,p,d,c in [('V',t.V2Served,t.V2Last,t.V2Seconds),('T',t.DynamicTwoServed,t.DynamicTwoLast,t.DynamicTwoSeconds),
                    ('B',t.P2,t.D2,t.InitialWallSec2),('A',t.PAll,t.DAll,t.InitialWallSecAll)]:
        r.update({k+'P':p.mean(),k+'Time':100+16*d.mean(),k+'Sec':c.mean(),k+'Med':c.median(),
            k+'95':c.quantile(.95),k+'99':c.quantile(.99),k+'Full':(p==t.Clients).mean(),
            k+'Loss':(t.PAll-p).mean(),k+'Hit':(p==t.PAll).mean(),k+'Joint':((p==t.PAll)&(d==t.DAll)).mean()})
    same=t.Gap.eq(0)
    r.update(V2Hit=same.mean(),V2Joint=(same&t.Late.eq(0)).mean(),V2Same=same.sum(),
             Delay=t.Late.gt(0).sum(),Saved=t.Late[same].mean()*16,TwoGap=(t.PAll-t.DynamicTwoServed).mean())
    return r

def diagnostics(t):
    """按运行时可见的停止状态与人数上界余量统计可挽回的上限。"""
    rows=[]
    for s,g in t.groupby('VStop'):
        rows.append(dict(Stop=s,N=len(g),Loss=g.Gap.sum(),Miss=g.Gap.gt(0).sum(),Late=g.Late.gt(0).sum(),
                         UncutLoss=g.Gap[g.LocalTruncated==0].sum(),MedianCalls=g.VLocalCalls.median()))
    gates=[]
    for k in range(1,16):
        q=t[(t.VStop=='no_gain')&(t.Slack>=k)]
        gates.append(dict(K=k,N=len(q),Loss=q.Gap.sum(),Miss=q.Gap.gt(0).sum(),Mean=q.Gap.mean(),
                          Cover=q.Gap.sum()/t.Gap.sum()))
    save(pd.DataFrame(rows),'stops.csv')
    save(pd.DataFrame(gates),'thresholds.csv')
    return rows,gates

def pilot(t):
    """核对独立回放，并按先人数后时间保留基线，另报原始退步。"""
    raw=pd.read_csv(HERE/'pilot.csv')
    q=raw.merge(t[KEY+['V2Served','V2Last','P2','D2','VLocalCalls','UpperAll','Trigger','Accepted']],on=KEY,validate='1:1',suffixes=('','_ref'))
    assert len(q)==48 and q.Trigger.all() and q.Accepted.eq(0).all() and q.groupby(['Topology','U']).size().eq(12).all()
    for col in ['V2Served','V2Last','P2','D2','VLocalCalls','UpperAll']:
        assert q[col].equals(q[col+'_ref'])
    rows=[]
    for k in ['Wide','Path','Rank','Pair']:
        delta=q[k+'P']-q.V2Served
        delay=q[k+'D']-q.V2Last
        assert ((9*q[k+'P']-q[k+'D'])<=(9*q.P2-q.D2)).all()
        rows.append(dict(Mode=k,Win=(delta>0).sum(),Worse=(delta<0).sum(),Earlier=((delta==0)&(delay<0)).sum(),
                         Gain=delta.clip(lower=0).sum(),Raw=delta.sum(),Time=q[k+'Sec'].median(),
                         Ceiling=(q.P2-q.V2Served).sum(),Base=q.BaseSec.median()))
    save(pd.DataFrame(rows),'pilot_summary.csv')
    return rows

def validation(t):
    """验证第二次抽样与首批互斥，比较原始增益和逐轮择优后的增益。"""
    raw=pd.read_csv(HERE/'validation.csv')
    first=pd.read_csv(HERE/'pilot.csv')
    assert raw.merge(first,on=KEY).empty
    x=raw.merge(t[KEY+['Trigger','Score2','V2Served','V2Last','Accepted','VLocalCalls','UpperAll']],on=KEY,validate='1:1',suffixes=('','_old'))
    assert len(x)==100 and x.Trigger.all()
    for k in ['V2Served','V2Last','Accepted','VLocalCalls','UpperAll']:
        assert np.array_equal(x[k],x[k+'_old'])
    rows=[]
    for w in [4,8,12]:
        k='W'+str(w)
        delta=x[k+'P']-x.V2Served
        score=9*x[k+'P']-x[k+'D']
        assert score.le(x.Score2).all()
        rows.append(dict(W=w,Win=delta.gt(0).sum(),Worse=delta.lt(0).sum(),Gain=delta.clip(lower=0).sum(),
                         Raw=delta.sum(),Ceiling=(x.P2-x.V2Served).sum(),Median=x[k+'Sec'].median(),
                         Calls=x[k+'Calls'].mean(),Budget=x[k+'Calls'].eq(200).sum(),
                         RawWorse=score.lt(9*x.V2Served-x.V2Last).sum(),Time=x[k+'Sec'].mean()))
    save(pd.DataFrame(rows),'validation_summary.csv')
    return rows

def build():
    """生成离线报告并将所需表格、复现实验和生成脚本打包。"""
    t=inputs()
    rows=[]
    for name in ['ALL']+TOPS:
        x=t if name=='ALL' else t[t.Topology==name]
        rows.append(summary(x,name))
        for u,g in x.groupby('U'):
            rows.append(summary(g,name,u))
    assert len(rows)==54
    summary_table=pd.DataFrame(rows)
    save(summary_table,'groups.csv')
    stops,gates=diagnostics(t)
    trials=pilot(t)
    payload=dict(groups=rows,stops=stops,gates=gates,pilot=trials,valid=validation(t))
    # 关键结论与指定归档绑定，若数据更新则提醒重新核对正文。
    assert [t.Gap.sum(),t.Extra.sum(),t.Late.gt(0).sum(),t.Gap[t.Trigger].sum()]==[16055,2473,9826,11442]
    data=json.dumps(payload,default=float,allow_nan=False,separators=(',',':'))
    doc=(HERE/'template.html').read_text(encoding='utf8').replace('@@DATA@@',data)
    file=HERE/'动态边缘实验分析.html'
    file.write_text(doc,encoding='utf8')
    archive=HERE/'动态边缘实验报告.zip'
    with ZipFile(archive,'w',compression=ZIP_DEFLATED) as z:
        for f in [file,HERE/'template.html',HERE/'probe.m',HERE/'validate_width.m',HERE/'report.py',*sorted(HERE.glob('*.csv'))]:
            z.write(f,f.name)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():assert z.read(name)==(HERE/name).read_bytes()
    print(file,archive.stat().st_size)

if __name__=='__main__':
    assert __debug__
    build()
