"""汇总两套动态预算的可行下界和证明上界。所有差值按相同种子逐轮计算。"""
from verify import np,pd,ad,root,out,inputs,proofdir,json,getdata,sys
from tighten import initial
from scipy.io import loadmat
keys=['Topology','U','Round','Seed']

def archive():
    """对照原固定预算复核表和动态停止原因，按复合键逐行核对。"""
    t=inputs()
    v=pd.read_csv(root.parent/'对比3/配对复核/核对明细.csv')
    f=pd.read_csv(root.parent/'MILP-OPT-fixed-intlinprog-v2/分析_固定边缘最优对照/paired.csv')
    t=t.merge(v[keys+['VStop','VServed','DServed','VUpperAll','VLocalCalls','VIterations','DSearchServed','VNewRelays']],on=keys,validate='1:1')
    t=t.merge(f[keys+['WallSec','P','D']],on=keys,validate='1:1').rename(columns={'WallSec':'WallSec0'})
    assert len(t)==40000 and (t.Seed==20260710+t.Round).all() and (t.groupby(['Topology','U']).size()==1000).all()
    for a,b in [('VServed','V2Served'),('DServed','DynamicTwoServed'),('VUpperAll','UpperAll'),('FixedP','P'),('FixedD','D')]:
        assert (t[a]==t[b]).all()
    assert (t.V2NewCount<=2).all()
    return t.drop(columns=['VServed','DServed','VUpperAll','P','D'])

def collect(t,final):
    """读取独立证明，未定轮按已知方案和放宽人数界给出保守范围。"""
    completed={p.stem:p for p in proofdir.glob('*.json')}
    extra={p.stem:p for p in (out/'limits').glob('*.json')}
    items=[]
    for r in t.itertuples(index=False):
        u=round(10*r.U);i=r.Round
        tag=f'{r.Topology}_{u}_{i}_{r.Archive[:12]}'
        if r.Proof2==r.ProofAll==1:
            assert r.Score2==r.ScoreAll
            items.append(dict(Lo2=r.Score2,Hi2=r.Score2,LoAll=r.ScoreAll,HiAll=r.ScoreAll,State2='bound',StateAll='bound',Audit2=0,AuditAll=0,ExtraSec=0))
            continue
        a=json.loads(completed[tag].read_text()) if tag in completed else {}
        if final:assert a.get('State2') and a['Archive']==r.Archive
        b=json.loads(extra[tag].read_text()) if tag in extra else {}
        if final and 'pending' in a.values():assert b
        ans=dict(ExtraSec=b.get('ExtraSec',0))
        for k in ['All','2']:
            state=a.get('State'+k,'pending')
            ans['State'+k]=state
            ans['Audit'+k]=a.get('Audit'+k,0)
            lo=max(9*r.FixedP-r.FixedD,9*r.V2Served-r.V2Last,0 if k=='2' and r.DynamicTwoNewCount>2 else 9*r.DynamicTwoServed-r.DynamicTwoLast)
            for key in ['Score2','ScoreAll']:
                if key=='ScoreAll' and k=='2' and not r.NewCountAll<=2:continue
                if np.isfinite(getattr(r,key)):lo=max(lo,int(getattr(r,key)))
            lo=max(lo,a.get('Best'+k,-1),b.get('Lo'+k,-1))
            hi=min(max(0,9*r.UpperAll-1),b.get('Hi'+k,10**5),ans.get('HiAll',10**5))
            if state!='pending':
                assert lo==a['Best'+k]<=hi
                hi=lo
            assert lo<=hi
            ans['Lo'+k]=lo;ans['Hi'+k]=hi
        ans['LoAll']=max(ans['LoAll'],ans['Lo2'])
        assert ans['HiAll']>=ans['LoAll']
        items.append(ans)
    t=pd.concat([t,pd.DataFrame(items)],axis=1)
    for k in ['2','All']:
        lo=t['Lo'+k].astype(int);hi=t['Hi'+k].astype(int)
        p=t['PL'+k]=(lo+8)//9
        q=t['PH'+k]=(hi+8)//9
        t['Exact'+k]=lo.eq(hi)
        t['CountExact'+k]=p.eq(q)
        dmin=(9*p-hi).clip(lower=1).where(p>0,0)
        dmax=(9*p-lo).where(p==q,8)
        # 人数未定时，真实完成片仍不早于放宽模型首次能达到已知人数下界的时间片。
        if final:
            for j in t.index[(p!=q)&(p>0)]:
                net=ad.graph(getdata(t.Topology.iat[j]),t.Round.iat[j]-1,round(t.U.iat[j]*10)-1)
                dmin.iat[j]=next(v for v in range(1,9) if ad.bound(net,v)>=p.iat[j])
        assert (dmin<=dmax).all() and (dmax<=8).all()
        t['TL'+k]=100+16*dmin;t['TH'+k]=100+16*dmax
        t['Refuted'+k]=(lo>t['Score'+k])
        t['Recovered'+k]=(t['Certified'+k]==0)&t['Exact'+k]
    assert (t.Lo2>=9*t.FixedP-t.FixedD).all() and (t.LoAll>=t.Lo2).all()
    assert (t.Lo2>=9*t.V2Served-t.V2Last).all() and (t.LoAll>=9*t.DynamicTwoServed-t.DynamicTwoLast).all()
    t['BudgetL']=(t.PLAll-t.PH2).clip(lower=0)
    t['BudgetH']=t.PHAll-t.PL2
    t['V2LossL']=t.PL2-t.V2Served;t['V2LossH']=t.PH2-t.V2Served
    t['TwoLossL']=t.PLAll-t.DynamicTwoServed;t['TwoLossH']=t.PHAll-t.DynamicTwoServed
    t['BothExact']=t.Exact2&t.ExactAll
    t['FixedRecovery']=(t.FixedP-t.V2Served).clip(lower=0)
    return t

def summary(a):
    """固定分母统计全体的区间，分开列示已证明同人数样本的延迟。"""
    z=dict(N=len(a),Clients=a.Clients.mean(),FixedP=a.FixedP.mean(),FixedT=100+16*a.FixedD.mean(),FixedSec=a.WallSec0.mean())
    z['FixedFull']=(a.FixedP==a.Clients).mean()
    for m in ['TwoStage','A5','V2','DynamicTwo']:
        z[m+'P']=a[m+'Served'].mean()
        z[m+'T']=100+16*a[m+'Last'].mean()
        z[m+'Sec']=a[m+'Seconds'].mean()
        z[m+'Full']=(a[m+'Served']==a.Clients).mean()
    for col in ['PL2','PH2','PLAll','PHAll','TL2','TH2','TLAll','THAll','BudgetL','BudgetH','V2LossL','V2LossH','TwoLossL','TwoLossH','UpperAll','FixedRecovery']:
        z[col]=a[col].mean()
    for k,m in [('2','V2'),('All','DynamicTwo')]:
        for col in ['Certified','AtBound','Exact','CountExact','Refuted','Recovered','Audit']:
            z[col+k]=a[col+k].sum()
        wall=a['WallSec'+k];failed=a['Certified'+k]==0
        z['Failed'+k]=failed.sum()
        z['Timeout'+k]=(failed&(a['ExitFlag'+k]==2)).sum()
        z['FailedShare'+k]=wall[failed].sum()/wall.sum()
        z['MeanSec'+k]=wall.mean()
        for pct in [50,95,99]:z['P'+str(pct)+'Sec'+k]=wall.quantile(pct/100)
        z['CountWin'+k]=(a['PL'+k]>a[m+'Served']).sum()
        z['CountTie'+k]=(a['PH'+k]==a[m+'Served']).sum()
        z['JointTie'+k]=(a['Hi'+k]==9*a[m+'Served']-a[m+'Last']).sum()
        z['JointLoss'+k]=(a['Lo'+k]>9*a[m+'Served']-a[m+'Last']).sum()
        z['FullL'+k]=(a['PL'+k]==a.Clients).mean()
        z['FullH'+k]=(a['PH'+k]==a.Clients).mean()
        eq=a[a['Exact'+k]&(a['PL'+k]==a[m+'Served'])]
        delay=100+16*eq[m+'Last']-eq['TL'+k]
        assert (delay>=0).all()
        z['EqualN'+k]=len(eq);z['EqualDelay'+k]=delay.mean();z['SlowerN'+k]=(delay>0).sum()
    z['ExtraSec']=a.ExtraSec.sum()
    z['BothExact']=a.BothExact.sum()
    z['BudgetCountWin']=(a.BudgetL>0).sum()
    z['BudgetCountTie']=(a.BudgetH==0).sum()
    z['BudgetStrict']=(a.LoAll>a.Hi2).sum()
    s=a[a.BothExact&(a.PL2==a.PLAll)]
    z['BudgetEqualN']=len(s)
    z['BudgetEqualSaving']=(s.TL2-s.TLAll).mean()
    z['BudgetFaster']=(s.TL2>s.TLAll).sum()
    z['V2BelowFixed']=(a.V2Served<a.FixedP).sum()
    z['V2AboveFixed']=(a.V2Served>a.FixedP).sum()
    z['TwoAbove2']=(a.DynamicTwoNewCount>2).sum()
    z['TwoMinusV2']=(a.DynamicTwoServed-a.V2Served).sum()
    z['NetVsFixedL']=(a.PL2-a.FixedP).sum()
    z['NetVsFixedH']=(a.PH2-a.FixedP).sum()
    return z

def save(a,name):
    """保存带编码标记的表，方便表格软件直接打开。"""
    a.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')

def main(final):
    """生成总体、分拓扑、分利用率、分停止原因和逐轮异常清单。"""
    a=collect(archive(),final)
    rows=[]
    for n in ad.names+['ALL']:
        t=a if n=='ALL' else a[a.Topology==n]
        for u in [j/10 for j in range(1,9)]+[0]:
            rows.append(dict(Topology=n,U=u,**summary(t if not u else t[t.U==u])))
    totals=pd.DataFrame(rows)
    print(totals.tail(1).T.to_string())
    assert len(totals)==54
    save(a,'paired');save(totals,'summary')
    save(a[~a.BothExact],'pending')
    save(a[a.Refuted2|a.RefutedAll|(a.Certified2==0)|(a.CertifiedAll==0)],'exceptions')
    stops=[]
    for typ,group in [('stop',a.VStop),('new',a.V2NewCount),('two',a.DynamicTwoNewCount>2),('zone',a.Topology.isin(['Germany50','TA2'])&(a.U>=.7)),('load',a.U>=.7)]:
        for val,t in a.groupby(group):stops.append(dict(Type=typ,Value=val,**summary(t)))
    save(pd.DataFrame(stops),'segments')

if __name__=='__main__':
    assert __debug__
    main('--preview' not in sys.argv)
