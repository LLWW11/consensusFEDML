"""合并旧配对分析与本次独立复核结果，只写入本次分析目录。"""
from crosscheck import out, root, source, ad, np, pd
from scipy.io import savemat, loadmat

def save_csv(df,name):
    """以 Excel 可识别的中文编码保存明细。"""
    df.to_csv(out/name,index=False,encoding='utf-8-sig',float_format='%.10g')

def summarize(df,top,u):
    """统计快照等权均值，额外保留同人数时的延迟比较。"""
    eq=df.PAll==df.P2
    return dict(Topology=top,U=u,N=len(df),FixedP=df.FixedP.mean(),V2=df.V2Served.mean(),
                DynamicTwo=df.DynamicTwoServed.mean(),P2=df.P2.mean(),PAll=df.PAll.mean(),
                Transport2=df.Transport2.mean(),TransportAll=df.TransportAll.mean(),
                FullRate2=(df.P2==df.Clients).mean(),FullRateAll=(df.PAll==df.Clients).mean(),
                Gain2VsV2=(df.P2-df.V2Served).mean(),GainAllVs2=(df.PAll-df.P2).mean(),
                MorePeople=(~eq).sum(),EqualPeopleFaster=(eq & (df.D2>df.DAll)).sum(),
                SamePeopleTimeSaved=(df.Transport2-df.TransportAll)[eq].mean())

def merge():
    """核对新解、替换旧区间，并检查每轮各预算可行域的包含关系。"""
    b=pd.read_csv(root.parent/'分析_动态最优对照'/'paired.csv')
    t=pd.read_csv(out/'replayed.csv',keep_default_na=False)
    assert len(t)==3165 and not t.err.any() and not t.duplicated(['i','k']).any()
    assert len(b)==40000 and not b.duplicated(['Topology','U','Round']).any()
    assert (b.groupby(['Topology','U']).size()==1000).all()
    data=b[['Topology','U','Round','Seed','Clients','FixedP','FixedD','V2Served','V2Last',
            'VStop','DynamicTwoServed','DynamicTwoLast','DynamicTwoNewCount']].copy()
    for k in ['2','All']:
        rows=t[t.k==k]
        assert set(rows.i-1)==set(b.index[~b['Exact'+k]])
        assert (b.loc[b['Exact'+k],'Lo'+k]==b.loc[b['Exact'+k],'Hi'+k]).all()
        data['Score'+k]=b['Lo'+k].astype(int)
        data['Source'+k]='paired/'+b['State'+k]
        data['InitialWallSec'+k]=b['WallSec'+k]
        data['RepairV2Sec'+k]=np.nan
        data['LocalLastSec'+k]=np.nan
        data.loc[rows.i-1,'RepairV2Sec'+k]=rows.sec.values
        done=rows[rows.ok==1]
        assert (done.lo==done.hi).all()
        data.loc[done.i-1,'Source'+k]=('repair/'+done.src).values
        data.loc[done.i-1,'Score'+k]=done.lo.values
    detail=[];vectors={}
    for r in t[t.ok==0].itertuples():
        # 原八片图逐弧复查独立求解结果。保存向量供后续研究使用。
        with np.load(out/'evidence'/(r.key+'.npz')) as e:
            v=e['vector'].astype(int)
            s=source(r.top)
            m=ad.check(ad.graph(s,r.r-1,r.u-1),v,s,2 if r.k=='2' else np.inf)
            assert m['Score']==e['score'] and r.lo<=m['Score']<=r.hi
            assert data.loc[r.i-1,'Seed']==20260710+r.r
            assert data.loc[r.i-1,'Topology']==r.top and data.loc[r.i-1,'U']==r.u/10
            sec=float(e['seconds'])
            vectors[r.key.replace('-','_')]=v.astype(np.uint16)
        status='challenge_infeasible' if r.witness and r.lo==m['Score'] else 'optimal'
        data.loc[r.i-1,['Score'+r.k,'Source'+r.k,'LocalLastSec'+r.k]]=[m['Score'],'local/'+status,sec]
        detail.append(dict(Key=r.key,Topology=r.top,U=r.u/10,Round=r.r,Arm='OPT-'+r.k,
            Lo=r.lo,Hi=r.hi,Probes=r.calls,Decisions=r.steps,OpenNodes=r.q,MinDepth=r.mind,
            RepairV2Sec=r.sec,IntlinprogSec=r.solver,LocalLastSec=sec,Proof=status,
            GainP=m['Served']-(r.lo+8)//9,GainScore=m['Score']-r.lo,**m))
        if m['NewCount']<=2:assert m['Score']<=data.loc[r.i-1,'Score2']
    for k in ['2','All']:
        score=data['Score'+k]
        data['P'+k]=(score+8)//9
        data['D'+k]=9*data['P'+k]-score
        data['Transport'+k]=100+16*data['D'+k]
        assert (data['P'+k]<=b.UpperAll).all() and (data['D'+k].eq(0)==data['P'+k].eq(0)).all()
    # 预算放宽后分数不得降低，并检查同预算下的启发式下界。
    assert (data.ScoreAll>=data.Score2).all()
    assert (data.Score2>=9*b.FixedP-b.FixedD).all() and (data.Score2>=9*b.V2Served-b.V2Last).all()
    dyn=9*b.DynamicTwoServed-b.DynamicTwoLast
    assert (data.ScoreAll>=dyn).all() and ((b.DynamicTwoNewCount>2)|(data.Score2>=dyn)).all()
    detail=pd.DataFrame(detail)
    assert len(detail)==len(vectors)==28
    save_csv(detail,'remaining_28.csv')
    save_csv(data,'paired.csv')
    summary=[summarize(data,'ALL','ALL')]
    summary.extend(summarize(g,t,'ALL') for t,g in data.groupby('Topology',sort=False))
    summary.extend(summarize(g,'ALL',u) for u,g in data.groupby('U'))
    summary.extend(summarize(g,t,u) for (t,u),g in data.groupby(['Topology','U'],sort=False))
    save_csv(pd.DataFrame(summary),'summary.csv')
    # 明确三维数组顺序，回读后再与源表逐元素比对。
    tops=list(data.Topology.unique())
    loads=sorted(data.U.unique())
    assert len(loads)==8 and len(tops)==5
    mat=dict(Topology=np.array(tops,dtype=object),U=np.array(loads),Round=np.arange(1,1001),Evidence=vectors)
    for field in ['P2','PAll','D2','DAll','Transport2','TransportAll','Score2','ScoreAll']:
        cube=np.zeros((1000,8,5),dtype=np.int32)
        for j,top in enumerate(tops):
            x=data[data.Topology==top].pivot(index='Round',columns='U',values=field)
            assert list(x.index)==list(range(1,1001)) and list(x.columns)==loads
            cube[:,:,j]=x.values
        mat[field]=cube
    path=out/'补齐结果.mat'
    savemat(path,mat,do_compression=True,oned_as='column')
    read=loadmat(path,simplify_cells=True)
    for name,value in mat.items():
        if name!='Evidence':assert np.array_equal(read[name],value)
    for name,v in vectors.items():assert np.array_equal(read['Evidence'][name],v)
    print(summary[0],flush=True)
    print(detail.groupby(['Proof','Arm']).size(),detail.GainP.sum(),(detail.GainP>0).sum())
    print(detail[['Key','Lo','Hi','Score','Served','Last','Transport','GainP','Proof']].to_string(index=False))

if __name__=='__main__':
    assert __debug__
    merge()
