"""回放所有检查点的输入、判定轨迹、拆分叶数与原始整数向量。保留源文件。"""
from crosscheck import out,root,folder,source,raw,ad,np,pd
from functools import lru_cache

def vector(a,net):
    """按一基索引还原原始 MATLAB 向量。"""
    v=np.zeros(net[3]+2*len(net[5])+2*len(net[8])+16,int)
    ix=np.atleast_1d(a['ix']).astype(int)-1
    assert len(set(ix))==len(ix) and np.all((ix>=0)&(ix<len(v)))
    v[ix]=a['values']
    return v

def replay(r,b):
    """逐轮检查容量、预算和分数，并确认每次排除区间都有对应的失败状态。"""
    path=folder/('OPT-'+r.k)/(r.key+'.mat')
    a=raw(path);j=a['job'];s=source(r.top)
    budget=2 if r.k=='2' else np.inf
    assert j['key']==r.key and j['id']==r.i and j['seed']==b.Seed and j['s']['Budget']==budget
    assert (r.top,r.u,r.r)==(b.Topology,round(b.U*10),b.Round)
    assert np.array_equal(j['cap'],s['link_capacity'][:,:,r.r-1,r.u-1])
    for k in ['link_indices','EdgeSet','FixedSet','Cloud','num_layers','num_of_nodes']:
        assert np.array_equal(j['s'][k],s[k])
    assert a['lo']==r.lo and a['hi']==r.hi and a['done']==r.ok
    assert j['lo']==b['Lo'+r.k]<=a['lo']<=a['hi']<=b['Hi'+r.k]==j['hi']
    assert not b['Exact'+r.k]
    net=ad.graph(s,r.r-1,r.u-1)
    @lru_cache(None)
    def bound(d):
        """按截止片重建接入流上界。"""
        return ad.bound(net,d)
    assert bound(8)==j['upper']==b.UpperAll
    if a['done']:assert not r.q and a['lo']==a['hi'] and not r.err and np.size(a['ix'])
    m={}
    if np.size(a['ix']):
        m=ad.check(net,vector(a,net),s,budget)
        assert m['Score']==a['lo']
        if a['done']:
            for k in ['Served','Last','Groups','NewCount']:
                assert m[k]==a['metrics'][k]
    if not j['proof']:
        lo=int(j['lo']);hi=int(j['hi'])
        trace=np.array(a['trace'],dtype=float).reshape(-1,8)
        closed=np.array(a['closed'],dtype=int).reshape(-1,2)
        assert len(trace)==len(closed)
        for line,cl in zip(trace,closed):
            low=(lo+8)//9;high=(hi+8)//9
            d0=9*high-int(line[1])
            assert 1<=d0<=8 and bound(d0)>=high
            if line[1]<hi:assert bound(d0-1)<high
            hi=min(hi,9*high-d0)
            assert [lo,hi]==list(line[:2])
            p,d=map(int,line[2:4])
            if low<high:assert p==(low+high+1)//2 and d==8
            else:assert p==low and d==(18*low-lo-hi)//2
            if (line[4:6]==-2).all():
                assert cl[1]==cl[0]+1
                hi=9*(p-1)-1 if low<high else 9*p-d-1
            else:
                assert np.isin(line[4:6],[1,2]).any() and max(lo,9*p-d)<=line[6]<=hi
                lo=int(line[6])
            assert list(line[6:])==[lo,hi] and lo<=hi
        assert a['lo']==lo and a['hi']<=hi
        if a['hi']<hi:
            high=(hi+8)//9;d0=9*high-a['hi']
            assert bound(d0-1)<high<=bound(d0)
        if not a['done']:
            assert r.q==1+r.split-r.leaf
    return [m.get('NewCount',np.nan),m.get('Groups',np.nan),a.get('oldSeconds',0)]

if __name__=='__main__':
    assert __debug__
    t=pd.read_csv(out/'snapshot.csv',keep_default_na=False)
    b=pd.read_csv(root.parent/'分析_动态最优对照/paired.csv')
    assert len(t)==3165 and not t.duplicated(['i','k']).any() and len(b)==40000
    records=[]
    for r in t.itertuples():
        try:records.append(replay(r,b.iloc[r.i-1]))
        except Exception:
            print('核验失败',r.key,flush=True)
            raise
    t[['new','groups','old']]=records
    t.to_csv(out/'replayed.csv',index=False,encoding='utf-8-sig')
    print('回放通过',len(t),'整数向量',t.new.notna().sum(),flush=True)
