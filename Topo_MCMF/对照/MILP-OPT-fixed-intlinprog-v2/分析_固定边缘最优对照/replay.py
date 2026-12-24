"""逐轮检查稀疏解、配对输入与达界证明，输出核查记录及实际批次时间。"""
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.io import loadmat
from audit import data,root,inp,graph,out,names

def check(net,v):
    """在原始网络上检查注入、容量共享、守恒、组数、回云与截止时间片。"""
    n,c,Q,M,N,a,b,w,rd=net
    E=len(a); R=len(rd)
    x,f,g,z,batch,h,y=np.split(v,np.cumsum([M,E,E,R,R,8]))
    assert np.all(v>=0) and max(x)<=1 and max(z)<=1 and max(y)<=1
    assert np.all(f+g<=w) and max(f)<=M and max(g)<=Q and not g[a%n==c].any()
    assert np.array_equal(batch>0,z>0) and max(batch)<=M and max(z.reshape(8,Q).sum(axis=0))<=1
    access=np.bincount(a,f,N)-np.bincount(b,f,N)
    access[rd]+=batch
    assert np.array_equal(access[:n],np.insert(x,c,0)) and not access[n:].any()
    back=np.bincount(a,g,N)-np.bincount(b,g,N)
    back[rd]-=z;back[c::n]+=h
    assert not back.any()
    p=x.sum(); d=max(np.flatnonzero(h)+1,default=0)
    assert np.array_equal(y,np.arange(8)<d) and p==batch.sum() and h.sum()==z.sum() and (p==0)==(d==0)
    return int(p),int(d),int(z.sum()),int(max(batch))

def bound(net,d):
    """以反向可达端口作为接入汇点，删除代表流容量冲突后求截止片人数上界。"""
    if d==0:return 0
    n,c,Q,M,N,a,b,w,rd=net
    yes=np.zeros(N,bool);yes[c:n*d:n]=True
    while True:
        prev=yes.sum()
        yes[a[yes[b]]]=True
        if prev==yes.sum():break
    ports=rd[yes[rd]]
    if not len(ports):return 0
    to=np.r_[b,np.delete(np.arange(n),c),np.full(len(ports),N+1)]
    fr=np.r_[a,np.full(M,N),ports]
    cap=np.r_[w,np.ones(M,int),np.full(len(ports),M)]
    mat=csr_matrix((cap,(fr,to)),shape=(N+2,N+2))
    return int(maximum_flow(mat,N,N+1).flow_value)

def replay(n,t):
    """读取服务器归档并核对每轮计时、目标、相同输入和达界条件。"""
    s=inp(n)
    mat=loadmat(root/n/'snapshots.mat',squeeze_me=True,struct_as_record=False)
    cp=loadmat(root/n/'checkpoints'/'inputs.mat',squeeze_me=True,struct_as_record=False)
    assert np.array_equal(cp['cap'],s['link_capacity'])
    cfg=mat['config']
    assert cfg.epochs==1000 and cfg.workers==40 and cfg.batchSize==1000 and cfg.schema==4
    assert 'R2023b' in cfg.matlab and cfg.timing_scope=='solver_call_wall_seconds'
    assert np.all(mat['pool_size']==40) and mat['rows'].shape==(1000,8)
    t=t.sort_values(['U','Round'])
    for tag in ['TwoStage','A5']:
        for col in ['Served','Transport','Last','Seconds','Groups','Aggregation']:
            assert np.allclose(t[tag+col],getattr(s[tag],col).T.ravel())
    results=[];batches=[]
    for u,hist in enumerate(mat['batches']):
        for j,(attempted,passed,elapsed,workers) in enumerate(np.atleast_2d(hist)):
            batches.append([n,(u+1)/10,j+1,int(attempted),int(passed),elapsed,int(workers)])
    for r in t.itertuples():
        i=r.Round-1;u=round(r.U*10)-1
        row=mat['rows'][i,u]
        assert row.ok==r.Certified and abs(row.seconds-r.WallSec)<1e-7 and s['topology_seed_matrix'][i,u]==r.Seed
        assert row.status==r.Status and row.attempts==r.Attempts
        if not row.ok: continue
        assert row.exitflag==1 and row.rawGap==0 and abs(row.objbound-r.Objective)<1e-5
        assert abs(row.seconds-mat['solver_seconds_HFLSnF_fix'][i,u])<1e-7
        net=graph(s,i,u)
        v=np.zeros(net[3]+2*len(net[5])+2*len(net[8])+16,int)
        v[np.atleast_1d(row.indices).astype(int)-1]=np.atleast_1d(row.values)
        p,d,groups,largest=check(net,v)
        assert (p,d,groups,largest)==(r.Served,r.Last,r.Groups,r.Largest)
        assert r.Objective==9*p-d and r.Transport==100+16*d and r.Aggregation==2*(groups+largest)
        assert r.Objective>=max(9*r.A5Served-r.A5Last,9*r.TwoStageServed-r.TwoStageLast)
        assert (not row.atBound) or (row.upper[-1]==p and row.upper[d-2]<p if d>=2 else row.upper[-1]==p)
        # 全员时总人数上界已显然成立。其余快照用八片放宽图复核。
        top=M=net[3]
        if p<M:top=bound(net,8)
        assert top==row.upper[-1] and p<=top
        early=bound(net,d-1) if d>1 else 0
        if d>1:assert early==row.upper[d-2]
        tight=(p==top and (p==0 or early<p))
        assert not row.atBound or tight
        results.append([n,r.U,r.Round,r.Seed,p,d,top,early,int(tight)])
    print(n,len(results),sum(v[-1] for v in results),flush=True)
    pd.DataFrame(results,columns='Topology U Round Seed Served Last Upper8 UpperPrevious Tight'.split()).to_csv(out/f'replay_{n}.csv',index=False)
    pd.DataFrame(batches,columns='Topology U Run Attempted Certified Elapsed Workers'.split()).to_csv(out/f'batches_{n}.csv',index=False)

if __name__=='__main__':
    df=data()
    for n in sys.argv[1:] or names:
        replay(n,df[df.Topology==n])
