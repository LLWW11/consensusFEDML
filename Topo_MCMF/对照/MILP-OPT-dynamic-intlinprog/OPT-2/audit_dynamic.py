"""独立复核动态整数调度。原始 MAT 和计时只读，输出在各自的 audit 子目录。"""
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import maximum_flow,shortest_path

base=Path(__file__).resolve().parent
names=['Metro','OPEN','USNET','Germany50','TA2']

def graph(s,i,u):
    """按 MATLAB 列序构造时间展开弧，复用原模型变量编号。"""
    n=int(s['num_of_nodes']); c=int(s['Cloud'])-1
    edges=s['EdgeSet'].astype(int)-1; Q=len(edges); M=n-1; N=n*8
    cap=s['link_capacity'][:,:,i,u].T
    t,l=np.nonzero(cap)
    links=s['link_indices'][l].astype(int)-1
    wait=np.arange(N-n)
    a=np.r_[links%n+n*t,wait]; b=np.r_[links//n+n*t,wait+n]
    w=np.r_[cap[t,l],np.full(N-n,M+Q)]
    rd=(edges+np.arange(8)[:,None]*n).ravel()
    return n,c,Q,M,N,a,b,w,rd

def solve(s,i,u,budget,limit,target=0,challenge=False,strengthen=True):
    """独立构建原始八片 MILP。可选分数门槛只用于复查，须获得满足门槛的整数解。"""
    n,c,Q,M,N,a,b,w,rd=graph(s,i,u)
    E=len(a);R=len(rd);T=8
    clients=np.delete(np.arange(n),c);cloud=c+n*np.arange(T)
    dims=[M,E,E,R,R,T,T];V=sum(dims)
    x,f,g,z,hits,h,y=np.split(np.arange(V),np.cumsum(dims)[:-1])
    cost=np.zeros(V);cost[x]=-9;cost[y]=1
    ub=np.r_[np.ones(M),np.minimum(M,w),np.minimum(Q,w),np.ones(R),np.full(R,M),np.full(T,Q),np.ones(T)]
    ub[g[a%n==c]]=0
    rows=[];cols=[];values=[]
    def put(r,j,value):
        """批量添加稀疏约束项，同一位置按系数求和。"""
        rows.append(r);cols.append(j);values.append(np.full(len(j),value))
    # 接入流与代表流各自守恒，两类流在每条弧上共用容量。
    put(clients,x,1);put(a,f,-1);put(b,f,1);put(rd,hits,-1)
    put(N+rd,z,1);put(N+a,g,-1);put(N+b,g,1);put(N+cloud,h,-1)
    j=2*N
    put(j+np.arange(E),f,1);put(j+np.arange(E),g,1);j+=E
    put(j+np.arange(R)%Q,z,1);j+=Q
    for k in (1,-M):
        put(j+np.arange(R),z,k);put(j+np.arange(R),hits,-1 if k==1 else 1);j+=R
    put(j+np.arange(T),h,1);put(j+np.arange(T),y,-Q);j+=T
    put(j+np.arange(T-1),y[1:],1);put(j+np.arange(T-1),y[:-1],-1);j+=T-1
    put(j+np.arange(R),z,1);put(j+np.arange(R),np.repeat(y,Q),-1)
    rhs=np.r_[np.zeros(2*N),w,np.ones(Q),np.zeros(3*R+2*T-1)]
    low=np.full(len(rhs),-np.inf);low[:2*N]=0
    A=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(rhs),V)).tocsc()
    constraints=[LinearConstraint(A,low,rhs)]
    # 同一边缘只能开启一次，新增端口总数等于新增物理边缘数。
    if np.isfinite(budget):
        mask=~np.isin(rd%n+1,s['FixedSet'])
        cut=np.zeros(V);cut[z[mask]]=1
        constraints.append(LinearConstraint(cut,-np.inf,budget))
    lb=np.zeros(V)
    if target>0:
        # 若复核出满足门槛的整数解，门槛以下的解必然不更优。
        constraints.append(LinearConstraint(cost,-np.inf,-target))
        if target>9*(M-1):lb[x]=1
    options={'mip_rel_gap':0,'time_limit':limit}
    if strengthen:
        # 辅助证明时剔除不能回云的端口，加入每名客户端必须能到达已启用端口的约束。
        from scipy.sparse import csr_matrix, eye, hstack
        from scipy.sparse.csgraph import breadth_first_order
        rev=csr_matrix((np.ones(E),(b,a)),shape=(N,N))
        live=np.zeros(N,bool)
        for node in cloud:
            live[breadth_first_order(rev,node,return_predecessors=False)]=True
        ub[z[~live[rd]]]=0;ub[hits[~live[rd]]]=0;ub[g[~live[b]]]=0
        reaches=np.zeros((N,R),int)
        for q in np.flatnonzero(live[rd]):
            reaches[breadth_first_order(rev,rd[q],return_predecessors=False),q]=1
        C=hstack([eye(M),csr_matrix((M,2*E)),csr_matrix(-reaches[clients]),csr_matrix((M,R+2*T))])
        constraints.append(LinearConstraint(C,-np.inf,0))
    result=milp(cost,integrality=np.ones(V),bounds=Bounds(lb,ub),constraints=constraints,options=options)
    if challenge and result.status==2:
        return None
    if result.status==1:
        raise TimeoutError(result.message)
    assert result.success and result.mip_gap==0 and abs(result.fun-result.mip_dual_bound)<1e-6,result.message
    v=np.rint(result.x).astype(int)
    assert np.max(abs(v-result.x))<=1e-5 and np.all((v>=0)&(v<=ub))
    av=A@v
    assert np.all((low<=av)&(av<=rhs)) and abs(cost@v-result.fun)<1e-6
    p=int(v[x].sum());d=max(np.flatnonzero(v[h])+1,default=0)
    assert np.array_equal(v[y],np.arange(8)<d) and 9*p-d==round(-result.fun) and 9*p-d>=target
    return p,d,v,int(round(-result.mip_dual_bound))

def check(net,v,s,budget):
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
    edges=rd[z>0]%n+1
    added=np.setdiff1d(edges,s['FixedSet'])
    assert len(added)<=budget and len(np.unique(edges))==len(edges)
    return dict(Served=int(p),Last=int(d),Transport=100+16*d,Score=int(9*p-d),
                Groups=int(z.sum()),Largest=int(max(batch)),NewCount=len(added),
                Edges=' '.join(map(str,edges)),Added=' '.join(map(str,added)))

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


def validate_sample(s,row,i,u,budget):
    """回放当前预算的 MATLAB 稀疏解。达界则直接证明，否则检查能否提高至少一分。"""
    net=graph(s,i,u)
    if not row.ok:
        return None,None
    assert row.exitflag==1 and 0<=row.rawGap<=1e-6
    v=np.zeros(net[3]+2*len(net[5])+2*len(net[8])+16,int)
    ix=np.atleast_1d(row.indices).astype(int)-1
    assert len(np.unique(ix))==len(ix) and np.all((ix>=0)&(ix<len(v)))
    v[ix]=np.atleast_1d(row.values)
    m=check(net,v,s,budget)
    assert abs(m['Score']-row.objval)<1e-5 and m['Served']==row.metrics.Served and m['Last']==row.metrics.Last
    p,d=m['Served'],m['Last']
    upper=net[3] if p==net[3] else bound(net,8)
    assert upper>=p
    proved=p==upper and (d==0 or bound(net,d-1)<p)
    return m,proved

def save_table(path,records):
    """生成同目录临时表后替换，不写回 MATLAB 原始归档。"""
    temp=path.with_suffix('.tmp')
    pd.DataFrame(records).to_csv(temp,index=False,encoding='utf-8-sig')
    temp.replace(path)

def run_topology(root,name,budget,limit):
    """核对逐轮结果。缓存按预算、输入与结果内容隔离，超时轮重跑。"""
    snapshot=root/name/'snapshots.mat'
    source=base/'inputs'/(name+'.mat')
    raw=loadmat(snapshot,squeeze_me=True,struct_as_record=False)
    s=loadmat(source,squeeze_me=True,struct_as_record=False)
    config=raw['config'];count=int(config.epochs)
    assert config.budget==budget==raw['settings'].Budget and config.schema==5
    assert name==s['TopoOption']==raw['settings'].TopoOption
    for field in ['EdgeSet','FixedSet','topology_seed_matrix','time_axis','link_indices','Cloud']:
        assert np.array_equal(s[field],getattr(raw['settings'],field))
    cp=loadmat(root/name/'checkpoints'/'inputs.mat',variable_names=['cap'])
    assert np.array_equal(cp['cap'],s['link_capacity'])
    adj=np.zeros(int(s['num_of_nodes'])**2)
    adj[s['link_indices'].astype(int)-1]=1
    hops=shortest_path(adj.reshape((int(s['num_of_nodes']),-1),order='F'),indices=int(s['Cloud'])-1)
    pool=np.union1d(s['FixedSet'],np.flatnonzero((hops>=1)&(hops<=4))+1)
    assert np.array_equal(pool,s['EdgeSet'])
    rows=np.reshape(raw['rows'],(count,8))
    target=root/'audit'/name
    target.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(source.read_bytes()+snapshot.read_bytes()+Path(__file__).read_bytes()).hexdigest()
    progress=target/'verified.csv'
    cache={}
    if progress.exists():
        old=pd.read_csv(progress,keep_default_na=False)
        cache={(r['U'],r['Round']):r for r in old.to_dict('records') if r['Archive']==digest and r['Proof']!='pending'}
    result=[]
    for u in range(8):
        for i in range(count):
            row=rows[i,u]; key=((u+1)/10,i+1)
            if key in cache:
                result.append(cache[key]);continue
            start=time.perf_counter()
            rec=dict(Topology=name,U=key[0],Round=i+1,Seed=s['topology_seed_matrix'][i,u],Budget=budget,
                     ServerOK=int(row.ok),ServerWallSec=row.seconds,Workers=config.workers,Archive=digest)
            lower=0
            for k in ['FixedOpt','V2','DynamicTwo']:
                a=s[k]
                rec[k+'P']=a.Served[i,u];rec[k+'D']=a.Last[i,u]
                if k=='FixedOpt' or a.NewCount[i,u]<=budget:
                    lower=max(lower,9*int(a.Served[i,u])-int(a.Last[i,u]))
                if k=='DynamicTwo':rec['DynamicTwoEligible']=int(a.NewCount[i,u]<=budget)
            m,proved=validate_sample(s,row,i,u,budget)
            rec['ServerScore']=m['Score'] if m else np.nan
            try:
                proof='bound'
                if not proved:
                    # 目标为整数。若要求至少高一分的模型不可行，原目标已最优。
                    goal=m['Score']+1 if m else lower
                    ans=solve(s,i,u,budget,limit,goal,m is not None)
                    proof='checked'
                    if ans is not None:
                        p,d,v,score=ans
                        proof='corrected' if m else 'supplement'
                        m=check(graph(s,i,u),v,s,budget)
                        assert m['Score']==score and score>=goal
                        np.savez_compressed(target/f'u{u+1:02d}_r{i+1:04d}_{digest[:12]}.npz',vector=v.astype('uint16'),score=score)
                assert m is not None and m['Score']>=lower
                rec.update(m,Proof=proof)
            except TimeoutError:
                rec['Proof']='pending'
            rec['AuditSec']=time.perf_counter()-start
            result.append(rec)
            if len(result)%100==0:
                # 续跑中断时仍保留所有未遍历到的已验证缓存。
                save_table(progress,result+[r for k,r in cache.items() if k>key])
        save_table(progress,result+[r for k,r in cache.items() if k>key])
        print(name,key[0],len(result),flush=True)
    return pd.DataFrame(result)

def summary(table):
    """生成独立核验统计。未完整证明的分组屏蔽质量均值，计算时间独立列示。"""
    records=[]
    for name in [*table.Topology.unique(),'ALL']:
        a=table if name=='ALL' else table[table.Topology==name]
        for u in [j/10 for j in range(1,9)]+[0]:
            t=a[a.U==u] if u else a
            pending=int((t.Proof=='pending').sum())
            r=dict(Topology=name,U=u,N=len(t),Pending=pending,Corrected=int((t.Proof=='corrected').sum()),
                   Supplement=int((t.Proof=='supplement').sum()),Budget=t.Budget.iloc[0],
                   Formal=int(not pending and (t.Workers==40).all() and len(t)==1000*t.Topology.nunique()*t.U.nunique()),
                   ServerMeanSec=t.ServerWallSec.mean(),ServerP95Sec=t.ServerWallSec.quantile(.95),AuditSec=t.AuditSec.sum())
            if not pending:
                for field in ['Served','Last','NewCount','Groups','Transport','FixedOptP','V2P','DynamicTwoP']:
                    r[field]=t[field].mean()
                r['GainVsFixed']=(t.Served-t.FixedOptP).mean()
                for k in ['V2','DynamicTwo']:
                    part=t if k=='V2' else t[t.DynamicTwoEligible==1]
                    same=part.Served==part[k+'P']
                    r[k+'EligibleN']=len(part)
                    r[k+'CountLoss']=(part.Served-part[k+'P']).mean()
                    r[k+'CountOptimalRate']=same.mean()
                    r[k+'JointOptimalRate']=(same&(part.Last==part[k+'D'])).mean()
                    r[k+'Delay']=16*(part[k+'D']-part.Last)[same].mean()
            records.append(r)
    return records

def main():
    """默认检查当前目录五拓扑结果，支持单独复核选定拓扑或小样本路径。"""
    if not __debug__:raise RuntimeError('请启用 Python 断言')
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=base/'Results'/'epoch1000')
    parser.add_argument('--names',nargs='+',choices=names,default=names)
    parser.add_argument('--seconds',type=float,default=120)
    args=parser.parse_args()
    budget=float((base/'budget.txt').read_text(encoding='utf-8-sig').strip())
    assert budget in (2,np.inf) and args.seconds>0 and len(set(args.names))==len(args.names)
    t=pd.concat([run_topology(args.root,n,budget,args.seconds) for n in args.names],ignore_index=True)
    tag='_'.join(args.names)
    save_table(args.root/'audit'/('verified_'+tag+'.csv'),t)
    save_table(args.root/'audit'/('summary_'+tag+'.csv'),summary(t))
    print(t.Proof.value_counts())
    if (t.Proof=='pending').any():raise SystemExit('仍有未证明轮次，请增大 --seconds 后续跑。')

if __name__=='__main__':
    main()
