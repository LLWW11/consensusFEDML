"""复核原始固定边缘整数模型，只读取归档，独立复算未认证行，保留整数解。"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

out=Path(__file__).resolve().parent
base=out.parent
root=base/'Results_intlinprog_bound'/'epoch1000'
names=['Metro','OPEN','USNET','Germany50','TA2']

def data():
    """逐拓扑读取固定快照并验证配对键。"""
    df=pd.concat([pd.read_csv(root/n/'snapshots.csv') for n in names],ignore_index=True)
    assert len(df)==40000 and not df.duplicated(['Topology','U','Round']).any()
    assert (df.Seed==20260710+df.Round).all() and df.groupby(['Topology','U']).size().eq(1000).all()
    return df

def inp(name):
    """加载与 MATLAB 相同的八片容量输入。"""
    return loadmat(base/'inputs'/(name+'.mat'),squeeze_me=True,struct_as_record=False)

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

def solve(s,i,u,limit=12,target=0,challenge=False,strengthen=False):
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
    lb=np.zeros(V)
    if target>0:
        # 若复核出满足门槛的整数解，门槛以下的解必然不更优。
        constraints.append(LinearConstraint(cost,-np.inf,-target))
        if target>9*(M-1):lb[x]=1
    options={'mip_rel_gap':0,'time_limit':limit}
    if challenge:
        options['threads']=1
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
    assert result.success and result.mip_gap==0 and abs(result.fun-result.mip_dual_bound)<1e-6,result.message
    v=np.rint(result.x).astype(int)
    assert np.max(abs(v-result.x))<=1e-5 and np.all((v>=0)&(v<=ub))
    av=A@v
    assert np.all((low<=av)&(av<=rhs)) and abs(cost@v-result.fun)<1e-6
    p=int(v[x].sum());d=max(np.flatnonzero(v[h])+1,default=0)
    assert np.array_equal(v[y],np.arange(8)<d) and 9*p-d==round(-result.fun) and 9*p-d>=target
    return p,d,v,int(round(-result.mip_dual_bound))

def audit():
    """单列本地复核数据，不回写服务器状态和时间。"""
    df=data()
    fail=df[df.Certified==0].sort_values('ExitFlag')
    print('SciPy',scipy.__version__,flush=True)
    folder=out/'solutions';folder.mkdir(exist_ok=True)
    for name,part in fail.groupby('Topology',sort=False):
        s=inp(name)
        for r in part.itertuples():
            i=r.Round-1;u=round(10*r.U)-1
            path=folder/f'{name}_{u+1}_{i+1}.npz'
            if path.exists():continue
            try:
                p,d,v,bound=solve(s,i,u,30)
                assert bound>=max(9*r.A5Served-r.A5Last,9*r.TwoStageServed-r.TwoStageLast)
                np.savez_compressed(path,served=p,last=d,bound=bound,vector=v.astype('uint16'),seed=r.Seed)
                print(name,u+1,i+1,p,d,bound,r.ObjVal,r.ObjBound,flush=True)
            except AssertionError as e:
                print('UNRESOLVED',name,u+1,i+1,e,flush=True)

if __name__=='__main__':
    audit()
