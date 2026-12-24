"""本地从已复核归档提取可行解，并交叉检验三个 TA2 快照。服务器无需运行。"""
import sys,time,warnings
import numpy as np
from pathlib import Path
import pandas as pd
from scipy.io import loadmat,savemat
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order,maximum_flow
out=Path(__file__).parent.parent
root=out.parent
sys.path.insert(0,str(root/'OPT-2'))
import audit_dynamic as ad
warnings.filterwarnings('ignore',message='Unrecognized options.*')
s=loadmat(root/'OPT-2/inputs/TA2.mat',squeeze_me=True,struct_as_record=False)
def cuts(net):
 """计算容量为一的必经弧上游的单聚合点人数界。"""
 from scipy.sparse.csgraph import breadth_first_order,maximum_flow
 n,c,Q,M,N,a,b,w,rd=net
 def cover(skip):
  """删弧后反向搜索。"""
  keep=np.arange(len(a))!=skip
  rev=csr_matrix((np.ones(sum(keep)),(b[keep],a[keep])),shape=(N,N))
  yes=np.zeros(N,bool)
  yes[breadth_first_order(rev,c+7*n,return_predecessors=False)]=True
  return yes
 live=cover(-1)
 for i in np.where((w==1)&live[a]&live[b])[0]:
  dom=live&~cover(i)
  src=np.flatnonzero(dom[:n])
  if len(src)<=1:continue
  inside=dom[a]&dom[b]
  gr=csr_matrix((np.r_[w[inside],np.ones(len(src),int)],(np.r_[a[inside],np.full(len(src),N)],np.r_[b[inside],src])),shape=(N+1,N+1))
  vals=[(maximum_flow(gr,N,int(k)).flow_value,k) for k in rd[dom[rd]]]
  val=max([1]+[v for v,_ in vals])
  yield (i,src,val,vals)

class Stop(Exception):
 """模型构造器回传状态和整数向量。"""
def trial(idx,p,limit,budget=np.inf,d=8):
 """采用支配割优化的可行性检验。"""
 net=ad.graph(s,idx,5)
 n,c,Q,M,N,a,b,w,rd=net
 E=len(a);R=len(rd)
 clients=np.delete(np.arange(n),c)
 def replace(cost,integrality,bounds,constraints,options):
  """使用强化后的约束。"""
  V=len(cost)
  x,f,g,z,hits,h,y=np.split(np.arange(V),np.cumsum([M,E,E,R,R,8]))
  ub=bounds.ub.copy();lb=bounds.lb.copy()
  live=np.zeros(N,bool)
  rev=csr_matrix((np.ones(E),(b,a)),shape=(N,N))
  live[breadth_first_order(rev,c+(d-1)*n,return_predecessors=False)]=True
  ub[x[~live[clients]]]=0
  ub[f[~live[b]]]=0;ub[g[~live[b]]]=0
  ub[z[~live[rd]]]=0;ub[hits[~live[rd]]]=0
  ub[y[d:]]=0;ub[h[d:]]=0;lb[y[:d]]=1
  if p==ub[x].sum():lb[x]=ub[x]
  row=np.zeros(V);row[x]=1
  constraints.append(LinearConstraint(row,p,np.inf))
  for i,src,val,vs in cuts(net):
   row=np.zeros(V);row[x[np.isin(clients,src)]]=1
   constraints.append(LinearConstraint(row,-np.inf,val))
   need=p-ub[x].sum()+len(src)
   if need>=2:
    lb[g[i]]=1;ub[f[i]]=0
    row=np.zeros(V)
    row[z[np.isin(rd,[k for v,k in vs if v>=need])]]=1
    constraints.append(LinearConstraint(row,1,np.inf))
  integrality[:]=0;integrality[g]=1;integrality[z]=1
  cost[:]=0;cost[z]=1
  options.update(threads=1)
  res=milp(cost,integrality=integrality,bounds=Bounds(lb,ub),constraints=constraints,options=options)
  print('status',idx+1,p,res.status,res.message,res.fun,flush=True)
  v=None
  if res.x is not None:
   print('maxfrac',np.max(abs(res.x-np.rint(res.x))),flush=True)
   v=np.rint(res.x).astype(int)
   v[y]=np.arange(8)<max(np.flatnonzero(v[h])+1,default=0)
   print(ad.check(net,v,s,budget),flush=True)
  raise Stop(res.status,v)
 ad.milp=replace
 try:ad.solve(s,idx,5,budget,limit,0,False,False)
 except Stop as e:return e.args

def build():
    """如实保存可行见证、独立核验来源和处理时间，按输入序号和预算匹配。"""
    data=loadmat(out/'repair_inputs.mat',simplify_cells=True)
    tab=pd.read_csv(root/'分析_动态最优对照/paired.csv')
    assert len(tab)==40000 and np.array_equal(data['sampleIds'],np.where(~tab.BothExact)[0]+1)
    warm=np.empty((40000,2),object)
    warm.fill(np.array([],dtype=np.uint32))
    proved=np.zeros((40000,2))
    seconds=np.zeros((40000,2))
    seen=0
    for name in ad.names:
        orig=loadmat(root/'OPT-2/inputs'/(name+'.mat'),squeeze_me=True,struct_as_record=False)
        for arm in ['2','All']:
            rows=loadmat(root/('OPT-'+arm)/'Results/epoch1000'/name/'snapshots.mat',squeeze_me=True,struct_as_record=False)['rows']
            for i,r in tab[(tab.Topology==name)&~tab.BothExact].iterrows():
                idx=r.Round-1;u=round(r.U*10)-1
                a=rows[idx,u]
                if not a.ok:continue
                net=ad.graph(orig,idx,u)
                v=np.zeros(net[3]+2*len(net[5])+2*len(net[8])+16,int)
                v[np.atleast_1d(a.indices).astype(int)-1]=np.atleast_1d(a.values)
                m=ad.check(net,v,orig,2 if arm=='2' else np.inf)
                for col,k in enumerate(['2','All']):
                    if r['Exact'+k] or m['Score']!=r['Lo'+k] or (col==0 and m['NewCount']>2):continue
                    if not warm[i,col].size:
                        warm[i,col]=compress(v);seen+=1
    print('归档见证',seen,flush=True)
    original=ad.milp
    for idx,p,score in [(4,63,562),(32,48,421),(125,37,320)]:
        start=time.perf_counter()
        i=tab.index[(tab.Topology=='TA2')&(tab.U==.6)&(tab.Round==idx+1)].item()
        status,v=trial(idx,p,120)
        ad.milp=original
        if idx==4:
            assert v is not None
            m=ad.check(ad.graph(s,idx,5),v,s,np.inf)
            assert m['Score']==score and ad.bound(ad.graph(s,idx,5),8)==63 and ad.bound(ad.graph(s,idx,5),4)<63
            warm[i,1]=compress(v)
            proved[i,1]=1
        else:
            # 用未加单弧割的完整八片模型独立挑战，再利用可行域包含关系传递上界。
            assert status==2 and ad.solve(s,idx,5,np.inf,120,score+1,True) is None
            for col in [0,1]:
                assert warm[i,col].size and tab.iloc[i][['Lo2','LoAll'][col]]==score
                proved[i,col]=2
        seconds[i,1]=time.perf_counter()-start
        print(idx+1,score,seconds[i,1],flush=True)
    subset=data['sampleIds'].astype(int)-1
    savemat(out/'witnesses.mat',dict(ids=subset+1,proof=proved[subset],vectors=warm[subset],offlineSec=seconds[subset]),do_compression=True)

def compress(v):
    """以 MATLAB 一基下标存储非零整数项。"""
    ix=np.flatnonzero(v)
    return np.c_[ix+1,v[ix]].astype(np.uint32)

if __name__=='__main__':
    assert __debug__
    build()
