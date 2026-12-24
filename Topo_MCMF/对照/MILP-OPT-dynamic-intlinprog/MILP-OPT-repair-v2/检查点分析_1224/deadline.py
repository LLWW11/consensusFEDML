"""用独立的固定截止片子问题检查最后一轮的最大人数和最早交付时间。"""
from crosscheck import root,out,ad,source,np,sys,time
sys.path.insert(0,str(root/'offline'))
from prepare import cuts,milp,Bounds,LinearConstraint,csr_matrix,breadth_first_order
class Stop(Exception):
 """模型构造器回传状态和整数向量。"""
def trial(s,idx,u,p,limit,budget=np.inf,d=8):
 """采用支配割优化的可行性检验。"""
 net=ad.graph(s,idx,u)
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
   need=p-ub[x].sum()+ub[x[np.isin(clients,src)]].sum()
   if need>=2:
    lb[g[i]]=1;ub[f[i]]=0
    row=np.zeros(V)
    row[z[np.isin(rd,[k for v,k in vs if v>=need])]]=1
    constraints.append(LinearConstraint(row,1,np.inf))
  integrality[:]=0;integrality[g]=1;integrality[z]=1
  cost[:]=0;cost[x]=-1
  options.update(threads=1)
  res=milp(cost,integrality=integrality,bounds=Bounds(lb,ub),constraints=constraints,options=options)
  print('status',idx+1,p,res.status,res.message,res.fun,flush=True)
  v=None
  if res.x is not None:
   if np.max(abs(res.x-np.rint(res.x)))>1e-5:raise Stop(res.status,None)
   v=np.rint(res.x).astype(int)
   v[y]=np.arange(8)<max(np.flatnonzero(v[h])+1,default=0)
   print(ad.check(net,v,s,budget),flush=True)
  if res.status==0:assert res.mip_gap==0 and abs(res.fun-res.mip_dual_bound)<1e-6
  raise Stop(res.status,v)
 ad.milp=replace
 try:ad.solve(s,idx,u,budget,limit,0,False,False)
 except Stop as e:return e.args


if __name__=='__main__':
    assert __debug__
    d,p=map(int,sys.argv[1:3])
    start=time.perf_counter()
    code,v=trial(source('TA2'),271,7,p,240,np.inf,d)
    print('截止片',d,'门槛人数',p,'返回码',code,'秒',time.perf_counter()-start)
    np.savez_compressed(out/f'deadline_{d}_{p}.npz',code=code,vector=v if v is not None else np.array([]),seconds=time.perf_counter()-start)
