
import numpy as np, random
from collections import deque

class Dinic:
    def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
    def add(self,u,v,c):
        self.g[u].append([v,c,len(self.g[v])]); self.g[v].append([u,0,len(self.g[u])-1])
    def bfs(self,s,t):
        self.lv=[-1]*self.n; self.lv[s]=0; q=deque([s])
        while q:
            u=q.popleft()
            for v,c,r in self.g[u]:
                if c>0 and self.lv[v]<0: self.lv[v]=self.lv[u]+1; q.append(v)
        return self.lv[t]>=0
    def dfs(self,u,t,f):
        if u==t: return f
        while self.it[u]<len(self.g[u]):
            e=self.g[u][self.it[u]]; v,c,r=e
            if c>0 and self.lv[v]==self.lv[u]+1:
                d=self.dfs(v,t,min(f,c))
                if d>0: e[1]-=d; self.g[v][r][1]+=d; return d
            self.it[u]+=1
        return 0
    def maxflow(self,s,t):
        fl=0
        while self.bfs(s,t):
            self.it=[0]*self.n
            while True:
                f=self.dfs(s,t,10**9)
                if f==0: break
                fl+=f
        return fl

def cut_bound(NT,F,T,residual,clients,hops,reachable):
    bound=reachable
    fin=hops[np.isfinite(hops)]
    if fin.size==0: return bound
    for radius in range(0,int(fin.max())+1):
        sinkSide = hops<=radius
        crossing = (~sinkSide[F]) & sinkSide[T]
        bound=min(bound, int(sinkSide[clients].sum())+int(residual[crossing].sum()))
    return bound

def hops_rev(NT,F,T,residual,outlets):
    rev=[[] for _ in range(NT+1)]
    for u,v,c in zip(F,T,residual):
        if c>0: rev[v].append(u)
    h=np.full(NT+1,np.inf); q=deque()
    for o in outlets: h[o]=0.0; q.append(o)
    while q:
        u=q.popleft()
        for p in rev[u]:
            if not np.isfinite(h[p]): h[p]=h[u]+1; q.append(p)
    return h

def true_maxflow(NT,F,T,C,clients,outlets):
    M=len(clients); Q=len(outlets); src=NT+1; snk=NT+2
    nf=list(F)+[src]*M+list(outlets); nt=list(T)+list(clients)+[snk]*Q
    cap=list(C)+[1]*M+[10**6]*Q
    D=Dinic(max(max(nf),max(nt),snk)+1)
    for u,v,c in zip(nf,nt,cap):
        if c>0: D.add(int(u),int(v),int(c))
    return D.maxflow(src,snk)

# 随机单层图：n 节点，随机有向弧，容量 1..5
random.seed(20260714); np.random.seed(20260714)
viol=0; tight=0; loose=[]; trials=3000
for t in range(trials):
    n=random.randint(4,8); NT=n
    F=[];T=[];C=[]
    for u in range(1,n+1):
        for v in range(1,n+1):
            if u!=v and random.random()<0.45:
                F.append(u);T.append(v);C.append(random.randint(1,5))
    if not F: continue
    F=np.array(F);T=np.array(T);C=np.array(C,float)
    nc=random.randint(1,min(4,n-1))
    clients=sorted(random.sample(range(1,n+1),nc))
    outlets=[random.choice([x for x in range(1,n+1) if x not in clients])]
    h=hops_rev(NT,F,T,C,outlets)
    reach=int(np.isfinite(h[clients]).sum())
    b=cut_bound(NT,F,T,C,clients,h,reach)
    mf=true_maxflow(NT,F,T,C,clients,outlets)
    if b>mf: loose.append((b,mf))
    elif b<mf: viol+=1
    else: tight+=1

print("随机单层图 %d 次" % trials)
print("  bound < maxflow （上界被违反）:", viol)
print("  bound = maxflow （恰好紧）     :", tight)
print("  bound > maxflow （有效但偏松） :", len(loose))
if loose:
    d=[a-b_[1] if False else a[0]-a[1] for a in loose]
    print("  偏松时的平均间隙:", round(float(np.mean(d)),2), " 最大间隙:", max(d))
