"""对独立求解尚未结束的轮次，按指定截止片求最大人数，分开给出人数和时间的界。"""
from verify import ad,np,pd,Pool,inputs,proofdir,out,getdata,milp,Bounds,json,time,sys
from scipy.optimize import LinearConstraint
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

class Completed(Exception):
    """在构造完原始约束后，返回独立截止片问题的结果。"""

def probe(s,i,u,k,d,need,limit):
    """剔除非活跃弧，收紧大常数。给定整数代表流和收集口后，接入问题为整数网络流。"""
    net=ad.graph(s,i,u)
    n,c,Q,M,N,a,b,w,rd=net
    rev=coo_matrix((np.ones(len(a)),(b,a)),shape=(N,N)).tocsr()
    live=np.zeros(N,bool)
    if d:live[breadth_first_order(rev,c+n*(d-1),return_predecessors=False)]=True
    if d<1 or live[:n].sum()-1<need:return 'impossible',None
    def fixed(cost,integrality,bounds,constraints,options):
        """固定截止前缀，优化人数。整数候选另经原网络回放，超时只保留可行见证。"""
        ub=bounds.ub.copy();lb=bounds.lb.copy()
        x,f,g,z,hits,h,y=np.split(np.arange(len(ub)),np.cumsum([M,len(a),len(a),len(rd),len(rd),8]))
        ub[x[~np.delete(live[:n],c)]]=0
        ub[f[~live[b]]]=0;ub[g[~live[b]]]=0
        ub[z[~live[rd]]]=0;ub[hits[~live[rd]]]=0
        ub[h[d:]]=0;ub[y[d:]]=0;lb[y[:d]]=1
        if need==int(ub[x].sum()):lb[x]=ub[x]
        # 每个节点的收集量最多是自身一人加上截至当片的物理入弧容量。
        link=a//n==b//n
        incoming=np.bincount(b[link],w[link],N).reshape(8,n).cumsum(axis=0).ravel()
        cap=np.minimum(M,1+incoming[rd])
        A=constraints[0].A
        for j in z:
            left,right=A.indptr[j:j+2]
            data=A.data[left:right]
            data[data==-M]=-cap[j-z[0]]
        # 接入变量连续放松仅用于证明上界，接受解时仍要求原模型全部整数。
        integrality[:]=0;integrality[g]=1;integrality[z]=1
        cost[:]=0;cost[x]=-1
        constraints.append(LinearConstraint(cost,-np.inf,-need))
        options.update(threads=1)
        res=milp(cost,integrality=integrality,bounds=Bounds(lb,ub),constraints=constraints,options=options)
        raise Completed(res)
    ad.milp=fixed
    try:ad.solve(s,i,u,k,limit,0,False,False)
    except Completed as exc:res=exc.args[0]
    if res.status==2:return 'impossible',None
    if res.x is None or np.max(abs(res.x-np.rint(res.x)))>1e-5:return 'pending',None
    v=np.rint(res.x).astype(int)
    last=max(np.flatnonzero(v[-16:-8])+1,default=0)
    v[-8:]=np.arange(8)<last
    m=ad.check(net,v,s,k)
    assert m['Last']<=d and m['Served']>=need and abs(res.fun+m['Served'])<1e-5
    ok=res.success and res.mip_gap==0 and abs(res.fun-res.mip_dual_bound)<1e-6
    return ('optimal' if ok else 'pending'),(m,v)

def initial(r,k):
    """汇总相同预算下已有的可行目标。"""
    a=[9*r.FixedP-r.FixedD,9*r.V2Served-r.V2Last,r.Best2]
    if k=='All' or r.DynamicTwoNewCount<=2:a.append(9*r.DynamicTwoServed-r.DynamicTwoLast)
    if k=='All' or r.NewAll<=2:a.append(r.BestAll)
    return int(max(a))

def refine(args):
    """先证明人数，再测试同人数能否更早完成。跨预算只按可行域包含方向传递。"""
    r,limit=args
    name=r['Topology'];u=round(10*r['U'])-1;i=r['Round']-1
    s=getdata(name);net=ad.graph(s,i,u)
    path=out/'limits'/f'{name}_{u+1}_{i+1}_{r["Archive"][:12]}'
    r=pd.Series(r)
    t0=time.perf_counter()
    upper=int(r.UpperAll);ans={};all2=0
    for k,budget in [('All',np.inf),('2',2)]:
        best=max(initial(r,k),all2)
        if r['State'+k]!='pending':
            assert best==r['Best'+k]
            upper=(best+8)//9
            ans['Lo'+k]=ans['Hi'+k]=best
            continue
        ceiling=ans.get('HiAll',9*upper-1) if upper else 0
        for step in range(2):
            p=(best+8)//9;d=9*p-best
            assert upper>=p and ceiling>=best
            if best==ceiling:break
            if upper>p:
                deadline=8;need=p+1
            else:
                deadline=min(d-1,8);need=p
                if not p or ad.bound(net,deadline)<p:
                    ceiling=best;break
            state,pair=probe(s,i,u,budget,deadline,need,limit)
            if pair is not None:
                m,v=pair
                assert m['Score']>best
                best=m['Score']
                if m['NewCount']<=2:all2=best
                np.savez_compressed(str(path)+'_'+k+str(step)+'.npz',vector=v.astype('uint16'),score=best)
            if state=='impossible':
                if p==upper:ceiling=best;break
                upper=p
            elif state=='optimal' and deadline==8:
                upper=m['Served']
            else:break
        # 已有人数下界时，任何更好可行解的完成片均不早于放宽网络达到该人数的首片。
        p=(best+8)//9;d=9*p-best
        if upper==p:
            early=next((j for j in range(1,d+1) if ad.bound(net,j)>=p),0)
            assert (p==0)==(early==0)
            ceiling=min(ceiling,9*p-early)
        assert best<=ceiling
        ans['Lo'+k]=best;ans['Hi'+k]=ceiling
    # 第二次搜索若发现更好的可行解，无限制模型同样可直接采用。
    ans['LoAll']=max(ans['LoAll'],ans['Lo2'])
    assert ans['LoAll']<=ans['HiAll'] and ans['Hi2']<=ans['HiAll'],(name,u,i,ans)
    ans['ExtraSec']=time.perf_counter()-t0
    path.with_suffix('.json').write_text(json.dumps(ans))
    return ans

if __name__=='__main__':
    assert __debug__
    t=inputs()
    (out/'limits').mkdir(exist_ok=True)
    start=time.perf_counter()
    data={f'{r["Topology"]}_{round(10*r["U"])}_{r["Round"]}_{r["Archive"][:12]}':r for r in t.to_dict('records')}
    visited=set()
    with Pool(int(sys.argv[2])) as pool:
        while True:
            cases=[]
            for file in proofdir.glob('*.json'):
                if file.stem in visited or file.stem not in data:continue
                try:a=json.loads(file.read_text())
                except ValueError:continue
                if 'State2' not in a:continue
                visited.add(file.stem)
                if 'pending' in a.values() and not (out/'limits'/file.name).exists():
                    cases.append(({**data[file.stem],**a},float(sys.argv[1])))
            if cases:
                for val in pool.imap_unordered(refine,cases):pass
                print('已读',len(visited),'本批',len(cases),'累计秒',int(time.perf_counter()-start),flush=True)
            if len(visited)>=len(t)-sum((t.Proof2==1)&(t.ProofAll==1)) or len(sys.argv)<4:break
            time.sleep(4)
