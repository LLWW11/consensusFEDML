"""在两套嵌套预算间传递可行证据，并用独立求解器检验还能否提高整数目标。"""
from replay import ad,source,np,pd,root,out,Pool
from scipy.optimize import milp,Bounds
import warnings,sys,time,json
from functools import lru_cache
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
getdata=lru_cache(maxsize=2)(source)
proofdir=out/'proofs'

def optimize(s,i,u,budget,goal,challenge,upper,limit):
    """按放宽人数上界限制最晚时间片，剔除无法到达云的弧，保持原变量编号。"""
    net=ad.graph(s,i,u)
    n,c,Q,M,N,a,b,w,rd=net
    d=min(8,9*upper-goal)
    if d<1 or ad.bound(net,d)*9-1<goal:
        assert challenge
        return None
    live=np.zeros(N,bool);live[c:d*n:n]=True
    while True:
        old=live.sum()
        live[a[live[b]]]=True
        if old==live.sum():break
    def reduced(cost,integrality,bounds,constraints,options):
        """不能通向云的路径不能交付，独立求解器只在保留的网络上搜索。"""
        ub=bounds.ub.copy();lb=bounds.lb.copy()
        x,f,g,z,hits,h,y=np.split(np.arange(len(ub)),np.cumsum([M,len(a),len(a),len(rd),len(rd),8]))
        ub[x[~np.delete(live[:n],c)]]=0
        ub[f[~live[b]]]=0;ub[g[~live[b]]]=0
        ub[z[~live[rd]]]=0;ub[hits[~live[rd]]]=0
        ub[h[d:]]=0;ub[y[d:]]=0
        if goal>9*(upper-1) and upper==int(ub[x].sum()):lb[x]=ub[x]
        options.update(threads=1)
        return milp(cost,integrality=integrality,bounds=Bounds(lb,ub),constraints=constraints,options=options)
    ad.milp=reduced
    return ad.solve(s,i,u,budget,limit,goal,challenge,False)

def verify(task):
    """优先验证无限制预算，再把可行见证和最优上界传给新增至多两个的模型。"""
    r,limit=task
    name=r['Topology'];i=r['Round']-1;u=round(10*r['U'])-1
    s=getdata(name);net=ad.graph(s,i,u)
    file=proofdir/f'{name}_{u+1}_{i+1}_{r["Archive"][:12]}'
    result=dict(Topology=name,U=r['U'],Round=i+1,Archive=r['Archive'])
    if file.with_suffix('.json').exists():result=json.loads(file.with_suffix('.json').read_text())
    for k,budget in [('All',np.inf),('2',2)]:
        if result.get('State'+k,'') in ['checked','bound','nested','solved']:continue
        tic=time.perf_counter()
        feasible=[]
        if np.isfinite(r['Score2']):feasible.append((int(r['Score2']),'MAT2',int(r['NewCount2'])))
        if r['NewCountAll']<=budget:feasible.append((int(r['ScoreAll']),'MATAll',int(r['NewCountAll'])))
        if k=='2' and result.get('NewAll',np.inf)<=2:feasible.append((result['BestAll'],result['SourceAll'],result['NewAll']))
        best,src,new=max(feasible,default=(-1,'none',-1))
        lower=max(9*r['FixedP']-r['FixedD'],9*r['V2Served']-r['V2Last'],9*r['DynamicTwoServed']-r['DynamicTwoLast'] if r['DynamicTwoNewCount']<=budget else 0)
        upper=int(r['UpperAll'])
        state='pending'
        if k=='2' and result['StateAll']!='pending':
            assert best<=result['BestAll'] and lower<=result['BestAll']
            if best==result['BestAll']:state='nested'
            upper=(result['BestAll']+8)//9
        if best>=lower and state=='pending':
            p=(best+8)//9;d=p*9-best
            if p==upper and (not d or ad.bound(net,d-1)<p):state='bound'
        if state=='pending':
            try:
                ans=optimize(s,i,u,budget,int(max(lower,best+1)),best>=lower,upper,limit)
                if ans is None:state='checked'
                else:
                    p,d,v,score=ans
                    m=ad.check(net,v,s,budget)
                    assert m['Score']==score and score>best and score>=lower
                    best,src,new=score,'HiGHS'+k,m['NewCount']
                    np.savez_compressed(str(file)+'_'+k+'.npz',vector=v.astype('uint16'),score=score)
                    state='solved'
            except TimeoutError:pass
        if state!='pending':assert best>=lower and (best+8)//9<=upper
        for key,val in [('State',state),('Best',best),('New',new),('Source',src),('Audit',result.get('Audit'+k,0)+time.perf_counter()-tic)]:
            result[key+k]=val
        file.with_suffix('.json').write_text(json.dumps(result))
    return result

def inputs():
    """拼合输入，已达界的双预算快照不用再次建模。"""
    return pd.concat([pd.read_csv(out/(n+'.csv')) for n in ad.names],ignore_index=True)

if __name__=='__main__':
    assert __debug__
    proofdir.mkdir(exist_ok=True)
    t=inputs()
    a=t[~((t.Proof2==1)&(t.ProofAll==1))].copy()
    args=sys.argv[1:]
    if len(args)>2:
        pend=pd.read_csv(out/'pending.csv')
        a=a.merge(pend[['Topology','U','Round']],on=['Topology','U','Round'])
    print('需复核',len(a))
    cases=[(r,float(args[0])) for r in a.sample(frac=1,random_state=2026).to_dict('records')]
    start=time.perf_counter();count=0
    with Pool(int(args[1])) as pool:
        for j,r in enumerate(pool.imap_unordered(verify,cases,chunksize=1),1):
            count+=int('pending' in r.values())
            if j%250==0 or j==len(a):print(j,count,round(time.perf_counter()-start,1),flush=True)
