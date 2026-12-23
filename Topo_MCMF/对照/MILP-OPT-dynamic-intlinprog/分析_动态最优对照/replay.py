"""配对检查两套服务器归档、输入、可行性与放宽上界。"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import sys,hashlib
import pandas as pd,numpy as np
from scipy.io import loadmat
from scipy.sparse.csgraph import shortest_path
from multiprocessing import Pool
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'OPT-2'))
import audit_dynamic as ad

def source(name,k='2'):
    """读取随工程提供的容量和历史基线。"""
    return loadmat(root/('OPT-'+k)/'inputs'/(name+'.mat'),squeeze_me=True,struct_as_record=False)

def replay(name):
    """逐拓扑重建两种预算，逐条验证解，缓存可复用的可行分数。"""
    s=source(name)
    adj=np.zeros(int(s['num_of_nodes'])**2)
    adj[s['link_indices'].astype(int)-1]=1
    hops=shortest_path(adj.reshape((int(s['num_of_nodes']),-1),order='F'),indices=int(s['Cloud'])-1)
    assert np.array_equal(np.union1d(s['FixedSet'],np.flatnonzero((hops>=1)&(hops<=4))+1),s['EdgeSet'])
    tabs=[];mat=[];digest=hashlib.sha256()
    for k,budget in [('2',2),('All',np.inf)]:
        base=root/('OPT-'+k)
        file=base/'Results'/'epoch1000'/name
        digest.update((base/'inputs'/(name+'.mat')).read_bytes())
        digest.update((file/'snapshots.mat').read_bytes())
        r=loadmat(file/'snapshots.mat',squeeze_me=True,struct_as_record=False)
        conf=r['config']
        assert conf.epochs==conf.batchSize==1000 and conf.workers==40 and conf.schema==5
        assert conf.budget==budget==r['settings'].Budget and r['settings'].TopoOption==s['TopoOption']==name
        other=source(name,k)
        for field in ['EdgeSet','FixedSet','topology_seed_matrix','time_axis','link_indices','Cloud']:
            assert np.array_equal(s[field],getattr(r['settings'],field)) and np.array_equal(s[field],other[field])
        assert np.array_equal(s['link_capacity'],other['link_capacity'])
        assert np.array_equal(loadmat(file/'checkpoints'/'inputs.mat',variable_names=['cap'])['cap'],s['link_capacity'])
        t=pd.read_csv(file/'snapshots.csv').sort_values(['U','Round']).reset_index(drop=True)
        assert len(t)==8000 and t.Topology.eq(name).all() and np.array_equal(t.Round,np.tile(np.arange(1,1001),8))
        assert np.array_equal(t.U,np.repeat(np.arange(1,9)/10,1000)) and np.array_equal(t.Seed,s['topology_seed_matrix'].T.ravel())
        for src,key in [('FixedOpt','Fixed'),('V2','V2'),('DynamicTwo','DynamicTwo'),('A5','A5'),('TwoStage','TwoStage')]:
            for attr,letter in [('Served','P'),('Last','D')]:
                assert np.array_equal(t[key+(letter if key=='Fixed' else attr)],getattr(s[src],attr).T.ravel())
        tabs.append(t);mat.append(r['rows'])
    cols=[c for c in tabs[0] if c.startswith(('V2','DynamicTwo','TwoStage','A5')) and c.endswith(('Served','Last','Seconds','NewCount','Groups','Aggregation'))]
    t=tabs[0][['Topology','U','Round','Seed','Clients','UpperAll','FixedP','FixedD']+cols].copy()
    assert t.equals(tabs[1][t.columns])
    for k,a in zip(['2','All'],tabs):
        for col in ['WallSec','IntlinprogSec','Certified','Served','Last','NewCount','Groups','ObjVal','AtBound','ExitFlag','RawAbsGap']:
            t[col+k]=a[col]
    records=[]
    for idx in range(8000):
        u,i=divmod(idx,1000);net=ad.graph(s,i,u)
        upper=ad.bound(net,8)
        assert upper==t.UpperAll.iat[idx]
        memo={8:upper,0:0}
        rec={}
        for j,(k,budget) in enumerate([('2',2),('All',np.inf)]):
            row=mat[j][i,u]
            assert row.ok==tabs[j].Certified.iat[idx] and abs(row.seconds-tabs[j].WallSec.iat[idx])<1e-6
            if not row.ok:continue
            assert row.exitflag==1 and 0<=row.rawGap<=1e-6
            v=np.zeros(net[3]+2*len(net[5])+2*len(net[8])+16,int)
            ix=np.atleast_1d(row.indices).astype(int)-1
            assert len(np.unique(ix))==len(ix) and np.all((ix>=0)&(ix<len(v)))
            v[ix]=np.atleast_1d(row.values)
            assert np.array_equal(v[ix],np.atleast_1d(row.values))
            m=ad.check(net,v,s,budget)
            for f in ['Served','Last','Groups','NewCount']:
                assert m[f]==tabs[j][f].iat[idx]
            p,d=m['Served'],m['Last']
            assert abs(m['Score']-row.objval)<1e-5 and p<=upper
            if p==upper and d>0 and d-1 not in memo:memo[d-1]=ad.bound(net,d-1)
            rec['Score'+k]=m['Score']
            rec['Proof'+k]=int(p==upper and (not d or memo[d-1]<p))
        records.append(rec)
    t=pd.concat([t,pd.DataFrame(records)],axis=1)
    t['Archive']=digest.hexdigest()
    t.to_csv(out/(name+'.csv'),index=False)
    print(name,t[['Proof2','ProofAll']].sum().tolist(),flush=True)

if __name__=='__main__':
    assert __debug__
    with Pool(5) as pool:pool.map(replay,ad.names)
