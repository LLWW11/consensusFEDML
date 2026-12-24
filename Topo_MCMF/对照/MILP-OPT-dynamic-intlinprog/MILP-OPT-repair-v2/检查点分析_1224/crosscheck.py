"""只读核对已同步的断点，并以独立八片整数模型复查未完成任务。"""
import os
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,numpy as np,pandas as pd,time
from scipy.io import loadmat
out=Path(__file__).parent
root=out.parent
folder=root/'Results_repair'
sys.path.insert(0,str(root.parent/'OPT-2'))
import audit_dynamic as ad
def raw(f):
    """读取单个检查点。"""
    return loadmat(f,simplify_cells=True)

import warnings,json
from functools import lru_cache
from multiprocessing import Pool
from scipy.optimize import milp
warnings.filterwarnings('ignore',message='Unrecognized options.*')
def single(cost,**kw):
    """每个独立求解进程使用一个线程。"""
    kw['options']['threads']=1
    return milp(cost,**kw)
ad.milp=single
@lru_cache(None)
def source(name):
    """按拓扑缓存原始输入，避免重复加载容量矩阵。"""
    return loadmat(root.parent/'OPT-2'/'inputs'/(name+'.mat'),squeeze_me=True,struct_as_record=False)
def info(f):
    """统计目标区间、调用次数和二分子域大小。"""
    a=raw(f);j=a['job'];s=j['s']
    q=loadmat(f,variable_names=['queue'])['queue'].ravel() if not a['done'] else []
    depths=[len(row) for row in q]
    err=a['error'] if isinstance(a['error'],str) else ''
    return dict(key=f.stem,top=s['TopoOption'],u=int(f.stem.split('_u')[1][0]),r=j['seed']-20260710,k=j['arm'],i=j['id'],ok=a['done'],err=err,orig=j['lo'],end=j['hi'],lo=a['lo'],hi=a['hi'],calls=a['calls'],steps=np.size(a['trace'])//8,split=a['splits'],leaf=a['leaves'],q=len(q),mind=min(depths,default=0),last=depths[-1] if depths else 0,left=sum(2.**-i for i in depths),sec=a['seconds'],solver=a['solverSeconds'],src=a['source'],witness=np.size(a['ix'])>0,dt=f.stat().st_mtime)
def solve(row):
    """在原始模型上挑战已有见证，缺少见证时从已知下界求解。"""
    r=pd.Series(row)
    s=source(r.top)
    budget=2 if r.k=='2' else np.inf
    graph=ad.graph(s,r.r-1,r.u-1)
    a=raw(folder/('OPT-'+r.k)/(r.key+'.mat'))
    tic=time.perf_counter()
    try:
        sol=ad.solve(s,r.r-1,r.u-1,budget,600,int(r.lo)+int(r.witness),bool(r.witness))
        if sol is None:
            v=np.zeros(graph[3]+2*len(graph[5])+2*len(graph[8])+16,int)
            v[a['ix'].astype(int)-1]=a['values']
            score=int(r.lo)
        else:
            _,_,v,score=sol
        m=ad.check(graph,v,s,budget)
        assert score==m['Score'] and r.lo<=score<=r.hi,(r.key,score,r.lo,r.hi)
        np.savez_compressed(out/'evidence'/(r.key+'.npz'),vector=v.astype('uint16'),score=score,seconds=time.perf_counter()-tic)
        return r.key,score,round(time.perf_counter()-tic,2)
    except (TimeoutError,AssertionError) as err:
        return r.key,str(err),round(time.perf_counter()-tic,2)
if __name__=='__main__':
    assert __debug__
    (out/'evidence').mkdir(exist_ok=True)
    t=pd.DataFrame([info(f) for f in sorted(folder.glob('*/*.mat'))])
    if not (out/'snapshot.csv').exists():t.to_csv(out/'snapshot.csv',index=False,encoding='utf-8-sig')
    else:
        prev=pd.read_csv(out/'snapshot.csv',keep_default_na=False)
        assert prev[['key','ok','lo','hi','calls']].equals(t[['key','ok','lo','hi','calls']]),'同步内容有变，请更换输出目录。'
    p=t[t.ok==0].sort_values('witness')
    p=p[~p.key.map(lambda key:(out/'evidence'/(key+'.npz')).exists())]
    with Pool(max(1,min(7,len(p)))) as pool:
        for v in pool.imap_unordered(solve,p.to_dict('records')):print(v,flush=True)
