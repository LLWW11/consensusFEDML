"""对独立复查限时退出行另存加约束重试记录。"""
import warnings,sys,csv
import numpy as np
import pandas as pd
from audit import out,inp,solve

def run(part,count,limit):
    """普通模型超时时，采用可达性约束加速证明，记录已处理状态。"""
    warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads')
    tab=pd.concat([pd.read_csv(f) for f in out.glob('compare_*.csv')])
    path=out/f'retry_{part}.csv'
    old=pd.read_csv(path) if path.exists() else None
    done=set() if old is None else set(map(tuple,old.loc[old.State!='retry',['Topology','U','Round']].values))
    with path.open('a',newline='') as f:
        w=csv.writer(f)
        if old is None:w.writerow(['Topology','U','Round','State','Value'])
        for name,df in tab[(tab.State=='retry') & (tab.Round%count==part)].groupby('Topology'):
            s=inp(name)
            for r in df.itertuples():
                if (name,r.U,r.Round) in done: continue
                i=r.Round-1;u=round(r.U*10)-1
                try:
                    ans=solve(s,i,u,limit,r.Value+1,True,True)
                    if ans is None:
                        w.writerow([name,r.U,r.Round,'checked',r.Value])
                    else:
                        p,d,v,bound=ans
                        np.savez_compressed(out/'solutions'/f'{name}_{u+1}_{i+1}.npz',served=p,last=d,bound=bound,vector=v.astype('uint16'),seed=20260710+r.Round)
                        print('BETTER',name,r.U,r.Round,r.Value,bound,flush=True)
                        w.writerow([name,r.U,r.Round,'better',bound])
                except AssertionError as e:
                    print('RETRY',name,r.U,r.Round,e,flush=True)
                    w.writerow([name,r.U,r.Round,'retry',r.Value])
                f.flush()
if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
