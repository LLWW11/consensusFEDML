"""对仅有求解器最优声明、尚未通过最大流独立证明的行，测试能否严格提高 9P-D。"""
import csv,sys,warnings
import numpy as np
import pandas as pd
from audit import inp,solve,out,names

def challenge(name,part,count,limit):
    """按轮次切分验证任务，单独记录严格更好的解，不覆盖历史结果。"""
    warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads')
    s=inp(name)
    data=pd.read_csv(out/f'replay_{name}.csv').query('Tight==0').iloc[part::count]
    outfile=out/f'compare_{name}_{part}.csv'
    old=pd.read_csv(outfile) if outfile.exists() else None
    done=set() if old is None else set(map(tuple,old.loc[old.State!='retry',['U','Round']].values))
    with outfile.open('a',newline='') as file:
        w=csv.writer(file)
        if old is None:w.writerow(['Topology','U','Round','State','Value'])
        for r in data.itertuples():
            if (r.U,r.Round) in done:continue
            i=r.Round-1;u=round(r.U*10)-1;score=9*r.Served-r.Last
            try:
                res=solve(s,i,u,limit,score+1,True)
                if res is None:
                    w.writerow([name,r.U,r.Round,'checked',score])
                else:
                    p,d,v,bound=res
                    np.savez_compressed(out/'solutions'/f'{name}_{u+1}_{i+1}.npz',served=p,last=d,bound=bound,vector=v.astype('uint16'),seed=r.Seed)
                    print('BETTER',name,r.U,r.Round,score,bound,flush=True)
                    w.writerow([name,r.U,r.Round,'better',bound])
            except AssertionError:
                w.writerow([name,r.U,r.Round,'retry',score])
            file.flush()
    print(name,len(data),flush=True)

if __name__=='__main__':
    for n in names:challenge(n,int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
