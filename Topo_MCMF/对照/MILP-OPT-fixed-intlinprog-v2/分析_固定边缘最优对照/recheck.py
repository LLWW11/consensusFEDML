"""使用可行方案分数作门槛，求解额外的独立核查样例，原归档保持只读。"""
import sys
import numpy as np
from audit import inp,solve,data,out

def run(name,part,count):
    """分片处理未认证行，输出解供逐项回放。"""
    s=inp(name)
    df=data()
    rows=df[(df.Topology==name)&(df.Certified==0)].sort_values(['ExitFlag','U'],ascending=[True,False])
    for r in rows.iloc[part::count].itertuples():
        u=round(10*r.U)-1;i=r.Round-1
        path=out/'solutions'/f'{name}_{u+1}_{i+1}.npz'
        if path.exists():continue
        target=max(round(r.ObjVal),9*r.A5Served-r.A5Last,9*r.TwoStageServed-r.TwoStageLast)
        try:
            p,d,v,bound=solve(s,i,u,25,target)
            if not path.exists():
                np.savez_compressed(path,served=p,last=d,bound=bound,vector=v.astype('uint16'),seed=r.Seed)
            print(name,u+1,i+1,p,d,bound,r.ObjBound,flush=True)
        except AssertionError as e:
            print('UNRESOLVED',name,u+1,i+1,e,flush=True)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
