"""核对独立分析和两套归档，打包只含待补快照的 MATLAB 输入，服务器无须运行本脚本。"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'MILP-OPT-repair'
NAMES = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']

def prepare():
    """按复合键和归档指纹校验，保存全部历史界、原计时以及待补任务的容量。"""
    folder = ROOT / '分析_动态最优对照'
    df = pd.read_csv(folder / 'paired.csv')
    pending = pd.read_csv(folder / 'pending.csv')
    assert len(df)==40000 and df.groupby(['Topology','U']).size().eq(1000).all()
    assert not df.duplicated(['Topology','U','Round']).any()
    assert (df.Seed==20260710+df.Round).all()
    for k,expected in [('2',1942),('All',1223)]:
        assert (df['Exact'+k]==(df['Lo'+k]==df['Hi'+k])).all()
        assert (~df['Exact'+k]).sum()==expected
        assert (df['Lo'+k]<=df['Hi'+k]).all()
    mask=~(df.Exact2 & df.ExactAll)
    pd.testing.assert_frame_equal(pending,df[mask].reset_index(drop=True),check_dtype=False)
    assert mask.sum()==2126
    fields=['Topo','U','Round','Seed','Clients','UpperAll','FixedP','FixedD','V2Served','V2Last',
            'DynamicTwoServed','DynamicTwoLast','DynamicTwoNewCount','WallSec2','WallSecAll',
            'Lo2','Hi2','LoAll','HiAll','Exact2','ExactAll']
    df['Topo']=df.Topology.map({n:i+1 for i,n in enumerate(NAMES)})
    base=df[fields].to_numpy(dtype=float)
    assert np.isfinite(base).all()
    metadata=[]; samples=[]; ids=[]
    for j,name in enumerate(NAMES):
        digest=hashlib.sha256()
        for budget in ['OPT-2','OPT-All']:
            f=ROOT/budget/'inputs'/(name+'.mat')
            digest.update(f.read_bytes())
            digest.update((ROOT/budget/'Results'/'epoch1000'/name/'snapshots.mat').read_bytes())
        assert (df.loc[df.Topology==name,'Archive']==digest.hexdigest()).all()
        s=loadmat(f)
        row={'TopoOption':name}
        for key in ['num_of_nodes','Cloud','EdgeSet','FixedSet','link_indices','num_layers']:
            row[key]=s[key].astype(float)
        metadata.append(row)
        for i,r in df[mask & (df.Topology==name)].iterrows():
            u=round(r.U*10)-1
            assert s['topology_seed_matrix'][r.Round-1,u]==r.Seed
            samples.append(s['link_capacity'][:,:,r.Round-1,u])
            ids.append(i+1)
    # 行号只用于快速定位，运行时还会验证拓扑、负载、轮号与种子。
    savemat(OUT/'repair_inputs.mat',dict(base=base,fields=np.array(fields,dtype=object),
        settings=np.array(metadata,dtype=object),sampleIds=np.asarray(ids,dtype=float),
        capacities=cells(samples)),do_compression=True)
    print('快照',len(ids),'任务',sum(~df.Exact2)+sum(~df.ExactAll))

def cells(samples):
    """保持不同拓扑的二维容量矩阵为独立的 MATLAB 单元格。"""
    result=np.empty(len(samples),dtype=object)
    for i,sample in enumerate(samples):
        result[i]=sample
    return result

if __name__=='__main__':
    assert __debug__
    prepare()
