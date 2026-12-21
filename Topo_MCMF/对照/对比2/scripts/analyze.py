# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2')
data = ROOT / 'data'
data.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data / 'per_snapshot.csv')
print('rows', len(df), 'cols', len(df.columns))
topos = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
assert len(df) == 40000 and set(df.Topology) == set(topos)

# scheme column map
schemes = {
    'Fixed2': 'Fixed2',
    'MCMFFixed': 'MCMFFixed',
    'MCMFDyn': 'MCMFDyn',
    'HistFixed': 'HistFixed',
    'HistDyn': 'HistDyn',
}
def smean(s, col):
    return df[f'{s}_{col}'].mean()

print('\nOVERALL')
for s in schemes:
    print(s, 'served %.4f groups %.4f maxlayer %.4f transport %.4f full %.4f zero %.4f' % (
        smean(s,'Served'), smean(s,'Groups'), smean(s,'MaxLayer'), smean(s,'Transport'),
        smean(s,'Full'), smean(s,'Zero')))
print('MCMF dyn ms total/base/extra', df.MCMFDyn_SolverMs.mean(), df.MCMFDyn_BaseSolverMs.mean(), df.MCMFDyn_ExtraMs.mean())
print('Fixed2 ms', df.Fixed2_SolverMs.mean(), 'MCMFFixed timed ms', df.MCMFFixed_SolverMs.mean())
print('HistDyn edges', df.HistDyn_Edges.mean(), 'exceed%', 100*df.HistDyn_ExceedsFixed.mean())
print('MCMFDyn new/drop', df.MCMFDyn_NewRelays.mean(), df.MCMFDyn_Dropped.mean())
print('MCMFDyn certified%', 100*df.MCMFDyn_Certified.mean(), 'trigger%', 100*(df.MCMFDyn_Served > df.MCMFFixed_Served).mean())

# Compare with reference CSV
ref = pd.read_csv(r'D:\1\1myworkcode\Topo_MCMF\对照\对比1\三方案分档统计.csv')
ref = ref.rename(columns={'拓扑':'Topology','U':'U'})
# Build cells
def agg_cells():
    g = df.groupby(['Topology','U'])
    out = g.apply(lambda x: pd.Series({
        'Clients': x.Clients.iloc[0],
        'FixedEdges': int(x.HistFixed_Edges.iloc[0]),
        'Fixed2_Served': x.Fixed2_Served.mean(),
        'Fixed2_Groups': x.Fixed2_Groups.mean(),
        'Fixed2_MaxLayer': x.Fixed2_MaxLayer.mean(),
        'Fixed2_Transport': x.Fixed2_Transport.mean(),
        'Fixed2_Full': x.Fixed2_Full.mean(),
        'Fixed2_Zero': x.Fixed2_Zero.mean(),
        'Fixed2_Ms': x.Fixed2_SolverMs.mean(),
        'MCMFFixed_Served': x.MCMFFixed_Served.mean(),
        'MCMFFixed_Groups': x.MCMFFixed_Groups.mean(),
        'MCMFFixed_MaxLayer': x.MCMFFixed_MaxLayer.mean(),
        'MCMFFixed_Transport': x.MCMFFixed_Transport.mean(),
        'MCMFFixed_Full': x.MCMFFixed_Full.mean(),
        'MCMFFixed_Zero': x.MCMFFixed_Zero.mean(),
        'MCMFFixed_Ms': x.MCMFFixed_SolverMs.mean(),
        'MCMFDyn_Served': x.MCMFDyn_Served.mean(),
        'MCMFDyn_Groups': x.MCMFDyn_Groups.mean(),
        'MCMFDyn_MaxLayer': x.MCMFDyn_MaxLayer.mean(),
        'MCMFDyn_Transport': x.MCMFDyn_Transport.mean(),
        'MCMFDyn_Full': x.MCMFDyn_Full.mean(),
        'MCMFDyn_Zero': x.MCMFDyn_Zero.mean(),
        'MCMFDyn_Ms': x.MCMFDyn_SolverMs.mean(),
        'MCMFDyn_BaseMs': x.MCMFDyn_BaseSolverMs.mean(),
        'MCMFDyn_ExtraMs': x.MCMFDyn_ExtraMs.mean(),
        'MCMFDyn_NewRelays': x.MCMFDyn_NewRelays.mean(),
        'MCMFDyn_Dropped': x.MCMFDyn_Dropped.mean(),
        'MCMFDyn_Certified': x.MCMFDyn_Certified.mean(),
        'MCMFDyn_Trigger': (x.MCMFDyn_Served > x.MCMFFixed_Served).mean(),
        'MCMFDyn_UpperAll': x.MCMFDyn_UpperAll.mean(),
        'MCMFDyn_UpperFixed': x.MCMFDyn_UpperFixed.mean(),
        'HistFixed_Served': x.HistFixed_Served.mean(),
        'HistFixed_Groups': x.HistFixed_Groups.mean(),
        'HistFixed_MaxLayer': x.HistFixed_MaxLayer.mean(),
        'HistFixed_Transport': x.HistFixed_Transport.mean(),
        'HistFixed_Full': x.HistFixed_Full.mean(),
        'HistFixed_Zero': x.HistFixed_Zero.mean(),
        'HistDyn_Served': x.HistDyn_Served.mean(),
        'HistDyn_Groups': x.HistDyn_Groups.mean(),
        'HistDyn_MaxLayer': x.HistDyn_MaxLayer.mean(),
        'HistDyn_Transport': x.HistDyn_Transport.mean(),
        'HistDyn_Full': x.HistDyn_Full.mean(),
        'HistDyn_Zero': x.HistDyn_Zero.mean(),
        'HistDyn_Edges': x.HistDyn_Edges.mean(),
        'HistDyn_ExceedsFixed': x.HistDyn_ExceedsFixed.mean(),
    }), include_groups=False).reset_index()
    return out
cells = agg_cells()
cells.to_csv(data / 'scheme_cells.csv', index=False, encoding='utf-8-sig')
print('\ncells shape', cells.shape)

# verify against reference
m = cells.merge(ref, on=['Topology','U'], suffixes=('_new','_ref'))
checks = [
    ('Fixed2_Served','固定人数'),('Fixed2_Groups','固定有效组数'),('Fixed2_Transport','固定传输时间'),
    ('Fixed2_Full','固定全员率%'),('Fixed2_Zero','固定零交付率%'),
    ('MCMFFixed_Served','MCMF人数'),('MCMFFixed_Groups','MCMF有效组数'),('MCMFFixed_Transport','MCMF传输时间'),
    ('MCMFFixed_Full','MCMF全员率%'),('MCMFFixed_Zero','MCMF零交付率%'),
    ('HistDyn_Served','动态人数'),('HistDyn_Groups','动态有效组数'),('HistDyn_Transport','动态传输时间'),
    ('HistDyn_Full','动态全员率%'),('HistDyn_Zero','动态零交付率%'),
    ('HistFixed_Served','历史固定人数'),('HistFixed_Groups','历史固定有效组数'),('HistFixed_Transport','历史固定传输时间'),
    ('HistFixed_Full','历史固定全员率%'),('HistFixed_Zero','历史固定零交付率%'),
    ('Fixed2_Ms','固定毫秒'),('MCMFFixed_Ms','MCMF毫秒'),
]
print('\nCHECK vs reference (max abs diff):')
def rcol(b):
    return b + '_ref' if (b + '_ref') in m.columns else b
for a,b in checks:
    if a in ('Fixed2_Full','Fixed2_Zero','MCMFFixed_Full','MCMFFixed_Zero','HistDyn_Full','HistDyn_Zero','HistFixed_Full','HistFixed_Zero'):
        d = (m[a]*100 - m[rcol(b)]).abs().max()
    else:
        d = (m[a] - m[rcol(b)]).abs().max()
    print(a, 'vs', b, '->', d)
print('HistDyn_Edges vs 动态边缘数', (m['HistDyn_Edges']-m[rcol('动态边缘数')]).abs().max())
print('HistDyn_ExceedsFixed% vs 动态超过固定数量比例%', (m['HistDyn_ExceedsFixed']*100-m[rcol('动态超过固定数量比例%')]).abs().max())

# Overall summaries and by U/topo
def summarize(g):
    out = {}
    for s in schemes:
        out[s] = {k: float(g[f'{s}_{k}'].mean()) for k in ['Served','Groups','MaxLayer','Transport','Full','Zero']}
    return out
overall = summarize(df)
by_u = {float(u): summarize(g) for u,g in df.groupby('U')}
by_top = {t: summarize(g) for t,g in df.groupby('Topology')}
print('\nBY U (served, transport, full):')
for u in sorted(by_u):
    print(u, {s: (round(by_u[u][s]['Served'],4), round(by_u[u][s]['Transport'],3), round(100*by_u[u][s]['Full'],2)) for s in schemes})
print('\nBY TOPO:')
for t in topos:
    print(t, {s: (round(by_top[t][s]['Served'],4), round(by_top[t][s]['Transport'],3), round(100*by_top[t][s]['Full'],2)) for s in schemes})

# paired stats helper
def paired(base, target, name, g):
    # g is a subset; assume columns present
    ds = g[f'{target}_Served'] - g[f'{base}_Served']
    dt = g[f'{target}_Transport'] - g[f'{base}_Transport']
    same = ds == 0
    same_nonempty = same & (g[f'{target}_Served'] > 0)
    bothfull = (g[f'{base}_Full'] == 1) & (g[f'{target}_Full'] == 1)
    return {
        'name': name,
        'n': len(g),
        'served_diff_mean': float(ds.mean()),
        'served_diff_se': float(ds.std(ddof=1)/np.sqrt(len(g))) if len(g)>1 else 0.0,
        'transport_diff_mean': float(dt.mean()),
        'transport_diff_se': float(dt.std(ddof=1)/np.sqrt(len(g))) if len(g)>1 else 0.0,
        'more': int((ds>0).sum()), 'less': int((ds<0).sum()), 'same': int((ds==0).sum()),
        'same_nonempty_n': int(same_nonempty.sum()),
        'same_nonempty_time_diff_mean': float(dt[same_nonempty].mean()) if same_nonempty.any() else np.nan,
        'bothfull_n': int(bothfull.sum()),
        'bothfull_time_diff_mean': float(dt[bothfull].mean()) if bothfull.any() else np.nan,
        'target_full_rate': float(g[f'{target}_Full'].mean()),
        'base_full_rate': float(g[f'{base}_Full'].mean()),
        'target_zero_rate': float(g[f'{target}_Zero'].mean()),
        'base_zero_rate': float(g[f'{base}_Zero'].mean()),
    }
pairs = [
    ('Fixed2','MCMFFixed','MCMFFixed - Fixed2'),
    ('MCMFFixed','MCMFDyn','MCMFDyn - MCMFFixed'),
    ('Fixed2','MCMFDyn','MCMFDyn - Fixed2'),
    ('HistFixed','HistDyn','HistDyn - HistFixed'),
]
print('\nOVERALL PAIRED:')
for base,target,name in pairs:
    r = paired(base,target,name,df)
    print(r)

# per-cell paired
paired_rows = []
for (t,u), g in df.groupby(['Topology','U']):
    row = {'Topology':t,'U':u}
    for base,target,name in pairs:
        r = paired(base,target,name,g)
        for k,v in r.items():
            if k not in ('name','n'):
                row[f'{name}_{k}'] = v
    paired_rows.append(row)
paired_cells = pd.DataFrame(paired_rows)
paired_cells.to_csv(data / 'paired_cells.csv', index=False, encoding='utf-8-sig')

# Per-U paired summary
print('\nPAIRED BY U:')
for u,g in df.groupby('U'):
    print('U',u, {name: (round(paired(base,target,name,g)['served_diff_mean'],4), round(paired(base,target,name,g)['transport_diff_mean'],3), paired(base,target,name,g)['more'], paired(base,target,name,g)['less']) for base,target,name in pairs})

# dynamic two-stage vs dynamic MCMF aggregate contrast (unpaired)
print('\nHistDyn vs MCMFDyn aggregate:')
for u,g in df.groupby('U'):
    print('U',u,'served diff (histdyn - dynmcmf) %.4f, transport diff %.3f' % (g.HistDyn_Served.mean()-g.MCMFDyn_Served.mean(), g.HistDyn_Transport.mean()-g.MCMFDyn_Transport.mean()))
print('overall served diff %.4f, transport diff %.3f, groups diff %.3f, full diff %.4f' % (df.HistDyn_Served.mean()-df.MCMFDyn_Served.mean(), df.HistDyn_Transport.mean()-df.MCMFDyn_Transport.mean(), df.HistDyn_Groups.mean()-df.MCMFDyn_Groups.mean(), df.HistDyn_Full.mean()-df.MCMFDyn_Full.mean()))

# Save overall JSON
summary = {
    'overall': overall,
    'by_u': {str(k): v for k,v in by_u.items()},
    'by_topology': by_top,
    'overall_pairs': {name: paired(base,target,name,df) for base,target,name in pairs},
    'extra': {
        'mcmf_dyn_ms': float(df.MCMFDyn_SolverMs.mean()),
        'mcmf_dyn_base_ms': float(df.MCMFDyn_BaseSolverMs.mean()),
        'mcmf_dyn_extra_ms': float(df.MCMFDyn_ExtraMs.mean()),
        'fixed2_ms': float(df.Fixed2_SolverMs.mean()),
        'mcmf_fixed_timed_ms': float(df.MCMFFixed_SolverMs.mean()),
        'histdyn_edges': float(df.HistDyn_Edges.mean()),
        'histdyn_exceed_rate': float(df.HistDyn_ExceedsFixed.mean()),
        'mcmfdyn_new_relays': float(df.MCMFDyn_NewRelays.mean()),
        'mcmfdyn_dropped': float(df.MCMFDyn_Dropped.mean()),
        'mcmfdyn_certified_rate': float(df.MCMFDyn_Certified.mean()),
        'mcmfdyn_trigger_rate': float((df.MCMFDyn_Served > df.MCMFFixed_Served).mean()),
    },
}
with open(data / 'summary.json','w',encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\nwrote', data/'summary.json')
