# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2')
DATA = ROOT / 'data'
df = pd.read_csv(DATA / 'per_snapshot.csv')
cells = pd.read_csv(DATA / 'scheme_cells.csv')

TOPO_ORDER = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
SCHEME_LABEL = {
    'Fixed2': '固定两阶段',
    'HistDyn': '动态两阶段',
    'MCMFFixed': '固定MCMF',
    'MCMFDyn': '动态MCMF',
    'HistFixed': '历史固定',
}
# scheme cells -> Chinese table
out = pd.DataFrame()
out['拓扑'] = cells.Topology
out['U'] = cells.U
out['客户端数'] = cells.Clients.astype(int)
out['固定边缘数'] = cells.FixedEdges.astype(int)
for s in ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'HistDyn', 'HistFixed']:
    pref = SCHEME_LABEL[s]
    out[f'{pref}人数'] = cells[f'{s}_Served']
    out[f'{pref}传输时间'] = cells[f'{s}_Transport']
    out[f'{pref}有效组数'] = cells[f'{s}_Groups']
    out[f'{pref}全员率%'] = cells[f'{s}_Full'] * 100
    out[f'{pref}零交付率%'] = cells[f'{s}_Zero'] * 100
out['固定毫秒'] = cells.Fixed2_Ms
out['固定MCMF毫秒'] = cells.MCMFFixed_Ms
out['动态MCMF毫秒'] = cells.MCMFDyn_Ms
out['动态MCMF保底毫秒'] = cells.MCMFDyn_BaseMs
out['动态MCMF额外毫秒'] = cells.MCMFDyn_ExtraMs
out['动态边缘数'] = cells.HistDyn_Edges
out['动态超过固定数量比例%'] = cells.HistDyn_ExceedsFixed * 100
out['固定MCMF增员'] = cells.MCMFFixed_Served - cells.Fixed2_Served
out['固定MCMF节时'] = cells.Fixed2_Transport - cells.MCMFFixed_Transport
out['动态MCMF增员'] = cells.MCMFDyn_Served - cells.MCMFFixed_Served
out['动态MCMF节时'] = cells.MCMFFixed_Transport - cells.MCMFDyn_Transport
out['动态增员'] = cells.HistDyn_Served - cells.HistFixed_Served
out['动态节时'] = cells.HistFixed_Transport - cells.HistDyn_Transport
out['动态MCMF认证率%'] = cells.MCMFDyn_Certified * 100
out['动态MCMF增员率%'] = cells.MCMFDyn_Trigger * 100
out['动态MCMF新增节点'] = cells.MCMFDyn_NewRelays
out['动态MCMF删除节点'] = cells.MCMFDyn_Dropped
out.to_csv(ROOT / '四方案分档统计.csv', index=False, encoding='utf-8-sig')

# paired long table
pairs = [
    ('固定 MCMF 与固定两阶段', 'Fixed2', 'MCMFFixed'),
    ('动态 MCMF 与固定 MCMF', 'MCMFFixed', 'MCMFDyn'),
    ('动态 MCMF 与固定两阶段', 'Fixed2', 'MCMFDyn'),
    ('动态两阶段与历史固定', 'HistFixed', 'HistDyn'),
]
rows = []
for (t, u), g in df.groupby(['Topology', 'U']):
    for name, base, target in pairs:
        ds = g[f'{target}_Served'] - g[f'{base}_Served']
        dt = g[f'{target}_Transport'] - g[f'{base}_Transport']
        same = ds == 0
        same_nonempty = same & (g[f'{target}_Served'] > 0)
        bothfull = (g[f'{base}_Full'] == 1) & (g[f'{target}_Full'] == 1)
        rows.append({
            '拓扑': t, 'U': u, '对比': name,
            '每轮增员': ds.mean(), '每轮节时': -dt.mean(),
            '多交付轮数': int((ds > 0).sum()), '少交付轮数': int((ds < 0).sum()),
            '同人数非空轮数': int(same_nonempty.sum()),
            '同人数非空平均时间差': dt[same_nonempty].mean() if same_nonempty.any() else np.nan,
            '双方全员轮数': int(bothfull.sum()),
            '双方全员平均时间差': dt[bothfull].mean() if bothfull.any() else np.nan,
        })
pd.DataFrame(rows).to_csv(ROOT / '四方案配对统计.csv', index=False, encoding='utf-8-sig')

# summary tables
def summary_table(g):
    out = pd.DataFrame({'U' if 'U' in g.columns else '拓扑': g.iloc[:, 0]})
    # not used; build directly below
    return out

def summary_rows(g, key_name):
    rows = []
    for key, grp in g.groupby(key_name):
        row = {key_name: key}
        for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'HistFixed']:
            pref = SCHEME_LABEL[s]
            row[f'{pref}人数'] = grp[f'{s}_Served'].mean()
            row[f'{pref}传输时间'] = grp[f'{s}_Transport'].mean()
            row[f'{pref}全员率%'] = grp[f'{s}_Full'].mean() * 100
            row[f'{pref}零交付率%'] = grp[f'{s}_Zero'].mean() * 100
            row[f'{pref}有效组数'] = grp[f'{s}_Groups'].mean()
        row['固定毫秒'] = grp.Fixed2_SolverMs.mean()
        row['固定MCMF毫秒'] = grp.MCMFFixed_SolverMs.mean()
        row['动态MCMF毫秒'] = grp.MCMFDyn_SolverMs.mean()
        row['动态MCMF保底毫秒'] = grp.MCMFDyn_BaseSolverMs.mean()
        row['动态MCMF额外毫秒'] = grp.MCMFDyn_ExtraMs.mean()
        rows.append(row)
    return pd.DataFrame(rows)

by_u = summary_rows(df, 'U')
by_u['U'] = by_u['U'].round(1)
by_u.to_csv(ROOT / '四方案分利用率汇总.csv', index=False, encoding='utf-8-sig')
by_topo = summary_rows(df, 'Topology')
by_topo['拓扑'] = by_topo['Topology']
by_topo = by_topo.drop(columns=['Topology'])
by_topo['拓扑'] = pd.Categorical(by_topo['拓扑'], categories=TOPO_ORDER, ordered=True)
by_topo = by_topo.sort_values('拓扑')
by_topo.to_csv(ROOT / '四方案分拓扑汇总.csv', index=False, encoding='utf-8-sig')
overall = summary_rows(df.assign(总体='全部'), '总体')
overall.to_csv(ROOT / '四方案总体汇总.csv', index=False, encoding='utf-8-sig')
print('written CSV tables')
print(out.shape, by_u.shape, by_topo.shape, overall.shape, len(rows))
