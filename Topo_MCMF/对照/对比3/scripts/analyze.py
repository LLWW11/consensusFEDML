# -*- coding: utf-8 -*-
"""Merge the new server dynamic-two-stage batch with the previous per-snapshot
table and write all summary tables used by the report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比3')
DATA = ROOT / 'data'
OLD = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2\data\per_snapshot.csv')
TOPO = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
U = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SCHEMES = ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']
SAME = ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']
FIXED_EDGES = {'Metro': 6, 'OPEN': 4, 'USNET': 4, 'Germany50': 12, 'TA2': 20}

old = pd.read_csv(OLD)
new = pd.read_csv(DATA / 'new_dynamic_two_stage.csv')
df = old.merge(new, on=['Topology', 'U', 'Round'], how='inner', suffixes=('', '_new'))
assert len(df) == 40000
assert (df['Fixed2_Served'].values == df['Dyn2S_FixedServed'].values).all()
assert (df['Fixed2_Groups'].values == df['Dyn2S_FixedGroups'].values).all()
assert (df['Fixed2_MaxLayer'].values == df['Dyn2S_FixedMaxLayer'].values).all()
assert np.allclose(df['Fixed2_Transport'].values, df['Dyn2S_FixedTransport'].values)
# 去掉历史批（HistDyn / HistFixed）列：本报告只保留服务器同批四方案。
HIST_COLS = [c for c in df.columns if c.startswith(('HistDyn_', 'HistFixed_'))]
df = df.drop(columns=HIST_COLS)
df.to_csv(DATA / 'per_snapshot.csv', index=False)
# timing column names used by the helper functions
df['Fixed2_SolverMs'] = df['Fixed2_SolverMs']
df['Dyn2S_SolverMs'] = df['Dyn2S_Ms']
df['Dyn2S_FixedBaseMs'] = df['Dyn2S_FixedMs']
df['Dyn2S_ExtraMs'] = df['Dyn2S_ExtraMs']
# The dynamic-two-stage column set already uses Dyn2S_*; some derived fields
# share names with the older schemes, so alias the ones needed below.
df['Dyn2S_Stop'] = 'full'


def arr(s, field):
    if s == 'Dyn2S' and field == 'SolverMs':
        return df['Dyn2S_Ms']
    if s == 'Dyn2S' and field == 'Full':
        return df['Dyn2S_Full']
    if s == 'Dyn2S' and field == 'Zero':
        return df['Dyn2S_Zero']
    return df[f'{s}_{field}']


def metrics(s):
    return {
        'Served': arr(s, 'Served'),
        'Full': arr(s, 'Full'),
        'Zero': arr(s, 'Zero'),
        'Transport': arr(s, 'Transport'),
        'Groups': arr(s, 'Groups'),
        'MaxLayer': arr(s, 'MaxLayer'),
    }


def mean_or_none(x):
    return float(np.mean(x)) if x is not None and len(x) else None


# ---------------- overall ----------------
overall = {}
for s in SCHEMES:
    d = {k: mean_or_none(v) for k, v in metrics(s).items()}
    d['FullPct'] = d['Full'] * 100
    d['ZeroPct'] = d['Zero'] * 100
    for col in [f'{s}_SolverMs', f'{s}_Ms']:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals):
                d['SolverMsMean'] = float(vals.mean())
                d['SolverMsMedian'] = float(vals.median())
                d['SolverMsP95'] = float(vals.quantile(.95))
                d['SolverMsMax'] = float(vals.max())
                break
    overall[s] = d

# Extra timing fields for Dyn2S
overall['Dyn2S'].update({
    'FixedMsMean': float(df['Dyn2S_FixedMs'].mean()),
    'FixedMsMedian': float(df['Dyn2S_FixedMs'].median()),
    'FixedMsP95': float(df['Dyn2S_FixedMs'].quantile(.95)),
    'ExtraMsMean': float(df['Dyn2S_ExtraMs'].mean()),
    'MsMean': float(df['Dyn2S_Ms'].mean()),
    'MsMedian': float(df['Dyn2S_Ms'].median()),
    'MsP95': float(df['Dyn2S_Ms'].quantile(.95)),
    'MsMax': float(df['Dyn2S_Ms'].max()),
})
overall['Dyn2S']['AttemptsOpen'] = float(df['Dyn2S_AttemptsOpen'].mean())
overall['Dyn2S']['AttemptsSwap'] = float(df['Dyn2S_AttemptsSwap'].mean())
overall['Dyn2S']['AttemptsClose'] = float(df['Dyn2S_AttemptsClose'].mean())
overall['Dyn2S']['AcceptedOpen'] = float(df['Dyn2S_AcceptedOpen'].mean())
overall['Dyn2S']['AcceptedSwap'] = float(df['Dyn2S_AcceptedSwap'].mean())
overall['Dyn2S']['AcceptedClose'] = float(df['Dyn2S_AcceptedClose'].mean())
overall['Dyn2S']['Rounds'] = float(df['Dyn2S_Rounds'].mean())
overall['Dyn2S']['Candidates'] = float(df['Dyn2S_Candidates'].mean())
overall['Dyn2S']['LossRounds'] = int(df['Dyn2S_LossRound'].sum())
overall['Dyn2S']['ReplayChanged'] = int(df['Dyn2S_ReplayChanged'].sum())
overall['Dyn2S']['SearchGapSum'] = float(df['Dyn2S_SearchGap'].sum())
overall['Dyn2S']['SearchGapMean'] = float(df['Dyn2S_SearchGap'].mean())
overall['Dyn2S']['SearchGapMax'] = float(df['Dyn2S_SearchGap'].max())
overall['Dyn2S']['SearchServedMean'] = float(df['Dyn2S_SearchServed'].mean())
overall['Dyn2S']['FixedEdgesTotal'] = float(df['Dyn2S_FixedEdgesTotal'].mean())
overall['Dyn2S']['FixedInitialEdges'] = float(df['Dyn2S_FixedInitialEdges'].mean())
overall['Dyn2S']['DynamicEdges'] = float(df['Dyn2S_Edges'].mean())
overall['Dyn2S']['NewRelays'] = float(df['Dyn2S_NewRelays'].mean())
overall['Dyn2S']['DroppedRelays'] = float(df['Dyn2S_DroppedRelays'].mean())
overall['Dyn2S']['TotalAttempts'] = int((df['Dyn2S_AttemptsOpen'] + df['Dyn2S_AttemptsSwap'] + df['Dyn2S_AttemptsClose']).sum())
overall['Dyn2S']['TotalAccepted'] = int((df['Dyn2S_AcceptedOpen'] + df['Dyn2S_AcceptedSwap'] + df['Dyn2S_AcceptedClose']).sum())

# ---------------- cells by topology x U ----------------
rows = []
for t in TOPO:
    for u in U:
        g = df[(df.Topology == t) & np.isclose(df.U, u)]
        assert len(g) == 1000
        row = {
            'Topology': t, 'U': u, 'Clients': int(g.Clients.iloc[0]),
            'FixedEdges': FIXED_EDGES[t],
            'FixedEdgesTotal': float(g.Dyn2S_FixedEdgesTotal.mean()),
            'FixedInitialEdges': float(g.Dyn2S_FixedInitialEdges.mean()),
        }
        for s in SCHEMES:
            for field in ['Served', 'Full', 'Zero', 'Transport', 'Groups']:
                row[f'{s}_{field}'] = float(g[f'{s}_{field}'].mean())
            if s in ('Fixed2', 'MCMFFixed', 'MCMFDyn'):
                row[f'{s}_SolverMs'] = float(g[f'{s}_SolverMs'].mean())
            if s == 'Dyn2S':
                row['Dyn2S_SolverMs'] = float(g['Dyn2S_Ms'].mean())
                row['Dyn2S_FixedMs'] = float(g['Dyn2S_FixedMs'].mean())
                row['Dyn2S_ExtraMs'] = float(g['Dyn2S_ExtraMs'].mean())
                row['Dyn2S_SearchGap'] = float(g['Dyn2S_SearchGap'].mean())
                row['Dyn2S_LossRounds'] = int(g['Dyn2S_LossRound'].sum())
                row['Dyn2S_ReplayChanged'] = int(g['Dyn2S_ReplayChanged'].sum())
                row['Dyn2S_Attempts'] = float((g['Dyn2S_AttemptsOpen'] + g['Dyn2S_AttemptsSwap'] + g['Dyn2S_AttemptsClose']).mean())
        rows.append(row)
cells = pd.DataFrame(rows)
cells.to_csv(DATA / '四方案分档统计.csv', index=False)

# by U (mean over topologies)
by_u = cells.groupby('U').mean(numeric_only=True).reset_index()
by_u.to_csv(DATA / '四方案分利用率汇总.csv', index=False)

# by topology (mean over U)
by_t = cells.groupby('Topology').mean(numeric_only=True).reset_index()
by_t.to_csv(DATA / '四方案分拓扑汇总.csv', index=False)


# ---------------- paired statistics ----------------
def pair_stats(a, b, mask=None):
    A = metrics(a)
    B = metrics(b)
    if mask is None:
        mask = np.ones(len(df), dtype=bool)
    sa, sb = A['Served'][mask], B['Served'][mask]
    d = sa - sb
    n = len(d)
    out = {
        'n': int(n),
        'served_diff_mean': float(d.mean()),
        'served_diff_se': float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        'served_diff_sum': float(d.sum()),
        'more': int((d > 0).sum()), 'less': int((d < 0).sum()), 'equal': int((d == 0).sum()),
        'full_a': float(A['Full'][mask].mean()), 'full_b': float(B['Full'][mask].mean()),
        'full_diff_mean': float((A['Full'][mask] - B['Full'][mask]).mean()),
        'full_only_a': int(((A['Full'][mask] == 1) & (B['Full'][mask] == 0)).sum()),
        'full_only_b': int(((A['Full'][mask] == 0) & (B['Full'][mask] == 1)).sum()),
        'zero_a': float(A['Zero'][mask].mean()), 'zero_b': float(B['Zero'][mask].mean()),
        'zero_diff_mean': float((A['Zero'][mask] - B['Zero'][mask]).mean()),
        'transport_diff_mean': float((A['Transport'][mask] - B['Transport'][mask]).mean()),
        'groups_diff_mean': float((A['Groups'][mask] - B['Groups'][mask]).mean()),
        'maxlayer_diff_mean': float((A['MaxLayer'][mask] - B['MaxLayer'][mask]).mean()),
    }
    same = (d == 0) & (sa > 0)
    both = (A['Full'][mask] == 1) & (B['Full'][mask] == 1)
    out['same_n'] = int(same.sum())
    out['same_transport_diff_mean'] = float((A['Transport'][mask] - B['Transport'][mask])[same].mean()) if same.any() else None
    out['same_groups_diff_mean'] = float((A['Groups'][mask] - B['Groups'][mask])[same].mean()) if same.any() else None
    out['bothfull_n'] = int(both.sum())
    out['bothfull_transport_diff_mean'] = float((A['Transport'][mask] - B['Transport'][mask])[both].mean()) if both.any() else None
    out['bothfull_groups_diff_mean'] = float((A['Groups'][mask] - B['Groups'][mask])[both].mean()) if both.any() else None
    # time delta only if both source schemes carry a solver-time column
    if f'{a}_SolverMs' in df.columns and f'{b}_SolverMs' in df.columns:
        out['time_diff_ms_mean'] = float((df[f'{a}_SolverMs'][mask] - df[f'{b}_SolverMs'][mask]).mean())
    return out


pair_keys = [('Dyn2S', 'Fixed2'), ('Dyn2S', 'MCMFDyn'), ('MCMFDyn', 'Fixed2')]
overall_pairs = {f'{a} - {b}': pair_stats(a, b) for a, b in pair_keys}
# by U for the three same-batch pairs
pair_rows = []
for a, b in pair_keys:
    key = f'{a} - {b}'
    for u in U:
        mask = np.isclose(df.U.values, u)
        p = pair_stats(a, b, mask)
        p.update({'pair': key, 'U': u})
        pair_rows.append(p)
    p = pair_stats(a, b)
    p.update({'pair': key, 'U': 'ALL'})
    pair_rows.append(p)
paired = pd.DataFrame(pair_rows)
paired.to_csv(DATA / '四方案配对统计.csv', index=False)

# ---------------- timing / search tables ----------------
time_rows = []
for s, label in [('Fixed2', '固定两阶段'), ('MCMFFixed', '固定 MCMF'), ('MCMFDyn', '动态 MCMF'), ('Dyn2S', '动态两阶段（服务器）')]:
    for u in ['ALL'] + U:
        g = df if u == 'ALL' else df[np.isclose(df.U, u)]
        if s == 'Dyn2S':
            ms = g['Dyn2S_Ms']
            base = g['Dyn2S_FixedMs']
            extra = g['Dyn2S_ExtraMs']
            attempts = g['Dyn2S_AttemptsOpen'] + g['Dyn2S_AttemptsSwap'] + g['Dyn2S_AttemptsClose']
            accepted = g['Dyn2S_AcceptedOpen'] + g['Dyn2S_AcceptedSwap'] + g['Dyn2S_AcceptedClose']
            row = {
                'scheme': s, 'label': label, 'U': u, 'n': len(g),
                'ms_mean': float(ms.mean()), 'ms_median': float(ms.median()),
                'ms_p95': float(ms.quantile(.95)), 'ms_max': float(ms.max()),
                'fixed_ms_mean': float(base.mean()), 'extra_ms_mean': float(extra.mean()),
                'attempts_open': float(g['Dyn2S_AttemptsOpen'].mean()),
                'attempts_swap': float(g['Dyn2S_AttemptsSwap'].mean()),
                'attempts_close': float(g['Dyn2S_AttemptsClose'].mean()),
                'accepted_open': float(g['Dyn2S_AcceptedOpen'].mean()),
                'accepted_swap': float(g['Dyn2S_AcceptedSwap'].mean()),
                'accepted_close': float(g['Dyn2S_AcceptedClose'].mean()),
                'attempts_total': float(attempts.mean()),
                'accepted_total': float(accepted.mean()),
                'accept_rate': float(accepted.sum() / attempts.sum()) if attempts.sum() else None,
                'ms_per_attempt': float(extra.sum() / attempts.sum()) if attempts.sum() else None,
                'rounds': float(g['Dyn2S_Rounds'].mean()),
                'loss_rounds': int(g['Dyn2S_LossRound'].sum()),
                'replay_changed': int(g['Dyn2S_ReplayChanged'].sum()),
                'search_gap_sum': float(g['Dyn2S_SearchGap'].sum()),
            }
        else:
            ms = g[f'{s}_SolverMs']
            row = {
                'scheme': s, 'label': label, 'U': u, 'n': len(g),
                'ms_mean': float(ms.mean()), 'ms_median': float(ms.median()),
                'ms_p95': float(ms.quantile(.95)), 'ms_max': float(ms.max()),
            }
        time_rows.append(row)
timing = pd.DataFrame(time_rows)
timing.to_csv(DATA / '计时与搜索统计.csv', index=False)

search_rows = []
for u in U:
    g = df[np.isclose(df.U, u)]
    search_rows.append({
        'U': u,
        'AttemptsOpen': g['Dyn2S_AttemptsOpen'].mean(),
        'AttemptsSwap': g['Dyn2S_AttemptsSwap'].mean(),
        'AttemptsClose': g['Dyn2S_AttemptsClose'].mean(),
        'AcceptedOpen': g['Dyn2S_AcceptedOpen'].mean(),
        'AcceptedSwap': g['Dyn2S_AcceptedSwap'].mean(),
        'AcceptedClose': g['Dyn2S_AcceptedClose'].mean(),
        'Rounds': g['Dyn2S_Rounds'].mean(),
        'LossRounds': int(g['Dyn2S_LossRound'].sum()),
        'ReplayChanged': int(g['Dyn2S_ReplayChanged'].sum()),
        'SearchGapSum': int(g['Dyn2S_SearchGap'].sum()),
        'Ms': g['Dyn2S_Ms'].mean(),
        'FixedMs': g['Dyn2S_FixedMs'].mean(),
    })
pd.DataFrame(search_rows).to_csv(DATA / '搜索尝试与重放.csv', index=False)

# overall table for download
overall_rows = []
for s in SCHEMES:
    d = overall[s]
    overall_rows.append({
        'scheme': s,
        'served': d['Served'], 'full_pct': d['FullPct'], 'zero_pct': d['ZeroPct'],
        'transport': d['Transport'], 'groups': d['Groups'], 'maxlayer': d['MaxLayer'],
        'solver_ms_mean': d.get('SolverMsMean'),
        'solver_ms_median': d.get('SolverMsMedian'),
        'solver_ms_p95': d.get('SolverMsP95'),
        'solver_ms_max': d.get('SolverMsMax'),
    })
pd.DataFrame(overall_rows).to_csv(DATA / '四方案总体汇总.csv', index=False)

# extra convenient facts
loss = df[df['Dyn2S_LossRound'] == 1]
replay = df[df['Dyn2S_ReplayChanged'] == 1]
facts = {
    'n': len(df),
    'overall': overall,
    'overall_pairs': overall_pairs,
    'by_u': by_u.to_dict(orient='records'),
    'by_topology': by_t.to_dict(orient='records'),
    'dyn2s': {
        'loss_rounds': int(df['Dyn2S_LossRound'].sum()),
        'loss_clients_total': float((df['Fixed2_Served'] - df['Dyn2S_Served'])[df['Dyn2S_LossRound'] == 1].sum()),
        'loss_clients_mean': float((df['Fixed2_Served'] - df['Dyn2S_Served'])[df['Dyn2S_LossRound'] == 1].mean()),
        'loss_clients_max': float((df['Fixed2_Served'] - df['Dyn2S_Served']).max()),
        'replay_changed': int(df['Dyn2S_ReplayChanged'].sum()),
        'replay_gap_sum': float(df['Dyn2S_SearchGap'].sum()),
        'replay_gap_max': float(df['Dyn2S_SearchGap'].max()),
        'replay_positive': int((df['Dyn2S_SearchGap'] > 0).sum()),
        'replay_negative': int((df['Dyn2S_SearchGap'] < 0).sum()),
        'total_attempts': int((df['Dyn2S_AttemptsOpen'] + df['Dyn2S_AttemptsSwap'] + df['Dyn2S_AttemptsClose']).sum()),
        'total_accepted': int((df['Dyn2S_AcceptedOpen'] + df['Dyn2S_AcceptedSwap'] + df['Dyn2S_AcceptedClose']).sum()),
        'total_fixed_extra_ms': float(df['Dyn2S_ExtraMs'].sum()),
        'ms_per_attempt_all': float(df['Dyn2S_ExtraMs'].sum() / (df['Dyn2S_AttemptsOpen'] + df['Dyn2S_AttemptsSwap'] + df['Dyn2S_AttemptsClose']).sum()),
    },
}
(DATA / 'summary.json').write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding='utf-8')

print('Overall:')
for s in SCHEMES:
    d = overall[s]
    print(f"  {s:10s} served={d['Served']:.4f} full={d['FullPct']:.2f}% zero={d['ZeroPct']:.2f}% "
          f"transport={d['Transport']:.3f} groups={d['Groups']:.3f}")
print('Dyn2S timing:', {k: overall['Dyn2S'][k] for k in ['FixedMsMean', 'MsMean', 'MsMedian', 'MsP95', 'MsMax', 'ExtraMsMean']})
print('Dyn2S search:', {k: overall['Dyn2S'][k] for k in ['AttemptsOpen', 'AttemptsSwap', 'AttemptsClose', 'AcceptedOpen', 'AcceptedSwap', 'AcceptedClose', 'Rounds', 'Candidates', 'LossRounds', 'ReplayChanged', 'SearchGapSum', 'SearchGapMax']})
print('Pairs:')
for k, p in overall_pairs.items():
    print(' ', k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in p.items() if x in ['served_diff_mean', 'served_diff_se', 'more', 'less', 'equal', 'full_diff_mean', 'zero_diff_mean', 'transport_diff_mean', 'groups_diff_mean', 'same_transport_diff_mean', 'bothfull_transport_diff_mean']})
print('wrote:', DATA)
