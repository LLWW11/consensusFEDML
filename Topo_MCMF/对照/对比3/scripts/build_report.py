# -*- coding: utf-8 -*-
"""Build the server-batch dynamic-two-stage addendum report."""
import base64
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比3')
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
REF = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2\四种调度方案对比报告.html')
df = pd.read_csv(DATA / 'per_snapshot.csv')
cells = pd.read_csv(DATA / '五方案分档统计.csv')
summary = json.loads((DATA / 'summary.json').read_text(encoding='utf-8'))
timing = pd.read_csv(DATA / '计时与搜索统计.csv')
search = pd.read_csv(DATA / '搜索尝试与重放.csv')

TOPO = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
U = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SCHEMES = ['Fixed2', 'HistDyn', 'MCMFDyn', 'Dyn2S']
SHORT = {'Fixed2': '固定两阶段', 'HistFixed': '历史固定两阶段', 'HistDyn': '动态两阶段（历史批）',
         'MCMFFixed': '固定 MCMF', 'MCMFDyn': '动态 MCMF', 'Dyn2S': '动态两阶段（服务器）'}
COLOR = {'Fixed2': 'c0', 'HistDyn': 'c1', 'MCMFFixed': 'c2', 'MCMFDyn': 'c3', 'Dyn2S': 'c4'}


def f2(x):
    return f'{x:.2f}'


def f3(x):
    return f'{x:.3f}'


def pct(x):
    return f'{100 * x:.2f}%'


def signed(x, nd=3):
    return f'{x:+.{nd}f}'.replace('-', '−')


def table_html(headers, rows, numeric):
    out = ['<div class="card scroll"><table><thead><tr>']
    for h, num in zip(headers, numeric):
        out.append(f'<th class="{"number" if num else ""}">{h}</th>')
    out.append('</tr></thead><tbody>')
    for row in rows:
        out.append('<tr>')
        for i, (val, num) in enumerate(zip(row, numeric)):
            if isinstance(val, tuple):
                text, extra = val
            else:
                text, extra = val, ''
            cls = ('number ' if num else '') + extra
            out.append(f'<td class="{cls.strip()}">{text}</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def img_tag(name, alt):
    b64 = base64.b64encode((FIG / name).read_bytes()).decode('ascii')
    return f'<img alt="{alt}" loading="lazy" src="data:image/png;base64,{b64}"/>'


def csv_link(path, label):
    b64 = base64.b64encode(Path(path).read_bytes()).decode('ascii')
    return f'<a download="{label}" href="data:text/csv;base64,{b64}">{label}</a>'


# raw data for interactive charts -------------------------------------------------
raw = []
CHART_SCHEMES = ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']
for _, r in cells.iterrows():
    item = {'拓扑': r.Topology, 'U': float(r.U), '客户端数': int(r.Clients),
            '固定边缘数': int(r.FixedEdges)}
    for s in CHART_SCHEMES:
        item[f'{s}_人数'] = float(r[f'{s}_Served'])
        item[f'{s}_传输时间'] = float(r[f'{s}_Transport'])
        item[f'{s}_全员率'] = float(r[f'{s}_Full'] * 100)
        item[f'{s}_有效组数'] = float(r[f'{s}_Groups'])
    raw.append(item)
raw_json = json.dumps(raw, ensure_ascii=False, separators=(',', ':'))

# CSS reuse prior report stylesheet, add the fifth series -------------------------
ref_html = REF.read_text(encoding='utf-8')
css = re.search(r'<style>(.*?)</style>', ref_html, re.S).group(1)
css += """
:root{--c4:#b02a37}
@media(prefers-color-scheme:dark){:root{--c4:#ff9aa8}}
.note{font-size:12px;color:var(--tertiary);margin:6px 0}
.small{font-size:12px;color:var(--tertiary)}
.tag{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:999px;padding:1px 8px;margin:0 4px 4px 0;color:var(--muted)}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px 18px;margin:10px 0}
.kv div{font-size:13px;color:var(--muted)}
.kv b{color:var(--ink)}
"""

# overall table -------------------------------------------------------------------
def o(s):
    return summary['overall'][s]

mcmf_base_ms = float(df['MCMFDyn_BaseSolverMs'].mean())

rows = [
    ['两阶段最大流，固定边缘', f3(o('Fixed2')['Served']), pct(o('Fixed2')['Full']), pct(o('Fixed2')['Zero']),
     f2(o('Fixed2')['Transport']), f2(o('Fixed2')['Groups']), f'{o("Fixed2")["SolverMsMean"]:.2f} ms'],
    ['两阶段最大流，动态搜索（历史批，参照）', f3(o('HistDyn')['Served']), pct(o('HistDyn')['Full']),
     pct(o('HistDyn')['Zero']), f2(o('HistDyn')['Transport']), f2(o('HistDyn')['Groups']), '缺少独立计时'],
    ['MCMF，固定边缘', f3(o('MCMFFixed')['Served']), pct(o('MCMFFixed')['Full']), pct(o('MCMFFixed')['Zero']),
     f'<strong>{f2(o("MCMFFixed")["Transport"])}</strong>', f2(o('MCMFFixed')['Groups']),
     f'{o("MCMFFixed")["SolverMsMean"]:.2f} ms'],
    ['MCMF，动态选边', f3(o('MCMFDyn')['Served']), pct(o('MCMFDyn')['Full']),
     f'<strong>{pct(o("MCMFDyn")["Zero"])}</strong>', f2(o('MCMFDyn')['Transport']), f2(o('MCMFDyn')['Groups']),
     f'{o("MCMFDyn")["SolverMsMean"]:.2f} ms<br><span class="small">含固定 A5；同批 A5 {mcmf_base_ms:.2f} ms</span>'],
    ['两阶段最大流，动态搜索（服务器同批，新增）', f'<strong>{f3(o("Dyn2S")["Served"])}</strong>',
     f'<strong>{pct(o("Dyn2S")["Full"])}</strong>', pct(o('Dyn2S')['Zero']), f2(o('Dyn2S')['Transport']),
     f2(o('Dyn2S')['Groups']),
     f'{o("Dyn2S")["MsMean"]:,.2f} ms<br><span class="small">中位 {o("Dyn2S")["MsMedian"]:,.1f} ms；固定基线 {o("Dyn2S")["FixedMsMean"]:.2f} ms</span>'],
    ['历史固定两阶段，仅作配对参照', f3(o('HistFixed')['Served']), pct(o('HistFixed')['Full']),
     pct(o('HistFixed')['Zero']), f2(o('HistFixed')['Transport']), f2(o('HistFixed')['Groups']), '缺少独立计时'],
]
overall_table = table_html(['方案', '平均交付人数 ↑', '全员率 ↑', '零交付率 ↓', '平均模拟传输时间 ↓', '平均有效组数', '平均实际求解耗时'],
                           rows, [False] + [True] * 6)

# U=0.8 ---------------------------------------------------------------------------
rows = []
g08 = df[np.isclose(df.U, 0.8)]
for t in TOPO:
    g = g08[g08.Topology == t]
    vals = {s: g[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']}
    row = [t]
    for s in ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
        txt = f3(vals[s])
        row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - max(vals.values())) < 1e-12 else txt)
    row += [signed(vals['Dyn2S'] - vals['Fixed2']), signed(vals['Dyn2S'] - vals['MCMFDyn']),
            signed(vals['Dyn2S'] - vals['HistDyn'])]
    rows.append(row)
vals = {s: g08[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']}
row = ['五拓扑平均']
for s in ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
    txt = f3(vals[s])
    row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - max(vals.values())) < 1e-12 else txt)
row += [signed(vals['Dyn2S'] - vals['Fixed2']), signed(vals['Dyn2S'] - vals['MCMFDyn']),
        signed(vals['Dyn2S'] - vals['HistDyn'])]
rows.append(row)
u08_table = table_html(['拓扑', '固定两阶段', '固定 MCMF', '动态 MCMF', '动态两阶段（服务器）', '动态两阶段（历史）',
                        '新增动态两阶段<br>− 固定两阶段', '新增动态两阶段<br>− 动态 MCMF', '新增动态两阶段<br>− 历史动态'],
                       rows, [False] + [True] * 8)

# by topology overall served ------------------------------------------------------
rows = []
for t in TOPO:
    g = df[df.Topology == t]
    vals = {s: g[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']}
    row = [t]
    for s in ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
        txt = f3(vals[s])
        row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - max(vals.values())) < 1e-12 else txt)
    row += [signed(vals['Dyn2S'] - vals['Fixed2']), signed(vals['Dyn2S'] - vals['MCMFDyn']),
            signed(vals['Dyn2S'] - vals['HistDyn'])]
    rows.append(row)
vals = {s: df[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']}
row = ['五拓扑平均']
for s in ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
    txt = f3(vals[s])
    row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - max(vals.values())) < 1e-12 else txt)
row += [signed(vals['Dyn2S'] - vals['Fixed2']), signed(vals['Dyn2S'] - vals['MCMFDyn']),
        signed(vals['Dyn2S'] - vals['HistDyn'])]
rows.append(row)
topo_served_table = table_html(['拓扑', '固定两阶段', '固定 MCMF', '动态 MCMF', '动态两阶段（服务器）', '动态两阶段（历史）',
                               '新增动态两阶段<br>− 固定两阶段', '新增动态两阶段<br>− 动态 MCMF', '新增动态两阶段<br>− 历史动态'],
                              rows, [False] + [True] * 8)

# full/zero by U -----------------------------------------------------------------
rows = []
for u in U:
    g = df[np.isclose(df.U, u)]
    row = [f'{u:.1f}']
    for s in ['Fixed2', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
        row.append(pct(g[f'{s}_Full'].mean()))
    for s in ['Fixed2', 'MCMFDyn', 'Dyn2S', 'HistDyn']:
        row.append(pct(g[f'{s}_Zero'].mean()))
    rows.append(row)
fullzero_table = table_html(['U', '固定两阶段<br>全员率', '动态 MCMF<br>全员率', '新增动态两阶段<br>全员率', '历史动态<br>全员率',
                            '固定两阶段<br>零交付率', '动态 MCMF<br>零交付率', '新增动态两阶段<br>零交付率', '历史动态<br>零交付率'],
                           rows, [False] + [True] * 8)

# paired table -------------------------------------------------------------------
rows = []
for a, b, label in [('Dyn2S', 'Fixed2', '新增动态两阶段 − 固定两阶段'),
                    ('Dyn2S', 'MCMFDyn', '新增动态两阶段 − 动态 MCMF'),
                    ('MCMFDyn', 'Fixed2', '动态 MCMF − 固定两阶段'),
                    ('Dyn2S', 'HistDyn', '新增动态两阶段 − 历史动态（跨批）')]:
    p = summary['overall_pairs'][f'{a} - {b}']
    time_saved = -(p['transport_diff_mean'])
    rows.append([label, signed(p['served_diff_mean']), signed(time_saved),
                 f'{p["more"]:,}', f'{p["less"]:,}', f'{p["equal"]:,}',
                 signed(p['same_transport_diff_mean'], 2), signed(p['bothfull_transport_diff_mean'], 2)])
paired_table = table_html(['对比', '每轮增员 ↑', '每轮节时 ↑', '多交付轮数', '少交付轮数', '持平轮数',
                           '同人数非空时差（目标−基线）', '双方全员时差（目标−基线）'],
                          rows, [False] + [True] * 7)

# timing/search by U --------------------------------------------------------------
ratio = df.groupby('U')['Dyn2S_Ms'].mean() / df.groupby('U')['MCMFDyn_SolverMs'].mean()
rows = []
for u in U:
    g = df[np.isclose(df.U, u)]
    attempts = g['Dyn2S_AttemptsOpen'] + g['Dyn2S_AttemptsSwap'] + g['Dyn2S_AttemptsClose']
    accepted = g['Dyn2S_AcceptedOpen'] + g['Dyn2S_AcceptedSwap'] + g['Dyn2S_AcceptedClose']
    rows.append([f'{u:.1f}', f'{g["Dyn2S_Ms"].mean():,.0f}', f'{g["Dyn2S_FixedMs"].mean():,.0f}',
                 f'{attempts.mean():.1f}', f'{accepted.mean():.2f}',
                 f'{100 * accepted.sum() / attempts.sum():.2f}%', f'{g["Dyn2S_ExtraMs"].sum() / attempts.sum():.1f}',
                 f'{g["MCMFDyn_SolverMs"].mean():,.0f}', f'{ratio[u]:,.1f}×',
                 f'{int(g["Dyn2S_LossRound"].sum())}/{int(g["Dyn2S_ReplayChanged"].sum())}'])
timing_table = table_html(['U', '新增动态两阶段<br>求解耗时 ms', '其中固定基线<br>ms', 'HFL 评价次数<br>每快照', '接受次数<br>每快照',
                           '接受率', '每次评价<br>ms', '动态 MCMF<br>ms', '耗时比<br>新增/动态 MCMF', '损失轮 /<br>重放改变轮'],
                          rows, [False] + [True] * 10)

# action breakdown ---------------------------------------------------------------
att = [o('Dyn2S')['AttemptsOpen'], o('Dyn2S')['AttemptsSwap'], o('Dyn2S')['AttemptsClose']]
acc = [o('Dyn2S')['AcceptedOpen'], o('Dyn2S')['AcceptedSwap'], o('Dyn2S')['AcceptedClose']]
rows = []
for name, a, c in zip(['Open（加边）', 'Swap（换边）', 'Close（删边）'], att, acc):
    rows.append([name, f'{a:.2f}', f'{100 * a / sum(att):.1f}%', f'{c:.3f}', f'{100 * c / a:.2f}%' if a else '—',
                 f'{100 * c / sum(acc):.1f}%'])
rows.append(['合计', f'{sum(att):.2f}', '100.0%', f'{sum(acc):.3f}', f'{100 * sum(acc) / sum(att):.2f}%', '100.0%'])
action_table = table_html(['动作', '评价次数/快照', '占评价次数', '接受次数/快照', '动作接受率', '占接受次数'],
                          rows, [False] + [True] * 5)

# top replay gap examples -------------------------------------------------------
worst = df.loc[df['Dyn2S_SearchGap'].nlargest(5).index,
               ['Topology', 'U', 'Round', 'Fixed2_Served', 'Dyn2S_SearchServed', 'Dyn2S_Served', 'Dyn2S_SearchGap']]
rows = []
for _, r in worst.iterrows():
    rows.append([r.Topology, f'{r.U:.1f}', f'{int(r.Round)}', f'{int(r.Fixed2_Served)}', f'{int(r.Dyn2S_SearchServed)}',
                 f'{int(r.Dyn2S_Served)}', f'{int(r.Dyn2S_SearchGap)}'])
worst_table = table_html(['拓扑', 'U', '轮次', '固定两阶段交付', '搜索分数', '最终重放交付', '搜索−最终'],
                         rows, [False] + [True] * 6)

# data source table -------------------------------------------------------------
rows = [
    ['新增动态两阶段（服务器同批）', '<code>对照/TopoOpt_2StageMF_MultiTopo_server/Topo_2StageMF_Dynamic_server/Results/Dynamic_2StageMF/Topo_&lt;拓扑&gt;/&lt;拓扑&gt;_dynamic_2stage_clientonly_L8_duration200_epoch1000.mat</code>',
     '服务器同批', '5×8×1000', '每轮重放固定归档；<code>fixed</code> / <code>dynamic</code> / <code>stats</code>；<code>fixed.Map</code> 与原固定归档一致'],
    ['固定两阶段（已有）', '<code>对照/TopoOpt_2StageMF_MultiTopo_server/TopoOpt_2StageMF_MultiTopo_server/Results/Topo_L8_Dura200_U/…</code>',
     '服务器同批', '5×8×1000', '与新增动态两阶段 <code>fixed</code> 的 Served/Groups/MaxLayer/Transport 逐轮一致'],
    ['动态 MCMF（已有）', '<code>动态边缘/Topo_MCMF_Dynamic_V2/Results/Dynamic_MCMF_V2/…</code>',
     '服务器同批', '5×8×1000', '固定 A5 保底 + 局部增员；<code>dynamic</code> / <code>stats</code>'],
    ['历史批动态/固定（参照）', '<code>Topo_other/…/Result_JICN3/jieguo_*_epoch1000.mat</code>；Metro 例外',
     '历史批', '5×8×1000', '仅用于结构对照；与服务器同批不能逐轮配对；无独立计时'],
]
source_table = table_html(['方案', '来源归档（相对 对照/ 或工程根）', '批次', '规模', '说明'], rows, [False, False, False, False, False])

# HTML ---------------------------------------------------------------------------
html = f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>动态两阶段补跑对比｜服务器同批五种方案</title><style>{css}</style>
<body><header class="page-header"><h1>HFLSnF　/　动态两阶段补跑</h1><div class="page-meta">2StageMF · MCMF　｜　固定 / 动态　｜　8 层 · 5 波长 · 模型时长 200</div></header>
<main class="container"><section id="s0"><h1>动态两阶段补跑：交付、时延与求解耗时的五方案对照</h1>
<nav><a href="#s0">摘要</a><a href="#s1">数据与核验</a><a href="#s2">整体结果</a><a href="#s3">交付表现</a><a href="#s4">配对差异</a><a href="#s5">求解成本</a><a href="#s6">重放与机制</a><a href="#s7">结论与建议</a><a href="#s8">数据来源与限制</a></nav>
<div class="metric-grid"><div class="metric"><div class="metric-label">实验范围</div><div class="metric-value">5 种拓扑</div><div class="legend-note">8 档利用率 × 每档 1,000 轮</div></div><div class="metric"><div class="metric-label">最高平均交付人数</div><div class="metric-value">35.290 人</div><div class="legend-note">动态两阶段 · 服务器同批</div></div><div class="metric"><div class="metric-label">最短平均模拟传输时间</div><div class="metric-value">143.21</div><div class="legend-note">MCMF · 固定边缘</div></div><div class="metric"><div class="metric-label">平均求解耗时</div><div class="metric-value">16,032 ms</div><div class="legend-note">动态两阶段；动态 MCMF 531 ms</div></div></div>
<p><strong>服务器同批动态两阶段终于补齐，并且固定 A5 与固定两阶段逐轮一致。它把平均交付人数推到 35.290（固定两阶段 33.776，动态 MCMF 35.118），但平均单快照求解耗时 16.03 s，是动态 MCMF（0.53 s）的 30.2 倍、固定两阶段（99.45 ms）的 161 倍。</strong> 换言之，动态 MCMF 已经拿到了新增动态两阶段相对固定两阶段增益的约 88.7%，却只用了约 3.3% 的求解时间；新增动态两阶段多出的 0.172 人，代价是 30 倍时间、+4.21 模拟时间单位和 +0.58 个有效组。</p>
<p>本报告在上一版“四种调度方案对比”的基础上加入服务器同批动态两阶段。上一版中动态两阶段与动态 MCMF 属于两个批次，只能做均值对照；这次新增结果与固定两阶段、固定 MCMF、动态 MCMF 共用同一批 40,000 个快照，所有差距可以逐轮配对。历史批动态两阶段继续作为<span class="tag">跨批参照</span>保留，但不用于因果归因。</p>
</section>

<h2 id="s1">1. 本轮补跑数据与核验</h2>
<p>新增目录为 <code>Topo_2StageMF_Dynamic_server</code>：在服务器同批快照上，每轮以固定归档的 A5 边缘集为起点，只用两阶段最大流（<code>HFL_SnF_v5</code>）评价，按 <code>two_stage_clientonly</code> 的 Open / Swap / Close 顺序搜索，最后按编号排序重算。与历史批动态两阶段相比，它有三处实现差异：<strong>从固定 A5 非空组出发</strong>（不是历史批的 2 跳初始化）、<strong>Close 也要求交付人数严格增加</strong>（历史批 Close 允许不下降）、<strong>不使用诊断字段、无固定解回退</strong>。这些差异决定了下面的“平均边缘数/组数/最晚层”形态。</p>
<ul>
<li><strong>固定校验已通过。</strong> 对全部 40,000 轮，新增归档的 <code>fixed.Served / Groups / MaxLayer / TransportTime / Map</code> 与服务器固定归档的对应字段逐项一致；新增的 <code>fixed.Served / Groups / MaxLayer / Transport</code> 也与上一版 <code>对比2</code> 的 <code>Fixed2</code> 逐轮一致。固定两阶段的基线可视为同一条。</li>
<li><strong>快照配置一致。</strong> 5 种拓扑、U=0.1…0.8、每种拓扑每档 1,000 轮；5 波长、8 层、模型时长 200、节点数/云节点/固定 A5 与上一版相同；种子矩阵一致。</li>
<li><strong>计时口径。</strong> <code>dynamic.Seconds</code> = 初始固定 A5 求流 + 局部搜索全部评估 + 最终排序重算；不包含容量重建、校验和写盘。报告中的“求解耗时”均指该口径。历史动态两阶段没有独立计时，不能与新增动态两阶段比较计算成本。</li>
</ul>
{source_table}

<h2 id="s2">2. 整体结果</h2>
<p>下表按 40,000 轮等权平均。模拟传输时间按原始最晚到云层计算：<code>100 + 16 × 最晚到云层</code>，不含聚合时间和求解时间；零交付沿用原定义记为 100。实际求解耗时只统计求解器调用，不含快照生成、校验和写盘。</p>
{overall_table}
<p>新增动态两阶段的平均交付人数最高（35.290），全员率 79.12%，零交付率 0.8575%，平均模拟传输时间 147.84，平均有效组数 8.58。动态 MCMF 的平均交付人数只少 0.172（0.49%），但平均模拟传输时间少 4.21，零交付率持平（0.85% vs 0.86%），求解耗时少 15.50 s（30.2 倍）。固定 MCMF 仍是平均模拟传输时间最短的方案（143.21），固定两阶段仍是求解最快的方案（99.45 ms）。</p>
<p>历史批动态两阶段的平均交付人数与新增方案只差 0.025（统计上不能区分，标准误 0.049），但它的平均模拟传输时间高 19.28 个单位、平均有效组数少 6.52 个、零交付率高 0.82 个百分点；也就是说，两者虽然平均交付人数接近，解的结构完全不同：历史批是<strong>少边缘、较晚完成</strong>的稀疏解，新增方案是<strong>沿用固定 A5、多边缘、较早完成</strong>的稠密解。两者不是同一种搜索策略，且历史批来自另一批快照，不能直接把差异归给算法。</p>

<h2 id="s3">3. 客户端交付与全员率</h2>
<p>选择拓扑可同步更新四张曲线图和逐档表。移动指针、轻触图表或使用方向键，可查看同一利用率下的读数。曲线包含 5 个方案：固定两阶段、固定 MCMF、动态 MCMF、新增动态两阶段（服务器）、历史动态（参照）。</p>
<div class="choices" id="filters"></div><div class="legend" id="legend"></div>
<div class="row" id="charts"></div><h3 id="caption"></h3><div class="card scroll" id="values"></div>
<p class="legend-note">每个点为五拓扑等权平均（或所选拓扑）的 1,000 轮均值。历史动态来自历史批次，仅作参照；其余四条同批。</p>
<details><summary>展开五拓扑原图 · 平均成功交付人数</summary><p>{img_tag('平均成功交付人数_补跑.png', '平均成功交付人数')}</p></details>
<details><summary>展开五拓扑原图 · 全员交付率</summary><p>{img_tag('全员交付率_补跑.png', '全员交付率')}</p></details>

<h3 id="u08">U=0.8 的分拓扑结果</h3>
<p>前五列为平均交付人数；后三列为差值（正表示新增动态两阶段交付更多）。历史动态列仅作跨批参照。</p>
{u08_table}
<p>U=0.8 时，新增动态两阶段在 Metro、USNET、Germany50、TA2 四个拓扑上平均交付人数最高；OPEN 上动态 MCMF 略高 0.026。五拓扑平均新增动态两阶段 23.453，比固定两阶段高 5.918，比动态 MCMF 高 0.687，比历史动态高 0.189。新增方案相对动态 MCMF 的优势主要集中在 Germany50（+1.794）和 TA2（+1.290）；Metro +0.116、USNET +0.262，OPEN −0.026。</p>
<p>全员率与零交付率回答不同问题。U=0.8 时全员率：固定两阶段 9.76%、固定 MCMF 12.68%、动态 MCMF 16.56%、新增动态两阶段 18.06%、历史动态 18.52%；零交付率：9.58%、8.92%、4.02%、4.08%、8.62%。<strong>新增动态两阶段在 U=0.8 的全员率高于动态 MCMF，但零交付率略高 0.06 个百分点；历史动态全员率最高，零交付率也最高。</strong> 因此不能只用一个尾部指标评价方案；新增方案的整体零交付率 0.86% 与动态 MCMF 的 0.85% 基本持平，显著优于历史动态的 1.68%。</p>
<h3>各拓扑全量平均交付人数</h3>
{topo_served_table}
<p>全量平均下，新增动态两阶段在 Metro、USNET、Germany50、TA2 四个拓扑高于动态 MCMF（分别 +0.021、+0.053、+0.474、+0.316），OPEN 低 0.007；对手固定两阶段则五个拓扑全部更高。相对历史动态，新增在 Metro、USNET、TA2 更高，在 Germany50 低 0.206、OPEN 低 0.011，五拓扑平均只高 0.025。</p>
<h3>各利用率全员率与零交付率</h3>
{fullzero_table}
<details><summary>展开五拓扑原图 · 平均模拟传输时间</summary><p>{img_tag('平均模拟传输时间_补跑.png', '平均模拟传输时间')}</p></details>

<h2 id="s4">4. 同批配对：新增动态两阶段到底多拿了多少</h2>
<p>配对统计以 40,000 轮逐轮作差。增员 = 目标方案 − 基线方案；节时 = 基线方案 − 目标方案（正值表示目标更快）；同人数非空时差、双方全员时差均为“目标−基线”的模拟传输时间差（正值表示目标更晚）。</p>
{paired_table}
<p>与固定两阶段相比，新增动态两阶段有 8,651 轮多交付、53 轮少交付、31,296 轮持平；全员轮次从 29,699 增加到 31,648（+1,949 轮），没有出现“从全员掉到非全员”的轮次。同人数且非空的 30,956 轮传输时间差为 0，双方全员的 29,699 轮时间差也为 0：<strong>新增动态两阶段在“同人数”时基本保持固定 A5 的时序，不靠拖晚来换同人数。</strong></p>
<p>与动态 MCMF 相比，新增动态两阶段有 2,995 轮多交付、1,167 轮少交付、35,838 轮持平；全员轮次多 318（388 升、70 降）。但同人数且非空的 35,499 轮平均晚 4.64 个时间单位，双方全员的 31,260 轮平均晚 5.07 个时间单位，平均有效组数多 0.58：<strong>新增动态两阶段赢得人数和全员率，却付出时延/组数代价；动态 MCMF 在相同人数下更早完成、更少边缘组。</strong> 这也解释了为什么新增动态两阶段的全量平均传输时间（147.84）反而高于动态 MCMF（143.63）。</p>
<p>与历史动态的跨批配对只用于描述：新增动态两阶段平均只多 0.025 人（标准误 0.049，不能视为显著），全员率低 0.30 个百分点，零交付率低 0.82 个百分点，平均模拟传输时间少 19.28，平均有效组数多 6.52。两者不是同一搜索策略，且历史批与服务器批的快照不同，不能把 0.025 解释为“新增实现更优”。</p>

<h2 id="s5">5. 求解成本：新增方案的时间花在了哪里</h2>
<details><summary>展开求解耗时原图（对数轴）</summary><p>{img_tag('求解耗时_补跑.png', '求解耗时')}</p></details>
<p>新增动态两阶段的平均单快照耗时为 16,032.25 ms（中位数 237.65 ms，P95 115,999.45 ms，最大 564,963.34 ms）；固定两阶段 99.45 ms、固定 MCMF 502.29 ms、动态 MCMF 530.75 ms。动态两阶段 40,000 轮累计约 641,290 s（约 178 h）求解时间，动态 MCMF 约 21,230 s（约 5.9 h），固定两阶段约 3,978 s（约 1.1 h）。<strong>它不是“稍慢”，而是数量级差距；且均值被高负载尾部拉高，典型轮次（中位）虽然只有 238 ms，但高负载轮次可达分钟级。</strong></p>
{action_table}
<p>平均每快照 126.55 次 HFL 评价（Open 14.39、Swap 109.28、Close 2.88），接受 0.765 次，<strong>接受率只有 0.60%</strong>；Swap 占全部评价的 86.4%，是主要瓶颈。Close 平均只接受 0.00045 次/快照，几乎从不删边。平均每次评价 125.9 ms，与一次两阶段 HFL 求解的成本一致，因此总耗时基本由“评价次数 × 单次求解”决定。</p>
{timing_table}
<p>分档看，U=0.1 时新增动态两阶段只需 0.41 s（固定基线 0.13 s），U=0.8 时升到 54.3 s（固定基线 0.10 s）；相对动态 MCMF 的倍数从 2.6 倍升到 87.3 倍。也就是说，<strong>低负载时新增方案多花 2–7 倍时间只换来 ≤0.04 人；高负载时才出现 +0.69 人的收益，但时间已高两个数量级。</strong> 如果按 40,000 轮整体看，动态 MCMF 的时间仅为新增动态两阶段的 3.3%，却拿到新增相对固定两阶段增益的 88.7%（1.343/1.514）。</p>

<h2 id="s6">6. 重放不一致、损失轮与机制解释</h2>
<p>新增归档同时给出 <code>SearchServed</code>（搜索过程中记录的最高交付分数）与最终 <code>dynamic.Served</code>（按编号排序后重新求解的实际交付）。两者有 199 轮不一致（0.50%），且<strong>全部是最终结果低于搜索分数</strong>；累计少 1,028 个客户端，单轮最大差 16 人。最终结果低于固定两阶段的有 53 轮（0.13%），累计少 211 人，单轮最大少 12 人；其中 U=0.8 有 32 轮、U=0.7 有 13 轮、U=0.6 有 5 轮、U=0.5 有 3 轮。搜索分数均值 35.3157，最终 35.2900，差 0.0257；如果没有重放损失，新增相对动态 MCMF 的 +0.172 会变成约 +0.197。</p>
{worst_table}
<p>原因在实现：<code>two_stage_clientonly.m</code> 在每轮的 <code>try_move</code> 中记录 <code>best=score</code>（对当前顺序的边集求值，且只删除未交付客户端的空组），搜索结束后再调用 <code>final=evaluate(...,sort(edges),cloud)</code> 按编号排序重算；<code>HFL_SnF_v5</code> 的分配对边缘顺序敏感，排序后可能重新分配失败，于是最终交付低于搜索分数。代码没有用最终重放结果回退或重搜，因此 <code>LossRounds</code> / <code>ReplayChanged</code> 非零。历史动态两阶段也有 61 轮低于其固定基线（上一版报告已观察到），说明这不是新增代码独有的现象；新增代码的价值是把二者显式记录了出来。</p>
<p>结构上，新增动态两阶段从固定 A5 的非空组开始（平均 8.31 个），最终平均 8.58 个边缘/8.58 个有效组；相对完整固定 A5（含空组平均 9.20 个）只新增 0.49 个、删除 1.11 个节点。它几乎不删边（Close 接受率≈0），因此保留了固定 A5 的低层数（平均最晚层 2.99，对应模拟传输时间 147.84）。历史动态平均只有 2.06 个有效组、最晚层 4.20（167.12）：它是一个更稀疏、更晚到云的解，全员率略高但零交付率也更高。动态 MCMF 平均 8.00 个有效组、最晚层 2.73（143.63），并且同人数不变时不会变慢；它用固定 A5 的费用/层目标做局部增员，因此兼顾了交付和时延。</p>
<p>为什么新增动态两阶段在 U=0.8 能比动态 MCMF 高 0.687？高负载下固定 A5 本身已远未全员（U=0.8 固定两阶段全员率仅 9.76%），搜索空间大；新增方案做的是“全候选 × 全边”的 Swap 穷举，接受率虽低但搜索更彻底，能多找到一部分增员组合。代价是 54.3 s/快照 vs 动态 MCMF 0.62 s（87 倍）。低负载时固定 A5 已接近全员，新增方案几乎没有增员空间（U=0.1–0.3 仅 +0.008…+0.153），却仍执行 Open/Swap 扫描，时间从 0.41 s 起，性价比很低。</p>

<h2 id="s7">7. 结论与建议</h2>
<ul>
<li><strong>新增动态两阶段是“质量上界参照”，不是生产默认。</strong> 它把平均交付人数推到 35.290、全员率推到 79.12%，但平均求解 16.03 s、P95 116 s、最大 565 s；动态 MCMF 只少 0.172 人、全员率少 0.80 个百分点，却只用 0.53 s，且在 Metro/OPEN 等拓扑上与新增互有胜负。若目标是低成本运行、低时延和低零交付，<strong>动态 MCMF 仍是 Pareto 拐点</strong>：相对固定两阶段的 +1.343 人（新增为 +1.514），耗时仅 0.53 s（新增为 16.03 s）。</li>
<li><strong>只有当“高负载 + 交付人数绝对优先 + 计算资源充足”时才考虑新增动态两阶段。</strong> 典型是 U≥0.7 的 Germany50 / TA2：U=0.8 新增比动态 MCMF 多 1.79 / 1.29 人；但单快照已到 60.2 s / 174.7 s 均值，必须做离线批处理级预算。低负载（U≤0.4）没有使用价值：多 0.08 人以内，时间却多 2.6–7.5 倍。</li>
<li><strong>先修重放不一致，再谈生产化。</strong> 199 轮搜索分数与最终交付不一致、53 轮最终低于固定基线、单轮最多丢 16 人，属于可观测的正确性/稳健性风险。建议：每次 <code>try_move</code> 前对候选边集做规范排序（或评估后按同一顺序重算），接受动作时用最终排序后的分数；搜索结束前对 <code>search-best</code> 做真实重放，若低于固定基线则回退固定解；至少把 <code>SearchServed</code>、最终 <code>Served</code>、<code>LossRounds</code> 作为发布指标。</li>
<li><strong>若保留新增方案，优先减少 Swap 评价次数。</strong> 86.4% 的评价来自 Swap，接受率仅 0.61%，且 Close 几乎不接受；可用候选排序/上界剪枝/缓存同一边集/提前结束（出现改善即停止）、限制每轮 Swap 次数，或把固定 A5 保底与动态 MCMF 的局部束搜索结合。目标是在高负载保持大部分 +0.69 人收益，把时间压到秒级以下。</li>
<li><strong>不要把“历史动态 35.265”与“新增动态 35.290”的 0.025 当作算法提升。</strong> 两者批次、搜索起点、Close 规则不同；历史动态是稀疏解，新增是固定 A5 稠密解。若需要比较两种动态策略，应把历史 <code>DynEdgeSet</code> 放到服务器容量上做同快照 MCMF 重放，再比较人数、时段和求解成本。</li>
<li><strong>动态 MCMF 仍有改进空间，但方向与新增方案不同。</strong> 上一轮分析指出的固定 A5 锚定、MaxNewRelays=2、TopCandidates=4、MaxFinalists=1 等限制仍在；本次结果进一步说明“额外人数”主要来自更彻底的组合搜索，而不是更强的单次 MCMF 目标。若希望追平新增方案的 Germany50/TA2 优势，应优先扩大动态 MCMF 的候选/搜索预算并做同批评测，而不是直接采用 16 s/快照的新增实现。</li>
</ul>

<h2 id="s8">8. 数据来源、核查与限制</h2>
{source_table}
<ul>
<li><strong>数据规模与核验。</strong> 新增 5 个归档、每个 1,000×8 轮；固定 A5 与服务器固定归档逐轮一致（Served / Groups / MaxLayer / TransportTime / Map 全部通过），且与上一版 <code>Fixed2</code> 的 Served/Groups/MaxLayer/Transport 逐轮一致；种子矩阵与 U 配置一致。上一版四方案的逐轮表已作为基线合并，合并后 40,000 行。</li>
<li><strong>跨批限制。</strong> 历史动态两阶段来自历史批（直接生成 8 层；服务器批先生成 10 层取前 8 层），且其算法是“目标 2 跳初始化 + Close 允许不下降”，与新增实现的“固定 A5 + 严格增 Close”不同；因此新增与历史动态只能做描述性对照，不能做因果配对；本报告只在明确标注处引用。</li>
<li><strong>计时限制。</strong> 新增动态两阶段只记录单快照内部耗时（含固定 A5 求流），不含容量重建、校验、写盘；固定两阶段/固定 MCMF/动态 MCMF 的平均耗时来自服务器归档，运行环境与并行负载可能略有不同（新增固定基线 103.05 ms 与既有固定两阶段 99.45 ms 相差约 3.6%）。但 16.03 s 与 0.53 s 的差距是数量级，远大于环境误差。历史动态没有独立计时，不能比较计算成本。</li>
<li><strong>模拟时间口径。</strong> 报告只比较 <code>100 + 16 × 最晚到云层</code> 的模拟传输时间，不包含聚合时间；两阶段与 MCMF 的聚合时间口径不同，故未合并。全员率、零交付率、平均交付人数均按 40,000 轮等权统计；分拓扑/分 U 表格均为该组 1,000 轮均值。</li>
<li><strong>可复现性。</strong> 抽取脚本 <code>scripts/extract_new.m</code> 生成 <code>data/new_dynamic_two_stage.csv</code>；<code>scripts/analyze.py</code> 合并并生成 <code>data/per_snapshot.csv</code>、分档/配对/计时/搜索表与 <code>summary.json</code>；<code>scripts/figures.py</code> 生成本页静态图；<code>scripts/build_report.py</code> 生成 HTML。所有原始算法 <code>.m</code> 文件未修改。</li>
</ul>

<h2 id="s9">9. 离线数据下载</h2>
<p>页面已内嵌全部曲线、原图与汇总表。下载 CSV 可复核分档均值、配对差值、计时与搜索统计；逐轮明细较大，单独存放。</p>
<div class="links">
{csv_link(DATA / '五方案总体汇总.csv', '五方案总体汇总.csv')}
{csv_link(DATA / '五方案分利用率汇总.csv', '五方案分利用率汇总.csv')}
{csv_link(DATA / '五方案分拓扑汇总.csv', '五方案分拓扑汇总.csv')}
{csv_link(DATA / '五方案配对统计.csv', '五方案配对统计.csv')}
{csv_link(DATA / '五方案分档统计.csv', '五方案分档统计.csv')}
{csv_link(DATA / '计时与搜索统计.csv', '计时与搜索统计.csv')}
{csv_link(DATA / '搜索尝试与重放.csv', '搜索尝试与重放.csv')}
<a download="per_snapshot.csv" href="data/per_snapshot.csv">逐轮合并数据（40,000 行）</a>
</div>
<p class="legend-note">上一版报告：<a href="../对比2/四种调度方案对比报告.html">四种调度方案对比报告</a>。本页为动态两阶段补跑分析；历史批动态两阶段仅作参照。</p>
</main>
<script>
const raw={raw_json};
const keys=['Fixed2','HistDyn','MCMFFixed','MCMFDyn','Dyn2S'];
const labels=['两阶段最大流 · 固定边缘','两阶段最大流 · 动态搜索（历史批）','MCMF · 固定边缘','MCMF · 动态选边','两阶段最大流 · 动态搜索（服务器同批）'];
const short=['固定两阶段','动态两阶段（历史）','固定 MCMF','动态 MCMF','动态两阶段（服务器）'];
const metrics=['人数','传输时间','全员率','有效组数'];
const titles=['平均成功交付人数（人）','平均模拟传输时间','全员交付率（%）','平均有效边缘组数'];
const options=['五拓扑平均','Metro','OPEN','USNET','Germany50','TA2'];
let rows=[],at=7,selected=0;
function symbol(i){{return '<i class="dot" style="background:var(--c'+i+')"></i>'}}
legend.innerHTML=labels.map((l,i)=>'<span>'+symbol(i)+l+'</span>').join('');
for(const [i,name] of options.entries()){{
 const b=document.createElement('button');b.textContent=name;b.onclick=()=>selectTopo(i);filters.append(b);
}}
function selectTopo(i){{
 selected=i;[...filters.children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 rows=Array.from({{length:8}},(_,j)=>{{
 const group=raw.filter(r=>+r.U===(j+1)/10&&(!i||r.拓扑===options[i]));
 return metrics.map(m=>keys.map(k=>group.reduce((s,r)=>s+Number(r[k+'_'+m]),0)/group.length))}});
 charts.innerHTML=titles.map((t,j)=>'<div class="card"><h3>'+t+'</h3><svg role="slider" tabindex="0" aria-label="'+t+'，网络利用率" aria-valuemin="0.1" aria-valuemax="0.8" viewBox="0 0 460 230"></svg><div class="read"></div></div>').join('');
 caption.textContent=options[i]+' · 各档交付与传输时间';
 document.getElementById('values').innerHTML='<table><thead><tr><th>U</th>'+['人数','传输时间'].map(m=>short.map(l=>'<th class="number">'+l+' · '+m+'</th>').join('')).join('')+'</tr></thead><tbody>'+rows.map((r,j)=>'<tr><td>'+((j+1)/10).toFixed(1)+'</td>'+r.slice(0,2).map((v,h)=>v.map(x=>'<td class="number '+(x===(h?Math.min(...v):Math.max(...v))?'highlight':'')+'">'+x.toFixed(h?2:3)+'</td>').join('')).join('')+'</tr>').join('')+'</tbody></table>';
 charts.querySelectorAll('svg').forEach(draw);focusAt(at)
}}
function px(j){{return 48+56*j}}
function draw(svg,m){{
 const all=rows.flatMap(r=>r[m]),lo=m===2?0:Math.max(0,Math.floor(Math.min(...all)-.15)),hi=m===2?100:Math.ceil(Math.max(...all)+.15);
 const y=v=>196-172*(v-lo)/(hi-lo);
 let s='';
 for(let j=0;j<=4;j++){{const v=lo+(hi-lo)*j/4;s+='<path d="M48 '+y(v)+'H440" stroke="var(--line)"/><text x="41" text-anchor="end" y="'+(y(v)+4)+'">'+(+v.toFixed(2))+'</text>'}}
 rows.forEach((r,j)=>s+='<text x="'+px(j)+'" y="217" text-anchor="middle">'+((j+1)/10).toFixed(1)+'</text>');
 s+='<text x="455" y="217">U</text><path class="guide" stroke="var(--muted)" stroke-dasharray="3 3"/>';
 keys.forEach((k,i)=>{{
 s+='<polyline fill="none" stroke="var(--c'+i+')" stroke-width="2.4" '+(i===0?'stroke-dasharray="6 3"':'')+' points="'+rows.map((r,j)=>px(j)+','+y(r[m][i])).join(' ')+'"/>';
 rows.forEach((r,j)=>s+='<circle cx="'+px(j)+'" cy="'+y(r[m][i])+'" r="3.4" fill="var(--bg)" stroke="var(--c'+i+')" stroke-width="2"/>')}});
 svg.innerHTML='<g fill="var(--muted)" font-size="12">'+s+'</g>';
 svg.onpointermove=svg.onpointerdown=e=>{{const box=svg.getBoundingClientRect();focusAt(Math.round(((e.clientX-box.left)*460/box.width-48)/56))}};
 svg.onkeydown=e=>{{if(['ArrowLeft','ArrowRight'].includes(e.key)){{e.preventDefault();focusAt(at+(e.key==='ArrowRight'?1:-1))}}}}
}}
function focusAt(j){{
 at=Math.max(0,Math.min(7,j));
 charts.querySelectorAll('svg').forEach((s,m)=>{{
 s.querySelector('.guide').setAttribute('d','M'+px(at)+' 15V196');
 s.nextElementSibling.innerHTML='<strong>U = '+((at+1)/10).toFixed(1)+'</strong>'+rows[at][m].map((v,i)=>'<b title="'+labels[i]+'">'+symbol(i)+v.toFixed(m===0?3:2)+(m===2?'%':'')+'</b>').join('');
 s.setAttribute('aria-valuenow',(at+1)/10);s.setAttribute('aria-valuetext',s.nextElementSibling.textContent)
 }})
}}
selectTopo(0);
</script></body></html>"""
out = ROOT / '动态两阶段补跑对比报告.html'
out.write_text(html, encoding='utf-8')
print('written', out, 'chars', len(html), 'bytes', out.stat().st_size)
