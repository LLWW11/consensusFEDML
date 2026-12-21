# -*- coding: utf-8 -*-
import base64
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2')
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
REF = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比1\三种调度方案对比报告.html')

df = pd.read_csv(DATA / 'per_snapshot.csv')
cells = pd.read_csv(DATA / 'scheme_cells.csv')
summary = json.loads((DATA / 'summary.json').read_text(encoding='utf-8'))
TOPO_ORDER = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
U_ORDER = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SHORT = {'Fixed2': '固定两阶段', 'HistDyn': '动态两阶段', 'MCMFFixed': '固定 MCMF', 'MCMFDyn': '动态 MCMF', 'HistFixed': '历史固定'}

def m(s, field):
    return float(df[f'{s}_{field}'].mean())

def f2(x):
    return f'{x:.2f}'

def f3(x):
    return f'{x:.3f}'

def pct(x):
    return f'{100*x:.2f}%'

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

# ---------- raw data for interactive charts ----------
raw = []
for _, r in cells.iterrows():
    raw.append({
        '拓扑': r.Topology, 'U': float(r.U), '客户端数': int(r.Clients), '固定边缘数': int(r.FixedEdges),
        '固定人数': float(r.Fixed2_Served), '固定传输时间': float(r.Fixed2_Transport), '固定全员率%': float(r.Fixed2_Full * 100), '固定有效组数': float(r.Fixed2_Groups),
        '动态人数': float(r.HistDyn_Served), '动态传输时间': float(r.HistDyn_Transport), '动态全员率%': float(r.HistDyn_Full * 100), '动态有效组数': float(r.HistDyn_Groups),
        'MCMF人数': float(r.MCMFFixed_Served), 'MCMF传输时间': float(r.MCMFFixed_Transport), 'MCMF全员率%': float(r.MCMFFixed_Full * 100), 'MCMF有效组数': float(r.MCMFFixed_Groups),
        '动态MCMF人数': float(r.MCMFDyn_Served), '动态MCMF传输时间': float(r.MCMFDyn_Transport), '动态MCMF全员率%': float(r.MCMFDyn_Full * 100), '动态MCMF有效组数': float(r.MCMFDyn_Groups),
        '历史固定人数': float(r.HistFixed_Served), '历史固定传输时间': float(r.HistFixed_Transport), '历史固定全员率%': float(r.HistFixed_Full * 100), '历史固定有效组数': float(r.HistFixed_Groups),
        '动态边缘数': float(r.HistDyn_Edges), '动态超过固定数量比例%': float(r.HistDyn_ExceedsFixed * 100),
        '动态MCMF新增节点': float(r.MCMFDyn_NewRelays), '动态MCMF删除节点': float(r.MCMFDyn_Dropped),
        '动态MCMF认证率%': float(r.MCMFDyn_Certified * 100), '动态MCMF增员率%': float(r.MCMFDyn_Trigger * 100),
    })
raw_json = json.dumps(raw, ensure_ascii=False, separators=(',', ':'))

# ---------- CSS: reuse the reference report's stylesheet, extend for a 4th series ----------
ref_html = REF.read_text(encoding='utf-8')
mcss = re.search(r'<style>(.*?)</style>', ref_html, re.S)
css = mcss.group(1) if mcss else ''
css += """
:root{--c3:#8a4f9e}
@media(prefers-color-scheme:dark){:root{--c3:#d7b5ff}}
.note{font-size:12px;color:var(--tertiary);margin:6px 0}
.small{font-size:12px;color:var(--tertiary)}
.tag{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:999px;padding:1px 8px;margin:0 4px 4px 0;color:var(--muted)}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;background:var(--positive-bg);color:var(--positive);font-size:12px;font-weight:600}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px 18px;margin:10px 0}
.kv div{font-size:13px;color:var(--muted)}
.kv b{color:var(--ink)}
"""

# ---------- overall table ----------
headers = ['方案', '平均交付人数 ↑', '全员率 ↑', '零交付率 ↓', '平均模拟传输时间 ↓', '平均有效组数', '平均实际求解耗时']
rows = [
    ['两阶段最大流，固定边缘', f3(m('Fixed2', 'Served')), pct(m('Fixed2', 'Full')), pct(m('Fixed2', 'Zero')), f2(m('Fixed2', 'Transport')), f2(m('Fixed2', 'Groups')), f'{df.Fixed2_SolverMs.mean():.2f} ms'],
    ['两阶段最大流，动态搜索', (f'<strong>{f3(m("HistDyn", "Served"))}</strong>', 'highlight'), (f'<strong>{pct(m("HistDyn", "Full"))}</strong>', 'highlight'), pct(m('HistDyn', 'Zero')), f2(m('HistDyn', 'Transport')), f2(m('HistDyn', 'Groups')), '缺少独立计时'],
    ['MCMF，固定边缘', f3(m('MCMFFixed', 'Served')), pct(m('MCMFFixed', 'Full')), pct(m('MCMFFixed', 'Zero')), (f'<strong>{f2(m("MCMFFixed", "Transport"))}</strong>', 'highlight'), f2(m('MCMFFixed', 'Groups')), f'{df.MCMFFixed_SolverMs.mean():.2f} ms'],
    ['MCMF，动态选边', f3(m('MCMFDyn', 'Served')), pct(m('MCMFDyn', 'Full')), (f'<strong>{pct(m("MCMFDyn", "Zero"))}</strong>', 'highlight'), f2(m('MCMFDyn', 'Transport')), f2(m('MCMFDyn', 'Groups')), f'{df.MCMFDyn_SolverMs.mean():.2f} ms<br><span class="small">含保底；同批 A5 {df.MCMFDyn_BaseSolverMs.mean():.2f} ms</span>'],
    ['历史固定两阶段，仅作配对参照', f3(m('HistFixed', 'Served')), pct(m('HistFixed', 'Full')), pct(m('HistFixed', 'Zero')), f2(m('HistFixed', 'Transport')), f2(m('HistFixed', 'Groups')), '缺少独立计时'],
]
overall_table = table_html(headers, rows, [False, True, True, True, True, True, True])

# ---------- U=0.8 table ----------
rows = []
g08 = df[np.isclose(df.U, 0.8)]
for t in TOPO_ORDER:
    g = g08[g08.Topology == t]
    vals = {s: g[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
    best = max(vals.values())
    row = [t]
    for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
        txt = f3(vals[s])
        row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
    row += [signed(vals['HistDyn'] - g.HistFixed_Served.mean()), signed(vals['MCMFDyn'] - vals['MCMFFixed']), signed(vals['MCMFDyn'] - vals['HistDyn'])]
    rows.append(row)
vals = {s: g08[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
best = max(vals.values())
row = ['五拓扑平均']
for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
    txt = f3(vals[s])
    row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
row += [signed(vals['HistDyn'] - g08.HistFixed_Served.mean()), signed(vals['MCMFDyn'] - vals['MCMFFixed']), signed(vals['MCMFDyn'] - vals['HistDyn'])]
rows.append(row)
u08_table = table_html(['拓扑', '固定两阶段', '动态两阶段', '固定 MCMF', '动态 MCMF', '动态两阶段<br>较历史固定', '动态 MCMF<br>较固定 MCMF', '动态 MCMF −<br>动态两阶段'], rows, [False] + [True] * 7)

# ---------- full-load per-topology served table ----------
rows = []
for t in TOPO_ORDER:
    g = df[df.Topology == t]
    vals = {s: g[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
    best = max(vals.values())
    row = [t]
    for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
        txt = f3(vals[s])
        row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
    row.append(signed(vals['MCMFDyn'] - vals['HistDyn']))
    rows.append(row)
vals = {s: df[f'{s}_Served'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
best = max(vals.values())
row = ['五拓扑平均']
for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
    txt = f3(vals[s])
    row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
row.append(signed(vals['MCMFDyn'] - vals['HistDyn']))
rows.append(row)
topo_served_table = table_html(['拓扑', '固定两阶段', '动态两阶段', '固定 MCMF', '动态 MCMF', '动态 MCMF −<br>动态两阶段'], rows, [False] + [True] * 5)

# ---------- full/zero by U table ----------
rows = []
for u in U_ORDER:
    g = df[np.isclose(df.U, u)]
    row = [f'{u:.1f}']
    full_vals = {s: g[f'{s}_Full'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
    zero_vals = {s: g[f'{s}_Zero'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
    for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
        row.append(pct(full_vals[s]))
    for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
        row.append(pct(zero_vals[s]))
    rows.append(row)
fullzero_table = table_html(['U', '固定两阶段<br>全员率', '动态两阶段<br>全员率', '固定 MCMF<br>全员率', '动态 MCMF<br>全员率', '固定两阶段<br>零交付率', '动态两阶段<br>零交付率', '固定 MCMF<br>零交付率', '动态 MCMF<br>零交付率'], rows, [False] + [True] * 8)

# ---------- transport by topology table ----------
rows = []
for t in TOPO_ORDER:
    g = df[df.Topology == t]
    vals = {s: g[f'{s}_Transport'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
    best = min(vals.values())
    row = [t]
    for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
        txt = f2(vals[s])
        row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
    row += [signed(vals['HistDyn'] - vals['MCMFFixed'], 2), signed(vals['MCMFDyn'] - vals['MCMFFixed'], 2), signed(vals['HistDyn'] - vals['MCMFDyn'], 2)]
    rows.append(row)
# average
vals = {s: df[f'{s}_Transport'].mean() for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']}
best = min(vals.values())
row = ['五拓扑平均']
for s in ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']:
    txt = f2(vals[s])
    row.append((f'<strong>{txt}</strong>', 'highlight') if abs(vals[s] - best) < 1e-12 else txt)
row += [signed(vals['HistDyn'] - vals['MCMFFixed'], 2), signed(vals['MCMFDyn'] - vals['MCMFFixed'], 2), signed(vals['HistDyn'] - vals['MCMFDyn'], 2)]
rows.append(row)
transport_table = table_html(['拓扑', '固定两阶段', '动态两阶段', '固定 MCMF', '动态 MCMF', '动态两阶段 −<br>固定 MCMF', '动态 MCMF −<br>固定 MCMF', '动态两阶段 −<br>动态 MCMF'], rows, [False] + [True] * 7)

# ---------- paired table ----------
pairs = [
    ('HistDyn - HistFixed', '历史动态两阶段 vs 历史固定两阶段'),
    ('MCMFFixed - Fixed2', '固定 MCMF vs 服务器固定两阶段'),
    ('MCMFDyn - MCMFFixed', '动态 MCMF vs 固定 MCMF'),
    ('MCMFDyn - Fixed2', '动态 MCMF vs 服务器固定两阶段'),
]
rows = []
for key, label in pairs:
    p = summary['overall_pairs'][key]
    rows.append([label, signed(p['served_diff_mean'], 3), signed(-p['transport_diff_mean'], 3), f"{p['more']:,}", f"{p['less']:,}", signed(p['same_nonempty_time_diff_mean'], 2), signed(p['bothfull_time_diff_mean'], 2)])
paired_table = table_html(['对比', '每轮增员 ↑', '每轮节时 ↑', '多交付轮数', '少交付轮数', '同人数非空时差', '双方全员时差'], rows, [False] + [True] * 6)

# ---------- mechanism table ----------
mech_rows = [
    ['固定两阶段', '固定 A5（4–20 个边缘）', '两阶段最大流：先接入、扣除容量后回云；无预约/费用', '否', f2(m('Fixed2', 'Groups')), '99.45 ms'],
    ['动态两阶段', '候选 1–4 跳（初始目标 2 跳）；Open / Swap / Close 局部搜索', 'Open/Swap 要求人数严格增加；Close 允许人数不下降；只优化人数', '否', f2(m('HistDyn', 'Groups')), '缺少独立计时'],
    ['固定 MCMF', '固定 A5', '回云预约 + 束搜索 + 提前到云 + 接入最小费用流；最小费用/最晚层', '是', f2(m('MCMFFixed', 'Groups')), '502.29 ms'],
    ['动态 MCMF', '固定 A5 保底 + 候选 1–4 跳∪固定；预检上界 / 最小割 / 局部束搜索 / 重放精修', '只接受严格增员（默认 MaxFinalists=1；人数相同不替换）；继承 A5 的费用/层目标', '是（继承 A5）', f2(m('MCMFDyn', 'Groups')), '530.75 ms<br><span class="small">额外 38.30 ms</span>'],
]
mechanism_table = table_html(['方案', '边缘集 / 搜索空间', '目标与接受规则', '显式优化时延', '平均有效组数', '平均求解耗时'], mech_rows, [False, False, False, False, True, True])

# ---------- data source table ----------
src_rows = [
    ['固定两阶段', '<code>对照/TopoOpt_2StageMF_MultiTopo_server/…/Results/Topo_L8_Dura200_U/</code>', '服务器同批', '5×8×1000', 'HFL_SnF_v5；固定 A5；<code>dynamic_edge_search=false</code>；含 <code>solver_seconds</code>'],
    ['固定 MCMF', '<code>对照/Topo_MCMF_timed_server/…/Results/Topo_L8_Dura200_U_timed/</code>', '服务器计时批', '5×8×1000', '固定 A5 回云预约/束搜索/提前到云；含 <code>solver_seconds</code>'],
    ['动态 MCMF', '<code>动态边缘/Topo_MCMF_Dynamic_V2/Results/Dynamic_MCMF_V2/</code>', '服务器同批', '5×8×1000', '固定 A5 保底 + 局部增员；<code>fixed</code>/<code>dynamic</code>/<code>stats</code> 字段'],
    ['动态两阶段 + 历史固定两阶段', '<code>Topo_other/{OPEN,USNET9,Germany50,TA2}/Result_JICN3/jieguo_*_epoch1000.mat</code>；Metro 取 <code>Topo_other/OPEN/Result_U/Metro_Wave5_Layer8_Cloud18_Edge6/Results_epoch_1000.mat</code>', '历史批', '5×8×1000', 'USNET 取 USNET9 归档（<code>TopoOption=USNET</code>）；动态在 <code>client_num_HFLSnF{i,j}{1}</code> / <code>DynEdgeSet{i,j}{1}</code>；固定在 <code>…_fix</code> 与槽 {1,3}；无独立计时'],
]
source_table = table_html(['方案', '来源归档（相对 对照/ 或工程根）', '批次', '规模', '说明'], src_rows, [False, False, False, False, False])

topo_rows = [
    ['Metro', '38', '37', '18', '7, 8, 9, 12, 20, 27', '6'],
    ['OPEN', '19', '18', '18', '2, 10, 13, 16', '4'],
    ['USNET', '24', '23', '9', '2, 14, 15, 16', '4'],
    ['Germany50', '50', '49', '26', '5, 9, 12, 15, 17, 22, 23, 32, 33, 36, 45, 50', '12'],
    ['TA2', '65', '64', '30', '2, 6, 7, 13, 16, 20, 21, 25, 27, 31, 32, 38, 39, 42, 46, 47, 50, 53, 55, 59', '20'],
]
topo_table = table_html(['拓扑', '节点数', '客户端数', '云节点', '固定边缘节点', '固定边缘数'], topo_rows, [False, True, True, True, False, True])

# ---------- HTML ----------
html = f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四种调度方案对比｜两阶段最大流与 MCMF 的固定/动态选边</title><style>{css}</style>
<body><header class="page-header"><h1>HFLSnF　/　四方案调度对比</h1><div class="page-meta">2StageMF · MCMF　｜　固定 / 动态　｜　8 层 · 5 波长 · 模型时长 200</div></header>
<main class="container"><section id="s0"><h1>两阶段最大流与 MCMF：固定边缘与动态选边的交付/时延权衡</h1><nav><a href="#s0">概览</a><a href="#s1">整体结果</a><a href="#s2">交付表现</a><a href="#s3">传输时间</a><a href="#s4">配对收益</a><a href="#s5">机制对比</a><a href="#s6">数据来源</a></nav><div class="metric-grid"><div class="metric"><div class="metric-label">实验范围</div><div class="metric-value">5 种拓扑</div><div class="legend-note">8 档利用率 × 每档 1,000 轮</div></div><div class="metric"><div class="metric-label">最高平均交付人数</div><div class="metric-value">35.27 人</div><div class="legend-note">两阶段最大流 · 动态搜索</div></div><div class="metric"><div class="metric-label">最短平均模拟传输时间</div><div class="metric-value">143.21</div><div class="legend-note">MCMF · 固定边缘</div></div><div class="metric"><div class="metric-label">最低零交付率</div><div class="metric-value">0.85%</div><div class="legend-note">MCMF · 动态选边</div></div></div></section>
<p><strong>动态两阶段的平均交付人数最高（35.265），但动态 MCMF 只少 0.147 人（35.118），平均模拟传输时间少 23.49 个单位（143.63 对 167.12）；固定 MCMF 的平均模拟传输时间最短（143.21），固定两阶段求解最快（99.45 ms）。</strong> 在 U=0.8，五拓扑平均交付人数分别为固定两阶段 17.53、动态两阶段 23.26、固定 MCMF 21.06、动态 MCMF 22.77。动态两阶段比动态 MCMF 多 0.50 人，但平均传输时间只多 0.17；低中负载下动态两阶段的时间代价要大得多（U=0.2 时多 37.76）。</p>
<p>上述四者是分档均值对照。<strong>固定两阶段、固定 MCMF 与动态 MCMF 使用同一批服务器快照，可以逐轮配对；动态两阶段只能和历史批次中的固定两阶段逐轮配对。</strong> 动态两阶段与动态 MCMF 分属两个批次，只能做分档均值对照，不能把全部差异归因于算法。下文分别列出同批配对与跨批次对照，避免把网络样本差异算成算法收益。</p>

<h2 id="s1">1. 整体结果</h2>
<p>采用允许存储转发的 HFLSnF。五种拓扑、八档利用率，每档 1,000 轮。每种方案按 40,000 轮等权平均。交付人数指最终到云的客户端数；全员率指全部非云节点均交付的轮次占比；零交付率指未交付任何客户端的轮次占比；有效组数指至少交付一个客户端的边缘组数。</p>
{overall_table}
<p>模拟传输时间按原始最晚到云层计算，公式为 <code>100 + 16 × 最晚到云层</code>，不含聚合或实际求解时间；零交付沿用原定义记为 100。实际求解耗时仅统计服务器求解器调用，不含快照生成、校验和写盘。固定 MCMF 的 502.29 ms 来自独立计时归档；动态 MCMF 的 530.75 ms 为同批动态运行的总耗时（含固定 A5 保底），其同批 A5 基线为 492.46 ms，额外 38.30 ms（+7.78%）。两个固定 MCMF 计时相差约 10 ms，来自两次独立运行与并行环境差异，不应解读为算法差异。动态两阶段的历史脚本同时运行多种方法，无法用整段运行时间估计单独耗时。</p>

<h2 id="s2">2. 客户端交付与全员率</h2><p>选择拓扑可同步更新四张曲线图和逐档表。移动指针、轻触图表或使用方向键，可查看同一利用率下的读数。后续分析采用五拓扑统计。</p>
<div class="choices" id="filters"></div><div class="legend" id="legend"></div>
<div class="row" id="charts"></div><h3 id="caption"></h3><div class="card scroll" id="values"></div>
<p class="legend-note">表格以绿色标出各档最高交付人数和最短模拟传输时间。动态两阶段来自历史批次；动态 MCMF 来自当前服务器同批快照。跨批次只做均值对照，未逐轮配对。</p>
<details><summary>展开五拓扑原图 · 平均成功交付人数</summary><p>{img_tag('平均成功交付人数.png', '平均成功交付人数')}</p></details>
<details><summary>展开五拓扑原图 · 全员交付率</summary><p>{img_tag('全员交付率.png', '全员交付率')}</p></details>
<h3>U=0.8 的分拓扑结果</h3>
<p>前四列为平均交付人数，后三列为差值（正表示目标方法交付更多）。动态两阶段较历史固定两阶段、动态 MCMF 较固定 MCMF 是各自同批增员；最后一列动态 MCMF − 动态两阶段是跨批次均值差，不能逐轮配对。</p>
{u08_table}
<p>U=0.8 时，动态两阶段在 USNET、Germany50、TA2 三个拓扑上平均人数最高，动态 MCMF 在 Metro、OPEN 上反超；动态两阶段的优势主要集中在 Germany50（+2.505）和 TA2（+0.615），动态 MCMF 在 Metro 领先 0.876、OPEN 领先 0.028。五拓扑平均动态两阶段仍高 0.498，但两者传输时间几乎相同（171.42 对 171.25），与低中负载下动态两阶段大幅落后的情况不同。</p>
<p>全员率与零交付率回答不同问题。U=0.8 时全员率分别为固定两阶段 9.76%、动态两阶段 18.52%、固定 MCMF 12.68%、动态 MCMF 16.56%；零交付率分别为 9.58%、8.62%、8.92%、4.02%。<strong>动态两阶段更常实现全员，动态 MCMF 更少出现零交付</strong>：动态 MCMF 把“一个都送不到”的轮次压到最低，而动态两阶段把“全部送到”的轮次推得最高。两种尾部指标不能互相替代。</p>
<h3>各拓扑全量平均交付人数</h3>
{topo_served_table}
<p>全量平均下，动态 MCMF 在 Metro 与 USNET 上略高于动态两阶段，在 OPEN 上几乎持平（−0.004），在 Germany50 与 TA2 上分别低 0.680 与 0.130。动态两阶段的优势并非所有拓扑普遍存在，而是集中在大型拓扑的高负载档位。</p>
<h3>各利用率全员率与零交付率</h3>
{fullzero_table}
<details><summary>展开五拓扑原图 · 平均模拟传输时间</summary><p>{img_tag('平均模拟传输时间.png', '平均模拟传输时间')}</p></details>

<h2 id="s3">3. 多交付的代价有多大</h2>
{transport_table}
<p>40 个拓扑与利用率组合中，动态两阶段的平均模拟传输时间均高于固定 MCMF；两者时间差随负载变化，U=0.2、0.5、0.8 时分别为 37.75、25.86、2.98。动态两阶段与动态 MCMF 的时间差在 U=0.2、0.5、0.8 时分别为 37.76、25.89、0.17：低中负载下动态两阶段明显更晚，高负载下两者都受拥塞限制，差距缩小。动态 MCMF 与固定 MCMF 的差异很小：全量平均 +0.418；U≤0.6 时各档动态 MCMF 略早 0.003–0.022，U=0.7、0.8 分别晚 0.579、2.816。</p>
<p><strong>动态两阶段即使交付完全相同的客户端，也有明显时间代价；动态 MCMF 没有。</strong> 历史批次双方均全员的 29,701 轮中，动态两阶段比历史固定两阶段平均多用 25.83 个模拟时间单位（约 1.61 层）；同人数且非空的 30,874 轮中平均多用 25.01。服务器批次双方均全员的 29,684 轮中，固定 MCMF 比固定两阶段平均少用 5.24 个单位；动态 MCMF 与固定 MCMF 在双方全员的 30,324 轮中时间差为 0（同人数快照完全不变）。动态 MCMF 只在 5,493 个增员快照上改变方案，这些快照平均多交付 2.766 人、平均多用 3.041 个时间单位（约 0.19 层）。</p>
<p>一种可能解释来自动态两阶段局部搜索的关闭步骤：增加或替换边缘要求人数严格增加，关闭边缘只要求人数不下降，允许保留交付更晚的方案。动态两阶段平均只选择 2.07 个边缘（U=0.1 时仅 1.03 个有效组；U=0.8 为 3.86），而固定两阶段平均 8.31 个有效组；约 0.84% 的轮次选点数超过固定配置。少数组集中收集可能使最后一批客户端更晚完成，需额外消融才能确定因果。动态 MCMF 平均新增 0.182 个边缘、删除 0.045 个，有效组数约 8.00；它保留固定 A5 的费用/层目标，且只接受严格增员，因此同人数时不会变慢。</p>

<h2 id="s4">4. 各自和同批基线相比</h2>
<details><summary>展开同批配对原图</summary><p>{img_tag('同批配对收益.png', '同批配对收益')}</p></details>
<p>增员为目标方法减同批固定基线，节时为同批固定基线减目标方法；两项均为正值表示更好。最后两列是目标方法减同批基线的时间差，正值表示目标方法更晚。</p>
{paired_table}
<p>配对均值的标准误：历史动态两阶段 +1.526 ± 0.020 人、固定 MCMF +0.963 ± 0.015 人、动态 MCMF 对固定 MCMF +0.380 ± 0.006 人、动态 MCMF 对固定两阶段 +1.343 ± 0.018 人；差异均远大于抽样波动。但动态两阶段与动态 MCMF 不能逐轮配对，本报告未对两者做显著性检验。</p>
<p><strong>动态 MCMF 的增量空间。</strong> 固定 MCMF 未全员快照 9,676 个（24.19%）；其中 2,065 个（5.16%）预检即判定 <code>UpperAll</code> 不大于当前人数而保留保底，实际进入搜索 7,611 个（19.03%），增员成功 5,493 个（13.73%）。放宽上界 <code>UpperAll</code> 均值 35.9901，固定 A5 的 <code>UpperFixed</code> 均值 35.2745，固定 MCMF 34.7386；动态 MCMF 拿回放松增量的 53.1%（0.3798/0.7156）、总缺口的 30.4%（0.3798/1.2515），87.49% 快照达到 <code>UpperAll</code>。U=0.8 时增员率 56.42%、认证率 44.86%。</p>
<p><strong>建议按研究目标选方案。</strong> 若重点是最大化交付人数且能接受低中负载的传输时延，动态两阶段值得保留，尤其是 U≥0.6 的 Germany50 和 TA2；若重点是交付人数与时延平衡、且希望控制零交付尾部，动态 MCMF 更稳妥：平均只少 0.147 人，传输时间少 23.49，零交付率最低（0.85% 对 1.68%），并在 Metro、OPEN 的高负载反超动态两阶段；代价是平均求解 530.75 ms。若计算预算是首要约束，固定两阶段最快（99.45 ms），但交付最低且时延不是最短；固定 MCMF 在 502 ms 下提供更短时延和 +0.963 人，是固定边缘方案内部更均衡的默认。动态两阶段的 +1.526 与动态 MCMF 的 +0.380 基线不同、搜索空间不同、批次不同，不能相加，也不能把动态 MCMF 的增益直接套到动态两阶段的结果上。</p>
<p>下一步最有价值的验证：让历史动态两阶段读取服务器保存的相同容量，并记录候选评估和最终求解的完整耗时；在同一环境下对照“人数相同时优先更早到云”的关闭条件；再对动态 MCMF 放宽候选/新增上限，观察能否在保持低时延的同时追平动态两阶段在 Germany50、TA2 上的人数优势。</p>

<h2 id="s5">5. 机制对比：为什么人数与时延排序不同</h2>
{mechanism_table}
<ul>
<li><strong>动态两阶段</strong>直接最大化“选边 + 两阶段最大流”的交付人数：候选为到云 1–4 跳的节点，初始选 2 跳节点，再做 Open / Swap / Close 局部搜索。Open、Swap 要求人数严格增加，Close 允许人数不下降；没有时延/费用目标，因此可以在人数不变时保留更晚的方案，并把边缘数压到平均 2.07 个。</li>
<li><strong>固定 MCMF</strong>在固定 A5 上使用回云预约、束搜索、提前到云和接入最小费用流，显式考虑最晚层/费用；因此比固定两阶段在相同全员轮次平均少 5.24 个时间单位，代价是求解耗时约 5 倍（502.29 ms 对 99.45 ms）。</li>
<li><strong>动态 MCMF</strong>以固定 A5 为保底，只在固定 A5 未全员时尝试局部增员；候选为 1–4 跳∪固定，最多新增 2 个节点，经预检上界、最小割筛选、局部束搜索、重放和截止层精修。默认配置下只接受严格增员，人数相同不替换（代码中的同人数并列优化在 MaxFinalists=1 时不触发）；因此继承了固定 A5 的低时延，且同人数快照时间差为 0。平均新增 0.182 个节点、删除 0.045 个，有效组数约 8.00。</li>
<li><strong>排序差异不是矛盾。</strong> 动态两阶段以更自由的边缘集搜索换取平均人数最高，但低中负载下约 2 个集中收集组会带来 20–38 个时间单位的时延代价；动态 MCMF 在更强的固定 A5 上只做局部增员，平均人数略低但时延更低、零交付率更低。高负载下两者都受拥塞限制，时延差缩小，动态两阶段的平均人数优势才更明显（U=0.8 为 +0.498，主要在 Germany50/TA2）。</li>
</ul>

<h2 id="s6">6. 数据来源和核查</h2>
{source_table}
<p>五种拓扑的固定边缘节点与云节点如下；两批实验使用相同的节点数、云节点、固定边缘集合、U 档位、5 波长、8 层、模型时长 200、平均时间间隔 100，种子为 20260711 加轮号减一（服务器批次的种子矩阵逐项一致）。</p>
{topo_table}
<ul>
<li><strong>两批差异。</strong> 历史批直接生成 8 层；服务器批先生成 10 层再截取前 8 层。历史归档缺少可用于三方/四方配对的完整快照标识，因此动态两阶段只能与历史固定两阶段逐轮配对，不能与服务器批的固定 MCMF 或动态 MCMF 逐轮配对；本报告中的跨批次比较只按拓扑和 U 做均值对照。</li>
<li><strong>数据核验。</strong> 从 20 份归档重建逐轮表；固定两阶段、固定 MCMF、动态 MCMF 的种子矩阵一致；动态 MCMF 的同批固定 A5 与计时归档固定 MCMF 在人数、组数、最晚层、传输时间上逐项一致；历史归档的固定槽 {1,3} 与保存的 <code>_fix</code> 指标一致，动态槽 {1,1} 与 <code>DynEdgeSet</code> 对应；与既有 <code>对比1/三方案分档统计.csv</code> 的分档均值逐项一致（差异 &lt; 1e-12；计时差 &lt; 1e-6 ms）。</li>
<li><strong>上界与证书。</strong> <code>UpperAll</code> 是放宽的候选全池上界（允许不现实的资源复用），不是可达下界；<code>Certified</code> 只表示达到该上界，不代表全局最优。动态 MCMF 的 <code>UpperFixed</code> 为固定 A5 的上界；两者均不用于直接断言算法最优性。</li>
<li><strong>计时口径。</strong> 固定两阶段 99.45 ms、固定 MCMF 502.29 ms、动态 MCMF 530.75 ms（同批 A5 492.46 ms + 额外 38.30 ms）均只统计服务器求解器调用；两次 MCMF 固定计时来自不同运行，不能互作算法差异。动态两阶段没有独立计时，不能比较其计算成本。模拟传输时间不含聚合时间（固定/动态 MCMF 另记录 <code>TotalTime</code>，本报告为与两阶段口径一致只比较模拟传输时间）。</li>
</ul>

<h2 id="s7">7. 离线数据下载</h2>
<p>页面已内嵌全部曲线、原图与汇总表。下载 CSV 可复核分档均值、同批配对差值和汇总统计；逐轮明细较大，单独存放。</p>
<div class="links">
{csv_link(ROOT / '四方案分档统计.csv', '四方案分档统计.csv')}
{csv_link(ROOT / '四方案配对统计.csv', '四方案配对统计.csv')}
{csv_link(ROOT / '四方案分利用率汇总.csv', '四方案分利用率汇总.csv')}
{csv_link(ROOT / '四方案分拓扑汇总.csv', '四方案分拓扑汇总.csv')}
{csv_link(ROOT / '四方案总体汇总.csv', '四方案总体汇总.csv')}
<a download="per_snapshot.csv" href="data/per_snapshot.csv">四方案逐轮数据（40,000 行）</a>
</div>
<p class="legend-note">复现脚本：<code>scripts/extract_all.m</code> → <code>data/per_snapshot.csv</code>；<code>scripts/analyze.py</code> → <code>data/scheme_cells.csv</code>、<code>data/paired_cells.csv</code>、<code>data/summary.json</code>；<code>scripts/figures.py</code> → <code>figures/*.png</code>；<code>scripts/build_report.py</code> → 本页。所有算法 <code>.m</code> 文件未修改。</p>
</main>
<script>
const raw={raw_json};
const keys=['固定','动态','MCMF','动态MCMF'];
const labels=['两阶段最大流 · 固定边缘','两阶段最大流 · 动态搜索','MCMF · 固定边缘','MCMF · 动态选边'];
const short=['固定两阶段','动态两阶段','固定 MCMF','动态 MCMF'];
const metrics=['人数','传输时间','全员率%','有效组数'];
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
 return metrics.map(m=>keys.map(k=>group.reduce((s,r)=>s+Number(r[k+m]),0)/group.length))}});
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
 for(let j=0;j<=4;j++){{
 const v=lo+(hi-lo)*j/4;
 s+='<path d="M48 '+y(v)+'H440" stroke="var(--line)"/><text x="41" text-anchor="end" y="'+(y(v)+4)+'">'+(+v.toFixed(2))+'</text>'}}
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

out = ROOT / '四种调度方案对比报告.html'
out.write_text(html, encoding='utf-8')
print('written', out, 'chars', len(html), 'bytes', out.stat().st_size)
