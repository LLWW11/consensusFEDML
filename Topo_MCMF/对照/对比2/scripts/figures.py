# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比2')
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

cells = pd.read_csv(DATA / 'scheme_cells.csv')
snap = pd.read_csv(DATA / 'per_snapshot.csv')
topos = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']

STYLE = {
    'Fixed2': dict(label='两阶段最大流 · 固定边缘', color='#526586', ls='--', marker='s'),
    'HistDyn': dict(label='两阶段最大流 · 动态搜索', color='#c25410', ls='-', marker='^'),
    'MCMFFixed': dict(label='MCMF · 固定边缘', color='#007973', ls='-', marker='o'),
    'MCMFDyn': dict(label='MCMF · 动态选边', color='#8a4f9e', ls='-', marker='D'),
}
SCHEMES = ['Fixed2', 'HistDyn', 'MCMFFixed', 'MCMFDyn']
PANELS = ['五拓扑等权平均'] + topos


def panel_data(s, field, panel):
    col = f'{s}_{field}'
    if panel == '五拓扑等权平均':
        g = cells.groupby('U')[col].mean()
    else:
        g = cells[cells.Topology == panel].set_index('U')[col]
    return g.reindex([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y', color='#dce2e9', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=9, length=0, colors='#444b55')
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xticklabels(['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8'])


def multi_panel(field, title, ylabel, fname, subtitle, footnote, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=160)
    axes = axes.ravel()
    for ax, panel in zip(axes, PANELS):
        for s in SCHEMES:
            st = STYLE[s]
            y = panel_data(s, field, panel).values
            if field in ('Full', 'Zero'):
                y = y * 100
            ax.plot([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], y,
                    color=st['color'], linestyle=st['ls'], linewidth=2.0,
                    marker=st['marker'], markersize=5.2, markerfacecolor='white',
                    markeredgecolor=st['color'], markeredgewidth=1.4, label=st['label'],
                    clip_on=False)
        style_ax(ax)
        ax.set_title(panel, loc='left', fontsize=11, fontweight='bold', color='#1f2933', pad=7)
        if ylim:
            ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
        ax.tick_params(axis='y', labelsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.905),
               ncol=4, frameon=False, fontsize=10, handlelength=2.6, columnspacing=1.8)
    fig.suptitle(title, x=0.07, y=0.985, ha='left', fontsize=20, fontweight='bold', color='#1f2933')
    fig.text(0.07, 0.935, subtitle, ha='left', fontsize=10, color='#5d5d5d')
    fig.text(0.07, 0.015, footnote, ha='left', fontsize=9.5, color='#5d5d5d')
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.10, wspace=0.25, hspace=0.36)
    fig.savefig(FIG / fname, bbox_inches='tight', facecolor='white')
    plt.close(fig)


multi_panel('Served', '平均成功交付人数', '人', '平均成功交付人数.png',
            '横轴为网络利用率 U。单位为人，越高越好。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。固定两阶段、固定 MCMF 与动态 MCMF 使用同一批服务器快照；动态两阶段来自历史批次，仅作分档均值比较。')
multi_panel('Full', '全员交付率', '%', '全员交付率.png',
            '非云客户端全部交付的轮次占比。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。全员率与平均人数回答不同问题；动态两阶段来自历史批次，仅作分档均值比较。')
multi_panel('Transport', '平均模拟传输时间', '模拟时间', '平均模拟传输时间.png',
            '按 100 + 16 × 最晚到云层计算，越低越好。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。固定两阶段、固定 MCMF 与动态 MCMF 使用同一批服务器快照；动态两阶段来自历史批次，仅作分档均值比较。')

# paired gains figure
pairs = [
    ('Fixed2', 'MCMFFixed', '固定 MCMF − 固定两阶段', '#007973', 'o', '-'),
    ('MCMFFixed', 'MCMFDyn', '动态 MCMF − 固定 MCMF', '#8a4f9e', 'D', '-'),
    ('Fixed2', 'MCMFDyn', '动态 MCMF − 固定两阶段', '#2f8f8a', 's', '--'),
    ('HistFixed', 'HistDyn', '动态两阶段 − 历史固定两阶段', '#c25410', '^', '-'),
]
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=160)
for ax, kind in zip(axes, ['served', 'time']):
    for base, target, label, color, marker, ls in pairs:
        vals = []
        for u in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            g = snap[np.isclose(snap.U, u)]
            if kind == 'served':
                v = (g[f'{target}_Served'] - g[f'{base}_Served']).mean()
            else:
                v = -(g[f'{target}_Transport'] - g[f'{base}_Transport']).mean()
            vals.append(v)
        ax.plot([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], vals,
                color=color, linestyle=ls, linewidth=2.0, marker=marker, markersize=5.5,
                markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.4, label=label)
    ax.axhline(0, color='#8a949e', linewidth=1.0)
    style_ax(ax)
    ax.set_title('平均多交付人数' if kind == 'served' else '平均节省的模拟传输时间',
                 loc='left', fontsize=13, fontweight='bold', color='#1f2933', pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis='y', labelsize=9)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.89), ncol=4,
           frameon=False, fontsize=9, handlelength=2.2, columnspacing=1.2)
fig.suptitle('以各自同批固定两阶段为基线', x=0.07, y=1.0, ha='left', fontsize=20, fontweight='bold', color='#1f2933')
fig.text(0.07, 0.93, '五拓扑等权平均，横轴为网络利用率 U。两项指标均为正值更优。',
         ha='left', fontsize=10, color='#5d5d5d')
fig.text(0.07, 0.015, '动态两阶段对照历史批次的固定两阶段；其余三条对照服务器同批固定基线。跨批次差异仍受批次影响。',
         ha='left', fontsize=9.5, color='#5d5d5d')
fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.13, wspace=0.24)
fig.savefig(FIG / '同批配对收益.png', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('figures written to', FIG)
