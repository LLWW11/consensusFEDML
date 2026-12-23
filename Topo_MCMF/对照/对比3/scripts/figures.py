# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(r'D:\1\1myworkcode\Topo_MCMF\对照\对比3')
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

cells = pd.read_csv(DATA / '四方案分档统计.csv')
df = pd.read_csv(DATA / 'per_snapshot.csv')
topos = ['Metro', 'OPEN', 'USNET', 'Germany50', 'TA2']
U = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

# 四方案配色：蓝 / 青绿 / 琥珀 / 玫红，冷暖交替、色相间隔大，并辅以线型与标记区分。
STYLE = {
    'Fixed2': dict(label='两阶段最大流 · 固定边缘', color='#2563EB', ls='--', marker='s', lw=2.0, ms=5.2),
    'MCMFFixed': dict(label='MCMF · 固定边缘', color='#0D9488', ls='-.', marker='o', lw=2.0, ms=5.4),
    'MCMFDyn': dict(label='MCMF · 动态选边', color='#D97706', ls=':', marker='D', lw=2.1, ms=5.2),
    'Dyn2S': dict(label='两阶段最大流 · 动态搜索（服务器同批）', color='#E11D48', ls='-', marker='v', lw=2.7, ms=6.2),
}
SCHEMES = ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']
PANELS = ['五拓扑等权平均'] + topos


def panel_data(s, field, panel):
    col = f'{s}_{field}'
    if panel == '五拓扑等权平均':
        g = cells.groupby('U')[col].mean()
    else:
        g = cells[cells.Topology == panel].set_index('U')[col]
    return g.reindex(U)


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y', color='#dce2e9', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=9, length=0, colors='#444b55')
    ax.set_xticks(U)
    ax.set_xticklabels([f'{u:.1f}' for u in U])


def multi_panel(field, title, ylabel, fname, subtitle, footnote, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), dpi=160)
    axes = axes.ravel()
    for ax, panel in zip(axes, PANELS):
        for s in SCHEMES:
            st = STYLE[s]
            y = panel_data(s, field, panel).values
            if field in ('Full', 'Zero'):
                y = y * 100
            ax.plot(U, y, color=st['color'], linestyle=st['ls'], linewidth=st['lw'],
                    marker=st['marker'], markersize=st['ms'], markerfacecolor='white',
                    markeredgecolor=st['color'], markeredgewidth=1.5,
                    dash_capstyle='round' if st['ls'] == ':' else 'butt',
                    label=st['label'], clip_on=False)
        style_ax(ax)
        ax.set_title(panel, loc='left', fontsize=11, fontweight='bold', color='#1f2933', pad=7)
        if ylim:
            ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
        ax.tick_params(axis='y', labelsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.905),
               ncol=4, frameon=False, fontsize=9.5, handlelength=2.4, columnspacing=1.1)
    fig.suptitle(title, x=0.07, y=0.985, ha='left', fontsize=20, fontweight='bold', color='#1f2933')
    fig.text(0.07, 0.935, subtitle, ha='left', fontsize=10, color='#5d5d5d')
    fig.text(0.07, 0.015, footnote, ha='left', fontsize=9.5, color='#5d5d5d')
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.10, wspace=0.25, hspace=0.38)
    fig.savefig(FIG / fname, bbox_inches='tight', facecolor='white')
    plt.close(fig)


multi_panel('Served', '平均成功交付人数', '人', '平均成功交付人数_补跑.png',
            '横轴为网络利用率 U。单位为人，越高越好。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。玫红粗实线为服务器同批动态两阶段；蓝、青绿、琥珀三条为同批基线方案。')
multi_panel('Full', '全员交付率', '%', '全员交付率_补跑.png',
            '非云客户端全部交付的轮次占比。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。全员率与平均人数回答不同问题；四条曲线均来自同一批 40,000 个快照。')
multi_panel('Transport', '平均模拟传输时间', '模拟时间', '平均模拟传输时间_补跑.png',
            '按 100 + 16 × 最晚到云层计算，越低越好。各面板纵轴独立定标。',
            '每个拓扑每档 1,000 轮。新增动态两阶段保持固定 A5 的低层数，但同人数时仍略晚于动态 MCMF。')

# solver time figure (log scale)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=160)
time_schemes = ['Fixed2', 'MCMFFixed', 'MCMFDyn', 'Dyn2S']
time_cols = {'Fixed2': 'Fixed2_SolverMs', 'MCMFFixed': 'MCMFFixed_SolverMs',
             'MCMFDyn': 'MCMFDyn_SolverMs', 'Dyn2S': 'Dyn2S_Ms'}
for ax, panel in zip(axes, ['按利用率', '按拓扑']):
    for s in time_schemes:
        st = STYLE[s]
        if panel == '按利用率':
            y = df.groupby('U')[time_cols[s]].mean().reindex(U)
            x = U
            ax.set_xticks(U)
            ax.set_xticklabels([f'{u:.1f}' for u in U])
        else:
            y = df.groupby('Topology')[time_cols[s]].mean().reindex(topos)
            x = np.arange(len(topos))
            ax.set_xticks(x)
            ax.set_xticklabels(topos)
        ax.plot(x, y, color=st['color'], linestyle=st['ls'], linewidth=st['lw'],
                marker=st['marker'], markersize=st['ms'], markerfacecolor='white',
                markeredgecolor=st['color'], markeredgewidth=1.5,
                dash_capstyle='round' if st['ls'] == ':' else 'butt', label=st['label'])
    ax.set_yscale('log')
    ax.set_ylabel('平均求解耗时（ms，对数轴）')
    ax.set_title(panel, loc='left', fontsize=12, fontweight='bold', color='#1f2933', pad=7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y', color='#dce2e9', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=9, length=0, colors='#444b55')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.91), ncol=4,
           frameon=False, fontsize=9.5, handlelength=2.4, columnspacing=1.3)
fig.suptitle('求解耗时：动态两阶段显著慢于动态 MCMF 与固定方案', x=0.07, y=1.02,
             ha='left', fontsize=17, fontweight='bold', color='#1f2933')
fig.text(0.07, 0.925, '所有点为五拓扑或全档等权平均；纵轴为对数刻度，越高越慢。',
         ha='left', fontsize=10, color='#5d5d5d')
fig.text(0.07, 0.015, '固定两阶段/固定 MCMF/动态 MCMF 的平均耗时来自服务器归档；动态两阶段耗时含其固定 A5 求解。',
         ha='left', fontsize=9.5, color='#5d5d5d')
fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.14, wspace=0.22)
fig.savefig(FIG / '求解耗时_补跑.png', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('figures written to', FIG)
