# 多跳协作推理 · 实验包

两份配套文档：
- 可行性分析与路线选择：[多跳协作推理_可行性分析与路线选择.md](多跳协作推理_可行性分析与路线选择.md)
- 本阶段实验设计：[双端路径发现与限时协作实验设计.md](双端路径发现与限时协作实验设计.md)

## 这套实验在做什么

固定一份图快照，云端发起一次**双端两跳查询**：给定 A 与 X，求全部 (r1, B, r2) 使得
`(A, r1, B)` 与 `(B, r2, X)` 都在训练图里。每条训练边恰有一个客户端持有，
因此一条完整见证的两条边**通常分属不同客户端、不同边缘组**，
必须两侧证据在同一个物理汇合点按时相遇才能交付。

要回答的问题：在链路间歇可用、通信资源有限的情况下，
**怎样安排两侧取证、跨组汇合与回云，让更多完整路径在截止前交付？**

## 环境

`D:\Anaconda3\envs\lwpy37\python.exe`（Python 3.7.16 / numpy 1.21 / scipy 1.7.3 / torch 1.13.1+cu117）。
全部实验**只读**已训练检查点、已生成分区与调度记录，**不训练任何模型**。
绘图需要 matplotlib（已装 3.5.3，使用 Microsoft YaHei 渲染中文）。

## 目录

| 目录 | 内容 |
| --- | --- |
| `mhcr/` | 实验内核：图快照、查询枚举、离散事件引擎、协议、执行计划、指标 |
| `mhcr/event/` | 时隙多层图回放：链路快照、批次/消息、逐链路账本、事件引擎 |
| `matlab/` | `export_linksnapshot.m`：从 MATLAB 导出链路容量快照为 JSON |
| `scripts/` | 编号脚本，01–09 是早期可行性探针，10–18 是本阶段实验 |
| `data/queries/` | 查询表（含全部见证）、客户端边缓存、摘要 |
| `data/snapshots/` | Metro 链路快照（3 档 util × 20 epoch = 60 份 + manifest） |
| `results/p1..p5/` | 各阶段原始 stdout 与 JSON 汇总 |
| `figures/` | 三张主图 + 失败分解表 |
| `notes/` | 基线锚定、实验口径（写论文前必读） |

## 复现顺序

```bash
cd 多跳协作推理

# P1 重建查询集（约 25 s，产出 data/queries/）
D:/Anaconda3/envs/lwpy37/python.exe scripts/10_build_queries.py

# P0/P3 手算小图回归（10 条断言，必须全 PASS）
D:/Anaconda3/envs/lwpy37/python.exe scripts/11_e0_handtrace.py

# P4 全员可达一致性（三计划都必须 100% 完整交付）
D:/Anaconda3/envs/lwpy37/python.exe scripts/12_e1_all_active.py

# P5 实验矩阵
D:/Anaconda3/envs/lwpy37/python.exe scripts/13_e2_round_masks.py     # 逐轮回放
D:/Anaconda3/envs/lwpy37/python.exe scripts/14_e3_plan_matrix.py      # 五计划对比
D:/Anaconda3/envs/lwpy37/python.exe scripts/15_e4_snf_joinpoint.py    # SnF × 汇合点
D:/Anaconda3/envs/lwpy37/python.exe scripts/16_e5_stress.py           # 敏感性
D:/Anaconda3/envs/lwpy37/python.exe scripts/17_e6_cross_dataset.py    # WN18RR

# P6 出图
D:/Anaconda3/envs/lwpy37/python.exe scripts/18_figures.py
```

链路快照由 MATLAB 侧生成（需要 `Topo_opt/` 在路径上）：

```matlab
addpath('D:/1/1myworkcode/Topo_opt');
addpath('D:/1/1myworkcode/多跳协作推理/matlab');
export_linksnapshot('D:/1/1myworkcode/多跳协作推理/data/snapshots', ...
    'Metro', 38, 8, 5, 100, 200, [0.4 0.6 0.8], 1:20, 20260711, true, 0.1);
```

## 脚本 → 证据映射

| 脚本 | 回答什么问题 | 关键输出 |
| --- | --- | --- |
| `10_build_queries.py` | 形态二的查询集有多大？见证规模与依赖分层？ | 20272 查询 / 10512 可答（51.85%）/ 见证均值 3.12 / 跨组 5440 |
| `11_e0_handtrace.py` | 离散事件引擎的实现对不对？ | 10 条手算用例全 PASS（跨窗口、容量不足、截止、去重） |
| `12_e1_all_active.py` | 全员可达时协议是否无损？ | 三计划 complete=1.0000、recall=1.0000 |
| `13_e2_round_masks.py` | 真实参与掩码下各计划的交付率如何随截止变化？ | 见 `results/p5/13_e2_round_masks.json` |
| `14_e3_plan_matrix.py` | 五计划在 20 个快照上的配对对比 | 见 `results/p5/14_e3_plan_matrix.json` |
| `15_e4_snf_joinpoint.py` | SnF 与汇合点的两因子对照 | 见 `results/p5/15_e4_snf_joinpoint.json` |
| `16_e5_stress.py` | 容量/连接开销/并发三档敏感性 | 见 `results/p5/16_e5_stress.json` |
| `17_e6_cross_dataset.py` | 结论是否 FB15k-237 特有？ | WN18RR：可答仅 9.83%，出度 2.19 |
| `18_figures.py` | 出三张主图与失败分解表 | `figures/fig1..fig3.png`、`figures/table1_failure_breakdown.json` |

## 早期探针（01–09）

形态一与形态二的可行性探针，结论已写入主报告。**口径已被本阶段取代**：
查询池、路径语义、消息计数都换成了 `mhcr/` 里的定义，因此那份数字只能当历史参考。
`scripts/deprecated/` 保留含已知缺陷的中间版本，结论不采信：
- `probe10/11/12/13/15`：查询池取自训练集导致指标虚高
- `probe21/22/23`：分组合并无均衡约束，退化成"全放一组"
- `probe25`：路由用错索引（`route[b]` 而非边持有者），恢复率恒为 0
