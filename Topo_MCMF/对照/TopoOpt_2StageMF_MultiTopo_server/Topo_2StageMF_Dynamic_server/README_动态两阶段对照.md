# 五拓扑动态两阶段最大流补跑

## 服务器运行

解压同步包，进入含 `test_U_dynamic.m` 的目录，从新的 MATLAB 会话执行

```matlab
test_U_dynamic
```

需要 MATLAB 和 Parallel Computing Toolbox。沿用服务器并行池。五拓扑顺序为 Metro、OPEN、USNET、Germany50、TA2。每拓扑 U 从 0.1 到 0.8，每档 1000 轮。只运行允许存储转发的八层 HFLSnF。无需重跑原四臂或添加其他项目路径。

如果服务器有独立的多个作业，可以按拓扑分开提交，例如

```matlab
test_U_dynamic('TA2')
```

同一拓扑同一输出目录同时只提交一个作业。可用第四个参数限制并行度，例如 `test_U_dynamic('Metro',1000,'Results/RunB',16)`。第四个参数为 0 时串行。

## 对齐和搜索

- 保留随包的 `Results/Topo_L8_Dura200_U/Topo_*/` 下五份千轮固定 MAT。按 `link_indices` 还原 `link_capacity`，使用原始第 1 至 8 个时间片。种子 20260711 至 20261710，波长 5，模型传输时长 200。程序不重新抽样。
- 在固定集合上调用原服务器版 HFL_SnF_v5，逐组名单、人数、组数和最晚时间片必须与固定归档相同。有不一致时停止并指出拓扑、负载和轮次。可优先核对 MATLAB 版本和同名函数。
- 候选为距云 1 至 4 跳及预设固定边缘的并集。初始集合由原归档给出，与 MCMF V2 对齐。沿用 Topo_opt 的 LocalSearch_EdgeSet_v6 在 clientonly 下的动作顺序，删除空组，按编号依次尝试 Open、Swap、Close。每次只接受交付人数严格上升的动作，替换每个候选时遇到首个增员即接受。
- 全员即停止试探，整轮无增员时跳过确定性重复扫描，跳过不会增员的空集合。省去原代码的诊断求流与打印。最终仍按编号排序后重算，独立记录搜索分数与最终人数，不以固定解回退遮盖差异。动态耗时对应这个实现，不代表历史程序原封不动的运行时间。
- 本地小样本可运行 `verify_dynamic_replay`，每档前三轮，输出到 `Results/Smoke_120`。该测试会再次读取检查点验证恢复，不纳入正式结果。

## 恢复和回传

每 100 轮保存一个独立检查点。中断后仍执行原命令，按源码、MATLAB 版本、参数、种子、链路、时间轴与容量校验后恢复。不要改动输入归档。改变代码或版本后请另选输出目录。高负载下会枚举大量候选组合，首个检查点可能需要较长时间。

只需回传 `Results/Dynamic_2StageMF/Topo_拓扑名/` 下的最终 MAT 和 CSV，每拓扑各一份。检查点留在服务器。同步包中原有固定结果位于另一目录，勿与本批结果混用。

## 结果字段

MAT 中按轮次为行，利用率为列。配对时用 settings.Topology、total_util、topology_seed_matrix 定位，同时可核对 time_axis、link_indices 和 link_capacity。

- fixed 和 dynamic 各保存 Relays、Map、Counts、Served、Groups、MaxLayer、TransportTime、AggregationTime、TotalTime 和 Seconds。Map 的各组与对应 Relays 顺序一致。fixed 保留初始空组。
- 传输时间等于 100 加 16 倍最晚到云片，零交付时记 100。聚合时间等于最大组人数与有效组数之和的两倍。两项相加为模拟总时间，均不参与选边评分。
- fixed.Seconds 是本次初始化求流及整理结果的秒数。dynamic.Seconds 从候选生成计至最终求流结束，已含 fixed.Seconds。还原容量、校验与文件读写都在计时外。跨批比较 MCMF 实际耗时仍受机器负载和运行环境影响。
- stats 每个元素保存 Candidates、Rounds、Attempts、Accepted 和 SearchServed。动作统计依次对应 Open、Swap、Close。SearchServed 是末次接受分数，对照以 dynamic.Served 为准。
- CSV 每档一行。FullRate 为动态全员交付比例，FixedMs 与 DynamicMs 为平均毫秒数。LossRounds 统计最终人数低于固定初解的轮次，ReplayChanged 统计排序重算人数与搜索分数不一致的轮次。
