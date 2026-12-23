# 动态边缘 MILP 独立运行说明

当前目录的 budget.txt 为唯一预算配置。OPT-2 为 2，OPT-All 为 Inf。两者按固定集合外实际启用的新增物理节点计数。每节点每轮最多聚合一次，替换计入新增，空组不计入。不能以目录改名代替切换预算。

## 运行

在新的 MATLAB 会话中进入本目录，执行以下命令即可单独运行本预算。

```matlab
test_U;
```

两套一起跑时，改在上级目录执行 `run_both;`。已包含五种拓扑全部输入。不要执行 genpath 将同名函数同时加入搜索路径。使用 MATLAB 自带 intlinprog，主进程与工作进程分别自检。临时处理 Gurobi 同名示例遮蔽，不调用 savepath。若已有的进程池不是 40 个进程，使用新的 MATLAB 会话。

可选测试：

```matlab
test_dynamic_milp
test_U('Metro',2,tempname,0);
```

默认设置为 Metro、OPEN、USNET、Germany50、TA2，U 从 0.1 到 0.8，每档 1,000 轮，40 个进程。仅测试时使用较小轮数和进程数。每档一次 parfor，单轮分派，主进程每收到 50 条结果或有新结果且超过 30 秒时保存；剩余 1 到 5 轮也会保存并打印种子。中断后同命令续跑。不要并发写同一预算的同一拓扑。

## 精确性和统计

对目标 9P−D 先求接入流放宽上界。若全员有可能达界，先在固定集合内限时 0.5 秒试算。再尝试动态集合达界、完整模型、加入可达不等式的模型，每次限时 5 秒。最后完整求解初始限时 60 秒，未通过时续跑自动加倍。设置相对和绝对间隙容差为零。主求解接受时须通过退出状态、间隙、整数流、预算与已知可行分数检查；历史方案仅用于事后核对。只有人数和完成片都达界才标记 AtBound。相同目标的启用节点可能不同，新增节点数没有作为第三级目标优化。

- 输出保存在 `Results/epoch1000`，每拓扑保存 checkpoints、snapshots.mat、snapshots.csv、failures.csv 和 needs_audit.csv。请回传整个目录。
- WallSec 延续 solver_call_wall_seconds。容量与参数准备后开始，包含建模、最大流界、短试、求解、重试、内部校验和解码。建池、路径调整、初始化自检、排队、结果回传、写盘、模拟时间计算和事后复核均排除。IntlinprogSec 与 VerifySec 已包含于 WallSec。跨次续跑累加此前已保存调用的耗时；中途未返回的调用无法计入。
- summary 表共 54 行。WallMeanSec、WallMedianSec、WallP95Sec、WallP99Sec 是单轮墙钟秒数统计。缺失轮次时整组均值留空。AttemptMeanSec 另列已记录的尝试用时。兼容固定版同名计时矩阵，新增 solver_seconds_dynamic。计时矩阵按轮次 × 利用率排列。
- Certified 与 Complete 指 MATLAB 内部检查，Formal 仅当默认规模且直接达界已全部证明时为真。需要额外证明的条目列在 needs_audit.csv。DynamicTwo 的人数差距、同人数延迟和最优率仅对符合本预算的记录计算，分母参见 DynamicTwoEligibleN。动态两阶段的原始平均人数和时间包含全部配对快照。
- 每行 Edges、Ready、Counts 顺序对应，Added 列只列新增节点。MAT 中还保存稀疏解及每片到云股数，可使用 `verify_dynamic_milp(fullfile('Results','epoch1000','Metro'))` 回放。
- 服务器只需运行 MATLAB。回传后如需单独独立核查本预算，可在此目录执行 `python audit_dynamic.py`，需要 NumPy、SciPy 和 pandas。若有 pending，增大 `--seconds` 继续。独立核查输出至 `Results/epoch1000/audit`。已证明轮次可复用。补齐或纠正的解另存为 npz，不修改原始 MATLAB 归档。
