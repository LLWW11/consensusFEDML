# 一次统一求解与耗散链路

## 固定 Metro 边缘的配对参考实验

在本目录运行 `run_metro_fixed_reference`。默认使用仓库根目录归档中的拓扑种子，复跑负载 0.4、0.6、0.8 各前十轮。原始基线直接调用 `Topo_opt/HFL_SnF_v5.m`，两种方法共用当轮容量张量，均跳过动态选边。结果保存到 `metro_fixed_util_capacity_aware.mat`，包含逐轮人数、容量张量、分组和实际使用的链路流量。实测参考使用 `run_metro_fixed_reference(1:20)`。

单次最小费用最大流的入口是 `solve_fixed_relay_mcmf`。它先用最短路和接入割容量上界为固定中继预留上云流量，再用一次最小费用最大流在剩余容量上分配客户端。允许客户端接入经云转发、同层先收后发、单人组和候选中继空闲。代表流首次到云即结束，每轮校验接入流和聚合代表流的合计容量。

单独运行 `run_metro_fixed_reference(1:20, [], [], 'archive-quota')` 可复算人数对齐参考，保存到 `metro_fixed_util_capacity_aware_quota.mat`。这个模式使用已知的归档人数作为上限。人数达不到上限时保留实际覆盖。运行 `test_fixed_relay_mcmf` 可验证同层收发、共享瓶颈和人数配额。

## 冻结旧调度后用一次普通最大流重放

`replay_fixed_relay_maxflow` 读取历史每组的上云路径和人数配额。它预扣代表流占用的物理容量，再把每个边缘在原收集层的出口容量设成对应人数。存在可行的历史客户端接入流时，最大流恰好等于配额之和。路径或容量变化时要重新校验，求解结果的 `ExactMatch` 标记表示是否达到配额。

`metro_fixed_util_legacy_plan_replay.mat` 保存三个负载各前十轮的路径、对照结果及容量张量。可复算其中一轮。

```matlab
a = load('metro_fixed_util_legacy_plan_replay.mat');
ev = replay_fixed_relay_maxflow(a.capacitySnapshots{1,1}.B, ...
    a.settings.ClientSet, a.settings.EdgeSet, a.settings.Cloud, a.referencePlans{1,1});
```

## 单图求解入口

本次是在原有程序上替换 HFL_SnF_v5 所代表的“两阶段整体”。HFL_SnF_v5 不再进行客户端到边缘、边缘到云的两次独立路由，也没有伪聚合重建重算循环。

## 两种模式

```matlab
% 单次普通最大流：忽略成本；校验不通过则 detail.Valid=false。
opts = struct('Method','maxflow');
[g,c,layer,map,detail] = HFL_SnF_v5(B,clients,edges,cloud,n,L,opts);

% 默认：单次带聚合约束的整数优化，先最大覆盖，再最小成本。
opts.Method = 'constrained';
[g,c,layer,map,detail] = HFL_SnF_v5(B,clients,edges,cloud,n,L,opts);

% 同一输入比较两种模式（合计各调用一次）。
results = compare_single_solve(B,clients,edges,cloud,n,L);
```

constrained 使用 Optimization Toolbox 的 intlinprog，不是 MATLAB maxflow。一个整数规划同时约束流量守恒、链路容量以及 2*out <= input <= ComputeCapacity*out；输出容量为 1，故有效计算只能是多入一出，其余耗散。全零计算节点允许不启用。

一次指每个固定边缘集合的路由评估调用一次求解器，不指整个 Open/Swap/Close 搜索只评估一个集合。整数求解器内部仍有迭代。普通 maxflow 不使用 Cost；更改耗散成本不会改变其优化目标。约束模式求解器必须证明最优，否则报错。

## 建图及参数

add_vnode_vedge_dissipation 接收客户端集合、边缘集合（允许为空）、云节点，一次建立源汇、跨层计算节点和全局唯一耗散节点。原有 add_vnode_vedge_v2 保留给传统 FL 基线和历史版本使用，避免改变它的旧接口。

容量与成本独立保存在 detail.Edges.Capacity 和 Cost。Flow 为实际流量。

- ComputeCapacity：默认客户端总数，支持标量或 n×(L-1) 数组；这只是仿真上界，需要时传入实际算力容量。
- StorageCapacity：默认客户端总数，相当于本实验供给范围内存储充足。
- DissipationCost：默认 10，支持标量或 n×(L-1) 数组，必须大于 OutputCost。
- CommunicationCost=1、StorageCost=1、ComputeCost=0.5、OutputCost=0。
- 容量以完整模型/梯度流为单位，必须为非负整数。L=1 时没有跨时间片计算节点，仅进行普通上传。

## 返回值及集成

HFL_SnF_v5 的前四个返回值仍按输入 EdgeSet 排列。每个客户端只归属第一个聚合节点，保持分组不重复；多级聚合实际参与节点应读取 detail.ActiveEdgeSet，不能用空分组判断中继无用。

- detail.MaxFlow：通过校验的总成功客户端数，包括直达云端。
- detail.DirectClients：直达云端的客户端。
- detail.RawMaxFlow：求解器原始流值，可能包含无效耗散。
- detail.Valid：是否通过聚合校验；普通最大流无效时 MaxFlow=0、CoverageScore=-Inf，保留原始图供实验诊断，不重算。
- detail.SolverCalls：一次评估的求解器调用数；回归测试另使用 MATLAB profiler 验证实际调用数。
- detail.Computations：物理节点、输入时间层、计算节点、输入/输出/耗散边索引。
- detail.RemovedEdgeSet：未启用节点集合；只是诊断字段，本版本没有剔除并重算。

LocalSearch_EdgeSet_v4 与 close_v4 保持各自 Open/Swap/Close、Open/Close/Swap 顺序，按总成功覆盖数评价，避免漏掉直达客户端，并支持空候选集合。两者最后一个可选参数为 options。

varParaHFL_TSMLG_v10 新增第十个可选参数 options。其打包后的 counts/map/DynEdgeSet 最后一项统一为云端直达组（可能为空），因此原实验中的 sum(counts) 包括全部成功客户端。历史实验结果不可直接与修改后的单层聚合口径混用。普通最大流模式若产生无效固定方案，实验主入口明确报错，应先用 compare_single_solve 单独检查。

外层仍使用原有覆盖数目标，没有实现专利完整的动态效用系数与 S1 先验搜索。未改用 v5 的历史 v1/v3/v4 实验路径保持原实现。

## 验证

在该目录运行：

```matlab
test_single_solve;
test_both_modes;
```

覆盖空边缘集合、单边缘、多边缘、无上传路径、空客户端、算力不足、不同耗散成本、客户端兼任中继、单时间层、多级聚合、实际求解器调用次数、38 节点原始数据及 v10 实验主入口。
