# TSMLG 固定边缘预约与提前到云调度

三个实验入口默认开启 `SearchOptions.MinimizeMaxLayer`。多层 HFLSnF 在同一份容量图上尝试提前交付。单层 HFL、部分人数配额以及省略该选项的调用沿用原调度。下文的两阶段求解针对单个候选窗口。

1. 用完整时间轴计算容量，再限制可使用的层。若第 1 层已交付全部客户端并达到有效组数上限，直接采用该排程。
2. 否则先求原全时域排程，取实际交付的客户端名单和非空组数作为要求。从早到晚检查更短的到云截止层。边缘可以各自选择收集层，客户端可以重新分组。
3. 先独立计算代表上云和客户端接入的最大流上界。上界不足就跳过该层。其余候选先做预约搜索，只有达到目标后才求接入最小费用流。每个收集口可直接送一股入汇，其余流量通过共享出口。设名单人数为 M，要求至少有 q 组，给共享出口设置 M−q 的容量即可在全员交付时保证至少 q 个非空组。
4. 采用找到的首个满足要求的短窗口，否则返回全时域排程。束搜索可能漏掉可行方案。`Search.OptimalCertified` 只说明人数达到上界。`MCMFCalls` 统计整轮接入求解次数，直接成功或回退时为 1，得到原排程后再成功提前时为 2。

本文梳理本目录中“两阶段”方案的实现：**第一阶段给每个固定边缘节点（relay）预留一条到云端的路径，第二阶段在剩余容量上做一次客户端接入的最小费用最大流（MCMF）**。它不是“两阶段最大流”，也不是 `HFL_SnF_v5` 那种先客户端→边缘、再边缘→云的两次独立路由。

## 1. 代码定位

| 作用 | 文件/函数 |
|---|---|
| 实验主入口（四臂对照） | `test_U.m`、`test_L.m`、`test_F.m` → `run_metro_sweep.m` |
| 两阶段求解器（总入口） | `solve_fixed_relay_mcmf.m` |
| 第一阶段：贪心预留 | `solve_fixed_relay_mcmf.m` 内部函数 `reserve_uplinks` |
| 第一阶段：束搜索改进 | `search_relay_reservations.m`（`build_candidates`、`relay_access_count`） |
| 接入图和人数上界 | `relay_access_graph.m`、`relay_access_count.m` |
| 时移多层图 → 时间扩展图 | `te_graph.m` |
| 第二阶段：最小费用最大流 | `mcmf_ssp.m` |
| 容量张量生成（波形折叠） | `gen_random_tsmlg_v3.m` + `gen_tsmlg_time_axis_v1.m` + `UpdataIdleTime_v3.m` |

调用关系：

```
run_metro_sweep.m
  └─ solve_fixed_relay_mcmf(B, clients, EdgeSet, Cloud, [], SearchOptions)
       ├─ te_graph                          % TSMLG → 时间扩展图
       ├─ try_deadline                      % 短窗口的组数及人数上界筛选
       └─ solve_window                      % 单个窗口的两阶段求解
            ├─ reserve_uplinks              % 贪心预留
            ├─ search_relay_reservations    % 可选束搜索
            └─ mcmf_ssp                     % 对可接受的预约求一次接入流
```

对照说明：归档目录中的 `solve_three_level.m`（另一条历史路线）文件头注释明确写了 “no uplink pre-reservation”，它把聚合时间片和客户端分配放在一起坐标下降；本文描述的是**先预留、后接入**的那条路线。

## 2. 两阶段一览

| 阶段 | 决策内容 | 容量开销 | 求解方式 |
|---|---|---|---|
| 第一阶段 | 为每个 relay 选一个“聚合时间片 + 上云路径 + 到云时间片” | 每条预约只占 **1 股**物理容量（代表流），与该组最终人数无关 | 最短路贪心；可选束搜索比较多个候选方案 |
| 第二阶段 | 客户端走哪条时空路径、落在哪个 relay 的出口 | 每个客户端 1 股 | 每个通过筛选的窗口求一次 MCMF（`mcmf_ssp`） |

## 3. TSMLG 如何变成可路由的图

`te_graph(B, n, L, commCost, waitCost, waitCap, cloud)` 把 `B`（`n×n×L` 张量）展成时间扩展图：

- **节点编号**：`id = (layer-1)*n + 物理节点`，即“某物理节点在第 l 个时间片的副本”。
- **层内通信弧**：`B(i,j,l) > 0` 时建 `i@l → j@l`，容量 `B(i,j,l)`，代价 `commCost`（取 1）。
- **层间等待/存储弧**：`i@l → i@(l+1)`，容量 `waitCap`（`M + Q`），代价 `waitCost`（取 1）。这条弧就是“时移”：数据可以留在原地，等下一个时间片再发。
- **云端是吸收点**：在预留用的子图里，所有从云节点出发的弧都被剔除（`available = plan.Residual > 0 & ~ismember(G.From, cloudNodes)`），并额外加一个虚拟终点 `terminal`，从每个 `cloud@l` 连一条 0 代价弧到 `terminal`。因此“到云”＝首次到达任意一层的云副本，云内不中转。

容量张量 `B` 的物理含义：`run_metro_sweep.m` / 归档脚本先按种子生成每层可用波长，再用 `UpdataIdleTime_v3` 计算从该时间片起连续空闲时长，只有 `idle >= ModelDuration` 的波长才计入 `B(:,:,l)`。所以 `B(i,j,l)` 是**该链路在该时间片可用的传输机会条数**（整数），也是所有流量的容量单位。

## 4. 第一阶段：一条上云路径是怎么“订”出来的

### 4.1 可行起始时间片

对每个 relay，先在上云子图里判断 `relay@l` 能否到达截止层内的任意云副本。可达的层会进入 `search_relay_reservations.m` 中的 `viable{relay}`。代表流可以通过等待弧留到后续层再传输。

### 4.2 默认贪心：`reserve_uplinks`

1. 对**尚未预约的每个 relay × 每个可行层**，在“上云子图”上跑一次 `shortestpath(relay@l, terminal)`。路径代价 = 通信跳数 + 等待片数，因此天然偏好“少绕路、少等待”的路径。
2. 用这条路径试扣 1 股容量，按 `reserve_uplinks` 中的六元组打分。

   ```
   [接入流量上界, 仍可达客户端数, 能到达该边缘的客户端数, 起始层, -到云层, -路径长度]
   ```

   含义：**优先保证“还能服务多少人”**（接入流量上界），再看客户端可达性，最后在同等条件下偏好“更长的收集窗口（更晚的起始片）→ 更早到云 → 更短路径”。
3. 在所有 `(relay, 层)` 中取当前最优者落地：写入 `ReadyNode = relay@l`、`ArrivalLayer = 首达云层`、`PathEdges = 沿途弧`，并从 `plan.Residual` 扣掉这 1 股容量。
4. 循环处理剩余 relay；若没有任何可行路径则提前结束，**允许部分 relay 最终空闲**（`ReadyNode = 0`）。

要点：预约的是**代表流**——不论该组最终收 4 人还是 18 人，上云路径只消耗 1 股容量。这是继承 `HFL_SnF_v5` 的“聚合 + 耗散”语义：客户端只作为 1 单位模型流，聚合后多余的量不单独占上云带宽。

### 4.3 束搜索改进：`search_relay_reservations`

传入 `SearchOptions` 时（`run_metro_sweep.m` 中为 `BeamWidth = 12, PathsPerLayer = 2`），在贪心方案之外再比较一批候选预约：

1. **生成候选**（`build_candidates`）：对每个 relay 的每个可行起始层，保留最短路，再加上“删掉主路径上某条弧后重求最短路”的绕行方案（每层最多 `PathsPerLayer` 条），并把贪心方案本身也作为候选之一。
2. **排序**：按每个 relay 的候选数从少到多处理。
3. **束搜索**：逐 relay 展开，`BeamWidth` 限制每层保留的状态数。
4. **上界剪枝**（`relay_access_count`）放开尚未决定的边缘的所有可行出口，仅扣除已定路径的占用，计算客户端到收集口的最大流上界。全时域搜索剪去不能增加人数的状态。短窗口还会排除达不到名单人数的状态。
5. **收尾**：只有获胜的完整预约方案才交回 `solve_fixed_relay_mcmf`，随后做**一次** MCMF。

诊断字段：`Search.UpperBound`、`Search.OptimalCertified`、`Search.BeamTruncated`、`Search.MaxFlowCalls`、`Search.UplinkCandidates`。

### 4.4 预留的语义（容易误解的三点）

- **硬预留**：路径容量在残量图上直接扣掉。若某个 relay 的预留最终没有分到客户端，这 1 股容量也不会退回给第二阶段（统计 `UplinkFlow` 时只算真正有组的 relay，但残量已经扣除）。
- **1 股代表流 ≠ 1 个客户端**：组内人数只影响出口流量与聚合时间指标，不影响上云路径占用的 1 股容量。
- `solve_window` 用 `flow(1:E) + uplinkFlow <= G.Cap` 校验接入与代表流共享的容量。

## 5. 第二阶段：一次 MCMF

在扣完预留后的残量图上：

- `relay_access_graph.m` 把源点连到指定客户端在第 1 层的副本，之后依靠层内弧和等待弧向后走。
- 全时域求解时每个有预约的边缘在 `ReadyNode` 上开一条容量 `M` 的出口弧。短窗口按前述非空组数要求分为直接入汇和共享出口两条弧。
- 一次 `mcmf_ssp` 求最小费用流，得到 `Counts`、`ClientMap`、`Served`。

由此可得语义：

- 客户端能流到 `relay@ReadyLayer` ⇔ 它在该时间片**之前**已经聚合到该边缘（早到可以等，晚到不行）；
- 代表流从同一个 `ReadyNode` 出发，沿 `PathEdges` 走到云层，`ArrivalLayer` 即到云时间片；
- 当前版本禁止客户端直达云，所有成功客户端必须经过某个 relay 出口。

## 6. 谁在哪个时间片聚合、什么时候到云

### 6.1 答案由谁给出

不是事先固定，而是**每轮按该轮容量张量 `B` 现算**。固定的是候选边缘集合：Metro 38 节点、`Cloud = 18`，候选为距云 1~4 跳的节点（共 34 个），参考实验固定取

```
EdgeSet = [7 8 9 12 20 27]
```

输出字段的含义：

| 字段 | 含义 |
|---|---|
| `ReadyLayer(j)` | 第 j 个 relay 的**聚合时间片**（也是该边缘出口所在层，客户端须在此前到达） |
| `ArrivalLayer(j)` | 代表流**首次到达云**的时间片 |
| `UplinkPathEdges{j}` | 预留路径经过的时空弧编号序列 |
| `Counts(j)` | 该 relay 实际接入的客户端人数（按 `EdgeSet` 对齐，0 表示未启用） |
| `ActiveRelays` | `Counts > 0` 的 relay 子集 |
| `MaxLayer` | 所有启用组里最晚的到云层，用于传输时间指标 |

`ReadyLayer == ArrivalLayer` 表示**在同一个时间片内**完成“聚合 + 多跳上传到云”，不代表直连云；`ReadyLayer < ArrivalLayer` 表示数据先聚合缓存，跨若干时间片后再上传。

### 6.2 实测示例

以下路径由历史归档的 `dispatches` 解出（`metro_fixed_util_reservation_search.mat`，现位于同级归档目录 `Topo_MCMF - 副本/`；配置为 `L = 8`、`Cloud = 18`、`EdgeSet = [7 8 9 12 20 27]`，与当前 `run_metro_sweep.m` 的容量生成口径一致，仅轮次/利用率网格不同）。`@Lk` 表示第 k 个时间片。

**示例 A：util = 0.6，第 2 轮 —— 6 个边缘全部启用，聚合与上云同片完成**

| 边缘 | 聚合 (Ready) | 到云 (Arrival) | 预留路径 | 该组人数 |
|---|---|---|---|---|
| 7 | L3 | L3 | 7@3 → 6@3 → 5@3 → 18@3 | 8 |
| 8 | L3 | L3 | 8@3 → 10@3 → 5@3 → 18@3 | 3 |
| 9 | L4 | L4 | 9@4 → 25@4 → 18@4 | 6 |
| 12 | L3 | L3 | 12@3 → 5@3 → 18@3 | 6 |
| 20 | L4 | L4 | 20@4 → 19@4 → 18@4 | 6 |
| 27 | L3 | L3 | 27@3 → 17@3 → 18@3 | 8 |

该快照每层容量和为 `[246 135 245 95 0 0 0 0]`，第 5~8 层全为 0，因此最晚只能从 L4 出发——这解释了“为什么不在最后的时间片上传”。

**示例 B：util = 0.8，第 1 轮 —— 出现“先聚合、等待、再上云”**

| 边缘 | Ready | Arrival | 预留路径 | 人数 |
|---|---|---|---|---|
| 7 | L1 | L2 | 7@1 → 10@1 → 5@1 → 17@1 → **17@2** → 18@2 | 4 |
| 8 | L2 | L4 | 8@2 → 20@2 → 19@2 → **19@3 → 19@4** → 18@4 | 7 |
| 9 | L5 | L5 | 9@5 → 25@5 → 19@5 → 18@5 | 6 |
| 12 | L2 | L3 | 12@2 → 5@2 → **5@3** → 17@3 → 18@3 | 8 |
| 20 | L3 | L3 | 20@3 → 19@3 → 25@3 → 18@3 | 5 |
| 27 | L2 | L2 | 27@2 → 17@2 → 18@2 | 5 |

其中 `17@1→17@2`、`19@2→19@3→19@4`、`5@2→5@3` 就是**等待弧**：数据在边缘/中间节点先缓存，等到下个时间片的链路容量再上传。跨的片数即时间代价。

**示例 C：util = 0.8，第 2 轮 —— 只启用 2 个边缘**

`ActiveRelays = [8, 27]`、`Counts = [5, 4]`：

- relay 8：L1 聚合，L1 到云，路径 `8@1 → 20@1 → 31@1 → 9@1 → 29@1 → 27@1 → 17@1 → 5@1 → 18@1`；
- relay 27：L2 聚合，L2 到云，路径 `27@2 → 17@2 → 18@2`。

该轮搜索显示贪心 8 人、搜索后 9 人、放宽上界 20 人、未证明最优（`OptimalCertified = 0`、`BeamTruncated = 1`），说明容量非常紧，预留方案本身就受限。

## 7. 与论文指标如何衔接

`run_metro_sweep.m` 的 `evaluate_arm` 只从求解结果里取四个量：

```matlab
metrics = [hfl.Served, hfl.GroupCount, hfl.MaxLayer, ...
           (max([0 hfl.Counts]) + hfl.GroupCount) * AggregationTimePerModel];
```

- `hfl.Served`：成功到云客户端数（含各 relay 的 `Counts` 之和）；
- `hfl.GroupCount`：有效边缘组数（`Counts > 0` 的 relay 个数）；
- `hfl.MaxLayer`：最晚到云时间片，用于 `传输时间 = BaseRoundTime + LayerTime * MaxLayer`；
- `max(Counts) + GroupCount` 乘以单模型聚合时间：串行聚合的时间估算（最大组人数 + 组数）。

## 8. 复现与相关文件

- 分别运行以下三个脚本，每个脚本独立执行一组四臂实验，结果单独保存到 `Results`。各入口的 `settings.EpochCount` 默认设为 1000，公共配置与并行求解位于 `run_metro_sweep.m`。

  | 入口脚本 | 扫描取值 | 固定条件 | 默认归档 |
  |---|---|---|---|
  | `test_U.m` | `util = 0.1:0.1:0.8` | `L = 8, duration = 200` | `metro_fixed_four_arms_util_L8_duration200_epoch1000_early.mat` |
  | `test_L.m` | `L = 3:1:10` | `util = 0.6, duration = 200` | `metro_fixed_four_arms_util0p6_layers_duration200_epoch1000_early.mat` |
  | `test_F.m` | `duration = 50:50:500` | `util = 0.6, L = 8` | `metro_fixed_four_arms_util0p6_duration_L8_epoch1000_early.mat` |

- 三组的同一轮共用种子。复现时，先按归档的 `trace_num_layers` 生成原始波长状态和时间轴，截取前 L 层，按第 L 层的时刻计算空闲窗口，再用该档的 duration 筛选容量。noSnF 只从筛选后的容量图取第一层。三组在 util 为 0.6、L 为 8、duration 为 200 的交点使用相同的网络快照。
- v4 归档中 `total_util` 在 U 组为利用率向量，在 L、F 组为标量，`sweep_parameter` 和 `sweep_values` 标识横轴。各臂逐轮矩阵按轮次 × 扫描档位排列，`arm_layers` 按档位 × 实验臂排列。`plot_four_arms_summary` 可传入任一归档路径生成该组对照图和 CSV，省略路径时处理最新一份归档。历史利用率归档仍按利用率绘制。
- 只想验证单轮两阶段求解：

  ```matlab
  opts = struct('BeamWidth', 12, 'PathsPerLayer', 2, 'MinimizeMaxLayer', true);
  ev = solve_fixed_relay_mcmf(B, clients, [7 8 9 12 20 27], 18, [], opts);
  disp([[7; 8; 9; 12; 20; 27], ev.ReadyLayer(:), ev.ArrivalLayer(:), ev.Counts(:)]);
  ```

  其中 `B` 为 `n×n×L` 容量张量，`clients = setdiff(1:38, 18)`。
- 单次 MCMF 的最小费用流实现见 `mcmf_ssp.m`（SSP + Johnson 势函数，支持 0/1 单位流量）。

## 9. 速记

1. 第一阶段 = 在时间扩展图上，为每个 relay 找一条 `relay@起始片 → cloud@到达片` 的路径（最短路 + 束搜索），只占 1 股容量。
2. 层内通信弧负责物理转发，层间等待弧负责“时移”；云在预留子图里是吸收点，首次到达即交付。
3. 第二阶段 = 在扣完预留的残量图上做一次客户端接入 MCMF，出口固定在 `ReadyNode`。
4. “哪个边缘、哪个时间片聚合、何时到云”由每轮的 `B`、割上界评分和残量共同决定，结果就在 `ReadyLayer` / `ArrivalLayer` / `PathEdges` / `Counts` 四个字段里。
5. 该方案的代价是：预留是硬的，未使用的预约会浪费容量；收益是第二阶段只需一次 MCMF，且上云时间片可控、可复算。
